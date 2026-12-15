// Soft assignment of SimplePPT over the principal points that can get a non-zero
// weight (see soft_window.h).
//
// Bounds. Let D(n, k) be the exact squared distance between cell x_n and point c_k, and
// v(n, k) the computed value. In binary64 with round to nearest (u = 2^-53) the squared
// norms and the dot product of the d = 2 terms have errors of at most
// gamma_2 = 2 u / (1 - 2 u) times the sums of the absolute terms, and v takes two more
// roundings, so
// |v(n, k) - D(n, k)| <= 7.01 u (|x_n|^2 + |c_k|^2) + 2^-1071 (underflow)
//                     <= e(n, k) = 2^-40 (norm_x[n] + norm_c[k]) + 2^-1000
// (the computed norms are within 1 - gamma_2 of the exact ones). Let U be
// the smallest v(n, k) formed so far (U >= min_k v(n, k)) and
//   R2 >= U + limit + 2^-40 (norm_x[n] + max_k norm_c[k]) + 2^-1000,
//   limit = 746 sigma (1 + 2^-40) (rounded; >= 746 sigma (1 + 2^-41)).
// A point with D(n, k) > R2 has v(n, k) > U + limit >= min v + limit; its shifted value
// rounds to more than 746 sigma (1 + 2^-41), its exponent is below -746, and its weight
// is the +0 of the full passes (which also test the exponent against -746), and it is not
// the minimum. D(n, k) > R2 holds
//   * for every point of a bin whose box (the exact extremes of its points) has a
//     squared distance lb to x_n with
//     lb (1 - 2^-40) - 2^-1000 > R2 (lb is formed with at most 5 roundings), and
//   * for every point outside the scanned bins: the bin index bin_of(y) is non-decreasing
//     in y, so a point in a bin before bin_of(x_0 - r) has c_0 < fl(x_0 - r) and
//     x_0 - c_0 > r - u (|x_0| + r) >= sqrt(R2), with
//     r = sqrt(R2) (1 + 2^-40) + (|x_0| + |x_1|) 2^-50 (the same after the last bin and
//     in the second coordinate).
// The bounds stay finite because every coordinate is at most 2^400 in magnitude (else the
// full passes run). The window needs round to nearest (checked) and sigma >= 2^-900.
#include "soft_window.h"

#include <algorithm>
#include <cfenv>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

#include "../elementary/elementary.h"
#include "../common/parallel_ranges.h"
#include "../../test_hooks.h"

#if defined(__SSE__) || defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#define TNX_PPT_WINDOW_MXCSR 1
#endif
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace tnx_traj::ppt::window {

using curve::Ext80;
using curve::ext80_add_m;
using curve::ext80_to_double;
using curve::ext80_zero;

namespace {

constexpr double kMargin = 0x1p-40;
constexpr double kTiny = 0x1p-1000;
constexpr double kCoordinateLimit = 0x1p400;
constexpr double kSmallestSigma = 0x1p-900;
// Exponents below this give +0 (simpleppt.cpp).
constexpr double kZeroExponent = -746.0;

void distances_portable(double x0, double x1, double norm_x, const double* c0, const double* c1,
                        const double* norm_c, int64_t count, double* out) {
    for (int64_t i = 0; i < count; ++i) {
        const double acc = std::fma(x1, c1[i], std::fma(x0, c0[i], 0.0));
        const double twice = 2.0 * std::fma(acc, 1.0, 0.0);
        out[i] = (norm_x + norm_c[i]) - twice;
    }
}

Kernels select_kernels() {
    bool avx2 = false;
#if (defined(__x86_64__) || defined(__i386__)) && !defined(TNX_DISABLE_X86_SIMD) && !defined(_MSC_VER)
    __builtin_cpu_init();
    avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
    const Kernels portable{nullptr, nullptr};
    if (const char* env = tenex_hooks::get("simpleppt_isa")) {
        if (std::strcmp(env, "scalar") == 0) return portable;
        if (std::strcmp(env, "avx2") != 0) throw std::invalid_argument("the hook simpleppt_isa must be scalar or avx2");
        if (!avx2)
            throw std::runtime_error("the hook simpleppt_isa requests an instruction set this CPU or build does not "
                                     "support, and no other one is used instead");
    }
#if (defined(__x86_64__) || defined(__i386__)) && !defined(TNX_DISABLE_X86_SIMD) && !defined(_MSC_VER)
    if (avx2) return Kernels{&distances_avx2, &column_products_avx2};
#endif
    return portable;
}

bool round_to_nearest() {
#if defined(TNX_PPT_WINDOW_MXCSR)
    if ((_mm_getcsr() & 0x6000u) != 0) return false;
#endif
    return std::fegetround() == FE_TONEAREST;
}

// Index of the lowest set bit of a non-zero word.
inline int lowest_bit(uint64_t bits) {
#if defined(_MSC_VER)
    unsigned long index = 0;
    _BitScanForward64(&index, bits);
    return static_cast<int>(index);
#else
    return __builtin_ctzll(bits);
#endif
}

// Bin of coordinate y on a grid of nb bins of width h from lo: non-decreasing in y.
inline int64_t bin_of(double y, double lo, double h, int64_t nb) {
    const double q = (y - lo) / h;
    if (!(q > 0.0)) return 0;
    if (q >= static_cast<double>(nb)) return nb - 1;
    return static_cast<int64_t>(q);
}

// Points binned on a grid over the plane.
struct Grid {
    int64_t nb0 = 1, nb1 = 1;
    double lo0 = 0.0, lo1 = 0.0, h = 1.0, norm_max = 0.0;
    std::vector<int64_t> start;   // bin b holds positions [start[b], start[b + 1])
    std::vector<int32_t> ids;     // point of each position
    std::vector<double> c0, c1;   // coordinates by position
    std::vector<double> norms;    // norm_c by position
    std::vector<double> box;      // per bin: lowest and highest first and second coordinates
};

bool build_grid(const double* C, const double* norm_c, int64_t K, double sigma, Grid* g) {
    for (int64_t i = 0; i < 2 * K; ++i)
        if (!(std::fabs(C[i]) <= kCoordinateLimit)) return false;
    double lo[2] = {C[0], C[1]}, hi[2] = {C[0], C[1]};
    g->norm_max = 0.0;
    for (int64_t k = 0; k < K; ++k) {
        for (int64_t a = 0; a < 2; ++a) {
            lo[a] = std::min(lo[a], C[a + 2 * k]);
            hi[a] = std::max(hi[a], C[a + 2 * k]);
        }
        g->norm_max = std::max(g->norm_max, norm_c[k]);
    }
    // Bins about a quarter of the window radius sqrt(746 sigma) wide, at most max(64, 4 K).
    double h = std::sqrt(746.0 * sigma) * 0.25;
    if (!(h > 0.0) || !std::isfinite(h)) return false;
    const int64_t cap = std::max<int64_t>(64, 4 * K);
    auto bins = [&](double extent) -> int64_t {
        const double q = extent / h;
        return q < 1048576.0 ? static_cast<int64_t>(q) + 1 : 1048577;
    };
    for (;;) {
        g->nb0 = bins(hi[0] - lo[0]);
        g->nb1 = bins(hi[1] - lo[1]);
        if (g->nb0 * g->nb1 <= cap) break;
        h *= 2.0;
    }
    g->h = h;
    g->lo0 = lo[0];
    g->lo1 = lo[1];
    const int64_t nbins = g->nb0 * g->nb1;
    std::vector<int64_t> bin(static_cast<size_t>(K));
    g->start.assign(static_cast<size_t>(nbins) + 1, 0);
    for (int64_t k = 0; k < K; ++k) {
        const int64_t b0 = bin_of(C[2 * k], g->lo0, h, g->nb0);
        const int64_t b1 = bin_of(C[1 + 2 * k], g->lo1, h, g->nb1);
        bin[static_cast<size_t>(k)] = b1 * g->nb0 + b0;
        ++g->start[static_cast<size_t>(bin[static_cast<size_t>(k)]) + 1];
    }
    for (int64_t b = 0; b < nbins; ++b) g->start[static_cast<size_t>(b) + 1] += g->start[static_cast<size_t>(b)];
    std::vector<int64_t> next(g->start.begin(), g->start.end() - 1);
    g->ids.resize(static_cast<size_t>(K));
    g->c0.resize(static_cast<size_t>(K));
    g->c1.resize(static_cast<size_t>(K));
    g->norms.resize(static_cast<size_t>(K));
    g->box.assign(static_cast<size_t>(nbins) * 4, 0.0);
    std::vector<char> seen(static_cast<size_t>(nbins), 0);
    for (int64_t k = 0; k < K; ++k) {
        const int64_t b = bin[static_cast<size_t>(k)];
        const int64_t pos = next[static_cast<size_t>(b)]++;
        const double c0 = C[2 * k], c1 = C[1 + 2 * k];
        g->ids[static_cast<size_t>(pos)] = static_cast<int32_t>(k);
        g->c0[static_cast<size_t>(pos)] = c0;
        g->c1[static_cast<size_t>(pos)] = c1;
        g->norms[static_cast<size_t>(pos)] = norm_c[k];
        double* bx = &g->box[static_cast<size_t>(b) * 4];
        if (!seen[static_cast<size_t>(b)]) {
            seen[static_cast<size_t>(b)] = 1;
            bx[0] = bx[1] = c0;
            bx[2] = bx[3] = c1;
        } else {
            bx[0] = std::min(bx[0], c0);
            bx[1] = std::max(bx[1], c0);
            bx[2] = std::min(bx[2], c1);
            bx[3] = std::max(bx[3], c1);
        }
    }
    return true;
}

// Work space of one row range.
struct RangeWork {
    std::vector<uint64_t> bits;     // points formed for the current cell
    std::vector<double> value;      // their v, by point
    std::vector<double> dist;       // distances of one bin
    std::vector<double> row;        // x_n^T C for a row after the chain rows
    std::vector<int32_t> kept;      // points of the current cell with exponent >= -746
    std::vector<double> exponent;   // and their exponents
    std::vector<int64_t> offset;    // entries of each row of the range
    std::vector<int32_t> col;       // entries (point, P value), the first `used` valid
    std::vector<double> p;
    size_t used = 0;
    std::vector<int64_t> count;     // entries of the range by point
    bool dist_ok = true, p_ok = true;
};

// X P over the entries of one column in a row tile (rows relative to r0, increasing):
// for each K panel [panels[i], panels[i + 1]) that holds entries, the FMA chain of each
// row of X over them from +0, added as out = fma(acc, 1, out). Panels without entries
// add +0 to a value that is never -0, which changes nothing.
void column_products_portable(const double* X, int64_t r0, const int32_t* rows, const double* p, int64_t count,
                              const int64_t* panels, double* out) {
    int64_t q = 0;
    for (const int64_t* pp = panels; q < count; ++pp) {
        const int64_t pe = pp[1];
        if (r0 + rows[q] >= pe) continue;
        double acc0 = 0.0, acc1 = 0.0;
        for (; q < count && r0 + rows[q] < pe; ++q) {
            const double* xn = X + (r0 + rows[q]) * 2;
            acc0 = std::fma(xn[0], p[q], acc0);
            acc1 = std::fma(xn[1], p[q], acc1);
        }
        out[0] = std::fma(acc0, 1.0, out[0]);
        out[1] = std::fma(acc1, 1.0, out[1]);
    }
}

}  // namespace

const Kernels& selected_kernels() {
    static const Kernels chosen = select_kernels();
    return chosen;
}

Mode requested_mode() {
    const char* env = tenex_hooks::get("simpleppt_window");
    if (env == nullptr || std::strcmp(env, "auto") == 0) return Mode::automatic;
    if (std::strcmp(env, "on") == 0) return Mode::on;
    if (std::strcmp(env, "off") == 0) return Mode::off;
    throw std::invalid_argument("the hook simpleppt_window must be auto, on or off");
}

bool SoftAssignment::applies(const Inputs& in, bool exp_zero) {
    const BlasLapack* blas = in.blas;
    if (blas == nullptr || blas->dgemm_nn_part == nullptr || blas->dgemm_nn_takes_driver == nullptr ||
        blas->dgemm_k_panel_floor == nullptr || blas->dgemm_nn_chain_rows == nullptr)
        return false;
    const Mode mode = requested_mode();
    if (mode == Mode::off || (mode == Mode::automatic && in.K < kAutoPoints)) return false;
    if (!exp_zero || !round_to_nearest()) return false;
    if (in.d != 2 || in.m < 1 || in.K < 1) return false;
    if (in.m > INT32_MAX || in.K > INT32_MAX) return false;
    if (!(in.sigma >= kSmallestSigma) || !std::isfinite(746.0 * in.sigma)) return false;
    if (!blas->dgemm_nn_takes_driver(in.m, in.K, in.d)) return false;
    // x_n^T c_k in one K panel; both rows of X P one FMA chain per panel.
    if (blas->dgemm_k_panel_floor(in.d, in.d - 1) != 0) return false;
    if (blas->dgemm_nn_chain_rows(in.d, in.K, in.m) != in.d) return false;
    if (blas->dgemm_nn_chain_rows(in.m, in.K, in.d) < in.m - 7) return false;
    const size_t dm = static_cast<size_t>(in.d) * static_cast<size_t>(in.m);
    for (size_t i = 0; i < dm; ++i)
        if (!(std::fabs(in.X[i]) <= kCoordinateLimit)) return false;
    return true;
}

SoftAssignment::SoftAssignment(const Inputs& in) : in_(in) {
    chain_rows_ = in.blas->dgemm_nn_chain_rows(in.m, in.K, in.d);
    // Panel starts of the inner dimension m of X P (dgemm_k_panel_floor is
    // non-decreasing in l: the next start is the first l with a larger floor).
    panels_.assign(1, 0);
    while (panels_.back() < in.m) {
        const int64_t ls = panels_.back();
        int64_t lo = ls, hi = in.m;   // floor(m, lo) == ls < floor(m, hi)
        if (in.blas->dgemm_k_panel_floor(in.m, hi) == ls) break;
        while (hi - lo > 1) {
            const int64_t mid = lo + (hi - lo) / 2;
            if (in.blas->dgemm_k_panel_floor(in.m, mid) == ls)
                lo = mid;
            else
                hi = mid;
        }
        panels_.push_back(hi);
    }
    if (panels_.back() != in.m) panels_.push_back(in.m);
    limit_ = (746.0 * in.sigma) * (1.0 + kMargin);
    kernels_ = selected_kernels();
}

SoftAssignment::Result SoftAssignment::run(const double* C, const double* norm_c, double* P, double* min_dist,
                                           double* row_total, double* log_terms, Ext80* col_acc, double* XP,
                                           bool* p_finite) {
    const int64_t d = 2, m = in_.m, K = in_.K;
    const double sigma = in_.sigma;
    Grid g;
    if (!build_grid(C, norm_c, K, sigma, &g)) return Result::not_applied;
    const BlasLapack& blas = *in_.blas;
    const double* X = in_.X;
    const double* norm_x = in_.norm_x;
    const int64_t threads = std::max<int64_t>(1, in_.threads);
    const int64_t words = (K + 63) / 64;
    const std::vector<int64_t>& tiles = *in_.tile_starts;
    std::vector<RangeWork> work(static_cast<size_t>(threads));
    const DistanceFn distances = kernels_.distances ? kernels_.distances : &distances_portable;
    const ProductFn products = kernels_.products ? kernels_.products : &column_products_portable;
    const double limit = limit_;
    const int64_t chain_rows = chain_rows_;

    // One cell: the points of the bins that the bounds do not rule out, the row minimum,
    // the weights over increasing k, P, and the objective term.
    auto cell = [&](int64_t n, RangeWork& w) {
        const double* x = X + n * d;
        const double nx = norm_x[n];
        const bool chain = n < chain_rows;
        if (!chain)
            blas.dgemm_nn_part(m, K, d, 1.0, in_.x_t + n, m, C, d, w.row.data(), 1, n, n + 1, 0, K, 0, d);
        double lowest = std::numeric_limits<double>::infinity();
        auto form = [&](int64_t b) {
            const int64_t s = g.start[static_cast<size_t>(b)], e = g.start[static_cast<size_t>(b) + 1];
            if (s == e) return;
            double* out = w.dist.data();
            if (chain) {
                distances(x[0], x[1], nx, g.c0.data() + s, g.c1.data() + s, g.norms.data() + s, e - s, out);
            } else {
                for (int64_t i = 0; i < e - s; ++i) {
                    const double twice = 2.0 * w.row[static_cast<size_t>(g.ids[static_cast<size_t>(s + i)])];
                    out[i] = (nx + g.norms[static_cast<size_t>(s + i)]) - twice;
                }
            }
            bool finite = true;
            for (int64_t i = 0; i < e - s; ++i) {
                const int64_t k = g.ids[static_cast<size_t>(s + i)];
                const double v = out[i];
                w.value[static_cast<size_t>(k)] = v;
                w.bits[static_cast<size_t>(k >> 6)] |= uint64_t{1} << (k & 63);
                finite &= std::fabs(v) <= DBL_MAX;
                lowest = v < lowest ? v : lowest;
            }
            if (!finite) w.dist_ok = false;
        };
        // The bins around the cell, ring by ring, until one holds a point (at least the
        // 3 x 3 block): U = the smallest v formed.
        const double x0 = x[0], x1 = x[1];
        const int64_t cx = bin_of(x0, g.lo0, g.h, g.nb0);
        const int64_t cy = bin_of(x1, g.lo1, g.h, g.nb1);
        int64_t sx0 = cx, sx1 = cx, sy0 = cy, sy1 = cy;
        form(cy * g.nb0 + cx);
        for (int64_t rho = 1;; ++rho) {
            const int64_t ax0 = std::max<int64_t>(0, cx - rho), ax1 = std::min(g.nb0 - 1, cx + rho);
            const int64_t ay0 = std::max<int64_t>(0, cy - rho), ay1 = std::min(g.nb1 - 1, cy + rho);
            if (ax0 == sx0 && ax1 == sx1 && ay0 == sy0 && ay1 == sy1) break;
            for (int64_t by = ay0; by <= ay1; ++by)
                for (int64_t bx = ax0; bx <= ax1; ++bx)
                    if (bx < sx0 || bx > sx1 || by < sy0 || by > sy1) form(by * g.nb0 + bx);
            sx0 = ax0;
            sx1 = ax1;
            sy0 = ay0;
            sy1 = ay1;
            if (lowest <= DBL_MAX) break;
        }
        // The window: R2 and r of the bounds (see the top of this file), then the
        // remaining bins of the rectangle [x - r, x + r] whose box is not ruled out.
        const double reach = kMargin * (nx + g.norm_max) + kTiny;
        const double r2 = ((lowest + limit) + reach) * (1.0 + kMargin);
        const double r = std::sqrt(r2) * (1.0 + kMargin) + (std::fabs(x0) + std::fabs(x1)) * 0x1p-50;
        // (r2 is positive and finite under the bounds of the coordinates; otherwise every
        // bin is scanned.)
        const bool bounded = r2 >= 0.0 && r <= DBL_MAX;
        const int64_t rx0 = bounded ? bin_of(x0 - r, g.lo0, g.h, g.nb0) : 0;
        const int64_t rx1 = bounded ? bin_of(x0 + r, g.lo0, g.h, g.nb0) : g.nb0 - 1;
        const int64_t ry0 = bounded ? bin_of(x1 - r, g.lo1, g.h, g.nb1) : 0;
        const int64_t ry1 = bounded ? bin_of(x1 + r, g.lo1, g.h, g.nb1) : g.nb1 - 1;
        for (int64_t by = ry0; by <= ry1; ++by)
            for (int64_t bx = rx0; bx <= rx1; ++bx) {
                if (bx >= sx0 && bx <= sx1 && by >= sy0 && by <= sy1) continue;
                const int64_t b = by * g.nb0 + bx;
                if (g.start[static_cast<size_t>(b)] == g.start[static_cast<size_t>(b) + 1]) continue;
                const double* box = &g.box[static_cast<size_t>(b) * 4];
                const double g0 = x0 < box[0] ? box[0] - x0 : (x0 > box[1] ? x0 - box[1] : 0.0);
                const double g1 = x1 < box[2] ? box[2] - x1 : (x1 > box[3] ? x1 - box[3] : 0.0);
                const double lb = (g0 * g0 + g1 * g1) * (1.0 - kMargin) - kTiny;
                if (bounded && lb > r2) continue;
                form(b);
            }
        // The exponents -(v - min) / sigma of the points formed, in increasing k; those
        // below -746 (weight +0, as in the full passes) are dropped.
        int64_t kept = 0;
        for (int64_t q = 0; q < words; ++q) {
            uint64_t word = w.bits[static_cast<size_t>(q)];
            if (word == 0) continue;
            w.bits[static_cast<size_t>(q)] = 0;
            while (word != 0) {
                const int64_t k = q * 64 + lowest_bit(word);
                word &= word - 1;
                const double shifted = w.value[static_cast<size_t>(k)] - lowest;
                const double scaled = (-shifted) / sigma;
                w.kept[static_cast<size_t>(kept)] = static_cast<int32_t>(k);
                w.exponent[static_cast<size_t>(kept)] = scaled;
                kept += !(scaled < kZeroExponent);
            }
        }
        if (w.used + static_cast<size_t>(kept) > w.col.size()) {
            const size_t size = std::max(2 * w.col.size(), w.used + static_cast<size_t>(kept));
            w.col.resize(size);
            w.p.resize(size);
        }
        int32_t* cols = w.col.data() + w.used;
        double* ps = w.p.data() + w.used;
        // Phi = exp(exponent); row sums in increasing column order.
        Ext80 acc = ext80_zero();
        for (int64_t i = 0; i < kept; ++i) {
            const double phi = elem::exp_ref(w.exponent[static_cast<size_t>(i)], true);
            acc = ext80_add_m(acc, phi);
            cols[i] = w.kept[static_cast<size_t>(i)];
            ps[i] = phi;
        }
        const double total = ext80_to_double(acc);
        row_total[n] = total;
        min_dist[n] = lowest;
        // P = Phi / row sums (a zero weight over a positive total stays the same zero).
        bool p_fin = true;
        for (int64_t i = 0; i < kept; ++i) {
            double v = ps[i];
            if (!(v == 0.0 && total > 0.0)) v = v / total;
            p_fin &= std::fabs(v) <= DBL_MAX;
            ps[i] = v;
            ++w.count[static_cast<size_t>(cols[i])];
        }
        if (!p_fin) w.p_ok = false;
        w.used += static_cast<size_t>(kept);
        const double l = elem::log_ref(total, true);
        const double s = lowest / sigma;
        log_terms[n] = l - s;
    };

    std::vector<int64_t> col_start(static_cast<size_t>(K) + 1);
    std::vector<int32_t> entry_row;
    std::vector<double> entry_p;
    size_t panel = 0;   // first panel of the current tile
    for (size_t t = 0; t + 1 < tiles.size(); ++t) {
        const int64_t r0 = tiles[t], r1 = tiles[t + 1], rows = r1 - r0;
        const int64_t ranges = std::max<int64_t>(1, std::min<int64_t>(threads, rows / 16));
        parallel_ranges(ranges, threads, 1, [&](int64_t range_begin, int64_t range_end) {
            for (int64_t range = range_begin; range < range_end; ++range) {
                RangeWork& w = work[static_cast<size_t>(range)];
                if (w.bits.empty()) {
                    w.bits.assign(static_cast<size_t>(words), 0);
                    w.value.resize(static_cast<size_t>(K));
                    w.dist.resize(static_cast<size_t>(K));
                    w.kept.resize(static_cast<size_t>(K));
                    w.exponent.resize(static_cast<size_t>(K));
                    if (chain_rows < m) w.row.resize(static_cast<size_t>(K));
                }
                const int64_t a = r0 + rows * range / ranges, b = r0 + rows * (range + 1) / ranges;
                w.offset.assign(1, 0);
                w.used = 0;
                w.count.assign(static_cast<size_t>(K), 0);
                for (int64_t n = a; n < b; ++n) {
                    cell(n, w);
                    w.offset.push_back(static_cast<int64_t>(w.used));
                }
            }
        });
        for (int64_t range = 0; range < ranges; ++range) {
            const RangeWork& w = work[static_cast<size_t>(range)];
            if (!w.dist_ok) return Result::non_finite_distance;
            if (!w.p_ok) *p_finite = false;
        }
        // The entries of the tile by column, rows in increasing order (ranges in order,
        // rows in order within a range). Zero entries (a weight that underflows in the
        // division) add +0 to the sums below, which changes nothing.
        col_start[0] = 0;
        for (int64_t j = 0; j < K; ++j) {
            int64_t sum = col_start[static_cast<size_t>(j)];
            for (int64_t range = 0; range < ranges; ++range) {
                int64_t& c = work[static_cast<size_t>(range)].count[static_cast<size_t>(j)];
                const int64_t here = c;
                c = sum;
                sum += here;
            }
            col_start[static_cast<size_t>(j) + 1] = sum;
        }
        entry_row.resize(static_cast<size_t>(col_start[static_cast<size_t>(K)]));
        entry_p.resize(entry_row.size());
        parallel_ranges(ranges, threads, 1, [&](int64_t range_begin, int64_t range_end) {
            for (int64_t range = range_begin; range < range_end; ++range) {
                RangeWork& w = work[static_cast<size_t>(range)];
                int64_t* next = w.count.data();
                const int64_t a = rows * range / ranges;
                for (size_t i = 0; i + 1 < w.offset.size(); ++i) {
                    const int32_t row = static_cast<int32_t>(a + static_cast<int64_t>(i));
                    for (int64_t e = w.offset[i]; e < w.offset[i + 1]; ++e) {
                        const int64_t q = next[w.col[static_cast<size_t>(e)]]++;
                        entry_row[static_cast<size_t>(q)] = row;
                        entry_p[static_cast<size_t>(q)] = w.p[static_cast<size_t>(e)];
                    }
                }
            }
        });
        while (panels_[panel] < r0) ++panel;
        const int64_t* tile_panels = panels_.data() + panel;
        const bool add_products = *p_finite;
        const int64_t min_columns = std::max<int64_t>(2, 32768 / std::max<int64_t>(1, rows));
        parallel_ranges(K, threads, min_columns, [&](int64_t j0, int64_t j1) {
            // Column sums of P in increasing row order: two columns at a time (independent sums).
            for (int64_t j = j0; j < j1; j += 2) {
                const int64_t s0 = col_start[static_cast<size_t>(j)], e0 = col_start[static_cast<size_t>(j) + 1];
                Ext80 acc0 = col_acc[j];
                if (j + 1 < j1) {
                    const int64_t s1 = e0, e1 = col_start[static_cast<size_t>(j) + 2];
                    Ext80 acc1 = col_acc[j + 1];
                    const int64_t both = std::min(e0 - s0, e1 - s1);
                    for (int64_t i = 0; i < both; ++i) {
                        acc0 = ext80_add_m(acc0, entry_p[static_cast<size_t>(s0 + i)]);
                        acc1 = ext80_add_m(acc1, entry_p[static_cast<size_t>(s1 + i)]);
                    }
                    for (int64_t q = s1 + both; q < e1; ++q) acc1 = ext80_add_m(acc1, entry_p[static_cast<size_t>(q)]);
                    col_acc[j + 1] = acc1;
                    for (int64_t q = s0 + both; q < e0; ++q) acc0 = ext80_add_m(acc0, entry_p[static_cast<size_t>(q)]);
                } else {
                    for (int64_t q = s0; q < e0; ++q) acc0 = ext80_add_m(acc0, entry_p[static_cast<size_t>(q)]);
                }
                col_acc[j] = acc0;
            }
            for (int64_t j = j0; j < j1; ++j) {
                const int64_t s = col_start[static_cast<size_t>(j)], e = col_start[static_cast<size_t>(j) + 1];
                if (add_products) {
                    double* out = XP + j * d;
                    if (r0 == 0) out[0] = out[1] = 0.0;   // the beta = 0 step
                    products(X, r0, entry_row.data() + s, entry_p.data() + s, e - s, tile_panels, out);
                }
                if (P != nullptr) {
                    double* column = P + j * m;
                    std::fill(column + r0, column + r1, 0.0);
                    for (int64_t q = s; q < e; ++q) column[r0 + entry_row[static_cast<size_t>(q)]] = entry_p[static_cast<size_t>(q)];
                }
            }
        });
    }
    return Result::ok;
}

}  // namespace tnx_traj::ppt::window
