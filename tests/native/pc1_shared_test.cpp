// Host check of tenex/csrc/slingshot_pc1/pc1_svd.h (the first principal component of a
// single-cluster Slingshot lineage, evaluated on CUDA by the same code) against the
// OpenBLAS 0.3.34 / LAPACK 3.12.0 reproduction of tenex/csrc/openblas_native:
//   * DGEMM elements (every transposition, small-matrix kernels and level-3 driver) and
//     DGEMV against tnx_ob034::dgemm and tnx_ob034::dgemv;
//   * DNRM2 and the binary80 column means against the x87 unit, and the binary80 lane
//     sums of the integer emulation (used on the device) against the x87 unit, including
//     integer data whose sums meet exact ties;
//   * the whole component (singular values and VT, every element) against x87 column
//     means and tnx_ob034::dgesdd, for random and structured inputs of the four DGESDD
//     paths, with the x87 unit and with the integer emulation of the binary80 steps.
// usage: pc1_shared_test <blas cases> <pc1 cases> <seed> [max long dimension]
// Prints "TOTAL 0 mismatches" on success.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "openblas_native/include/openblas034_native.h"
#include "openblas_native/src/ob_lapack_internal.h"
#include "slingshot_pc1/pc1_svd.h"
#include "reference_float80.h"

// Use the separate curve accumulator as the binary80 reference on hosts
// where long double is binary64. PC1 uses the cluster-tree accumulator.
using tnx_cpu::ReferenceFloat;

namespace pc1_cases {

struct Case {
    int64_t rows, cols;
    std::vector<double> x;   // rows x cols, row-major
    int kind;
};

struct Reference {
    std::vector<double> s, vt;   // vt: minmn x cols, column-major
    int info = 0;
};

inline Reference reference(const Case& c) {
    Reference r;
    const int rows = static_cast<int>(c.rows), cols = static_cast<int>(c.cols);
    const int minimum = rows < cols ? rows : cols;
    std::vector<double> centered(static_cast<size_t>(c.rows * c.cols));
    for (int64_t col = 0; col < c.cols; ++col) {
        ReferenceFloat sum = 0.0L;
        for (int64_t row = 0; row < c.rows; ++row)
            sum += static_cast<ReferenceFloat>(c.x[row * c.cols + col]);
        const double center = static_cast<double>(sum / static_cast<ReferenceFloat>(c.rows));
        for (int64_t row = 0; row < c.rows; ++row)
            centered[col * c.rows + row] = c.x[row * c.cols + col] - center;
    }
    const char jobz = 'S';
    std::vector<double> s(minimum), u(static_cast<size_t>(c.rows) * minimum),
        vt(static_cast<size_t>(minimum) * c.cols);
    std::vector<int> iwork(8 * static_cast<size_t>(minimum));
    double query = 0.0;
    int lwork = -1, info = 0;
    tnx_ob034::dgesdd(&jobz, &rows, &cols, centered.data(), &rows, s.data(), u.data(), &rows,
                      vt.data(), &minimum, &query, &lwork, iwork.data(), &info, 1);
    lwork = static_cast<int>(query);
    std::vector<double> work(lwork);
    tnx_ob034::dgesdd(&jobz, &rows, &cols, centered.data(), &rows, s.data(), u.data(), &rows,
                      vt.data(), &minimum, work.data(), &lwork, iwork.data(), &info, 1);
    r.s = s;
    r.vt = vt;
    r.info = info;
    return r;
}

inline int64_t query_lwork(int64_t rows, int64_t cols) {
    const int m = static_cast<int>(rows), n = static_cast<int>(cols);
    const int minimum = m < n ? m : n;
    const char jobz = 'S';
    double query = 0.0, dummy = 0.0;
    int lwork = -1, info = 0, idummy = 0;
    tnx_ob034::dgesdd(&jobz, &m, &n, &dummy, &m, &dummy, &dummy, &m, &dummy, &minimum, &query,
                      &lwork, &idummy, &info, 1);
    return static_cast<int64_t>(query);
}

// kind: 0 gaussian, 1 uniform, 2 small integers (ties, zero columns), 3 low rank,
// 4 tiny scale (scaling up), 5 huge scale (scaling down), 6 mixed column scales,
// 7 duplicated rows, 8 a constant column and zeros, 9 trajectory-like (curve + noise),
// 10 subnormal and near-overflow magnitudes, 11 one dominant direction.
inline Case make_case(std::mt19937_64& rng, int64_t rows, int64_t cols, int kind) {
    Case c;
    c.rows = rows;
    c.cols = cols;
    c.kind = kind;
    c.x.assign(static_cast<size_t>(rows * cols), 0.0);
    std::normal_distribution<double> g(0.0, 1.0);
    std::uniform_real_distribution<double> u(-1.0, 1.0);
    std::uniform_int_distribution<int> small(-2, 2);
    auto at = [&](int64_t r, int64_t col) -> double& { return c.x[r * cols + col]; };
    switch (kind) {
        case 0:
            for (auto& v : c.x) v = g(rng);
            break;
        case 1:
            for (auto& v : c.x) v = 5.0 + 3.0 * u(rng);
            break;
        case 2:
            for (auto& v : c.x) v = small(rng);
            if (cols > 1)
                for (int64_t r = 0; r < rows; ++r) at(r, cols / 2) = 0.0;
            break;
        case 3: {
            const int64_t rank = 1 + static_cast<int64_t>(rng() % 3);
            std::vector<double> left(rows * rank), right(rank * cols);
            for (auto& v : left) v = g(rng);
            for (auto& v : right) v = g(rng);
            for (int64_t r = 0; r < rows; ++r)
                for (int64_t col = 0; col < cols; ++col) {
                    double s = 0.0;
                    for (int64_t q = 0; q < rank; ++q) s += left[r * rank + q] * right[q * cols + col];
                    at(r, col) = s;
                }
            break;
        }
        case 4:
            for (auto& v : c.x) v = 1e-300 * g(rng);
            break;
        case 5:
            for (auto& v : c.x) v = 1e290 * g(rng);
            break;
        case 6:
            for (int64_t col = 0; col < cols; ++col) {
                const double scale = std::pow(10.0, static_cast<double>(static_cast<int>(rng() % 17) - 8));
                for (int64_t r = 0; r < rows; ++r) at(r, col) = scale * g(rng);
            }
            break;
        case 7: {
            const int64_t distinct = 1 + static_cast<int64_t>(rng() % (rows < 4 ? rows : 4));
            for (int64_t r = 0; r < rows; ++r)
                for (int64_t col = 0; col < cols; ++col)
                    at(r, col) = (r < distinct) ? g(rng) : at(r % distinct, col);
            break;
        }
        case 8:
            for (auto& v : c.x) v = g(rng);
            for (int64_t r = 0; r < rows; ++r) {
                at(r, 0) = 3.25;
                if (cols > 2) at(r, cols - 1) = (r % 3 == 0) ? 0.0 : at(r, cols - 1);
            }
            break;
        case 9:
            for (int64_t r = 0; r < rows; ++r) {
                const double tt = 4.0 * static_cast<double>(r) / static_cast<double>(rows);
                for (int64_t col = 0; col < cols; ++col)
                    at(r, col) = std::sin(tt * (1.0 + 0.1 * col)) + 0.05 * g(rng) + 10.0 * col;
            }
            break;
        case 10:
            for (int64_t r = 0; r < rows; ++r)
                for (int64_t col = 0; col < cols; ++col)
                    at(r, col) = ((r + col) % 2 ? 4.9e-322 : 1e150) * g(rng);
            break;
        default:
            for (int64_t r = 0; r < rows; ++r) {
                const double a = g(rng);
                for (int64_t col = 0; col < cols; ++col) at(r, col) = a * (1.0 + col) + 1e-9 * g(rng);
            }
            break;
    }
    return c;
}

inline bool same_bits(const std::vector<double>& a, const std::vector<double>& b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

}  // namespace pc1_cases

namespace sp = tnx_pt::slingshot_pc1;
using pc1_cases::same_bits;

static int64_t g_fail = 0;
#define CHECK(cond, ...)                         \
    do {                                         \
        if (!(cond)) {                           \
            ++g_fail;                            \
            if (g_fail < 30) {                   \
                std::printf("MISMATCH ");        \
                std::printf(__VA_ARGS__);        \
                std::printf("\n");               \
            }                                    \
        }                                        \
    } while (0)

int main(int argc, char** argv) {
    const int64_t blas_cases = argc > 1 ? std::atoll(argv[1]) : 2000;
    const int64_t pc1_n = argc > 2 ? std::atoll(argv[2]) : 2000;
    const uint64_t seed = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 1;
    const int64_t max_rows = argc > 4 ? std::atoll(argv[4]) : 3000;
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> g(0.0, 1.0);
    alignas(64) unsigned char scratch[sp::kTeamScratchBytes];
    int32_t flag = 0;
    const sp::Team team{0, 1, scratch, &flag};

    // DGEMM elements.
    int64_t checked = 0;
    for (int64_t c = 0; c < blas_cases; ++c) {
        const int m = 1 + rng() % (c % 5 == 0 ? 1100 : 140), n = 1 + rng() % (c % 7 == 0 ? 700 : 90);
        const int k = static_cast<int>(rng() % (c % 3 == 0 ? 1100 : 70));
        const char ta = (rng() & 1) ? 'T' : 'N', tb = (rng() & 1) ? 'T' : 'N';
        const double alphas[] = {1.0, -1.0, 0.5, 0.0}, betas[] = {0.0, 1.0, -0.25};
        const double alpha = alphas[rng() % 4], beta = betas[rng() % 3];
        const int lda = (ta == 'N' ? m : (k > 0 ? k : 1)) + static_cast<int>(rng() % 3);
        const int ldb = (tb == 'N' ? (k > 0 ? k : 1) : n) + static_cast<int>(rng() % 3);
        const int ldc = m + static_cast<int>(rng() % 3);
        std::vector<double> a(static_cast<size_t>(lda) * (ta == 'N' ? (k > 0 ? k : 1) : m));
        std::vector<double> b(static_cast<size_t>(ldb) * (tb == 'N' ? n : (k > 0 ? k : 1)));
        std::vector<double> c0(static_cast<size_t>(ldc) * n);
        for (auto& v : a) v = g(rng);
        for (auto& v : b) v = g(rng);
        for (auto& v : c0) v = (rng() % 11 == 0) ? -0.0 : g(rng);
        std::vector<double> c1 = c0, c2 = c0;
        if (m * static_cast<double>(n) * (k + 1) > 4e7) continue;
        tnx_ob034::dgemm(&ta, &tb, &m, &n, &k, &alpha, a.data(), &lda, b.data(), &ldb, &beta,
                         c1.data(), &ldc, 1, 1);
        sp::dgemm(team, ta, tb, m, n, k, alpha, a.data(), lda, b.data(), ldb, beta, c2.data(), ldc);
        CHECK(same_bits(c1, c2), "dgemm %c%c m=%d n=%d k=%d alpha=%g beta=%g", ta, tb, m, n, k,
              alpha, beta);
        ++checked;
    }
    std::printf("dgemm %lld cases checked\n", static_cast<long long>(checked));
    // DGEMV.
    for (int64_t c = 0; c < blas_cases; ++c) {
        const int m = 1 + rng() % (c % 4 == 0 ? 5000 : 150), n = 1 + rng() % (c % 6 == 0 ? 2500 : 130);
        const char tr = (rng() & 1) ? 'T' : 'N';
        const int lda = m + static_cast<int>(rng() % 4);
        const int incx = 1 + static_cast<int>(rng() % 3) * (rng() % 2), incy = 1;
        const double alphas[] = {1.0, -0.75, 0.0}, betas[] = {0.0, 1.0, 0.5};
        const double alpha = alphas[rng() % 3], beta = betas[rng() % 3];
        const int lenx = tr == 'N' ? n : m, leny = tr == 'N' ? m : n;
        std::vector<double> a(static_cast<size_t>(lda) * n), x(static_cast<size_t>(lenx) * incx), y0(leny);
        for (auto& v : a) v = g(rng);
        for (auto& v : x) v = g(rng);
        for (auto& v : y0) v = g(rng);
        std::vector<double> y1 = y0, y2 = y0;
        tnx_ob034::dgemv(&tr, &m, &n, &alpha, a.data(), &lda, x.data(), &incx, &beta, y1.data(),
                         &incy, 1);
        sp::dgemv(team, tr, m, n, alpha, a.data(), lda, x.data(), incx, beta, y2.data(), incy);
        CHECK(same_bits(y1, y2), "dgemv %c m=%d n=%d lda=%d incx=%d", tr, m, n, lda, incx);
    }
    std::printf("dgemv done\n");
    // DNRM2 and column means.
    for (int64_t c = 0; c < blas_cases; ++c) {
        const int64_t n = 1 + rng() % (c % 5 == 0 ? 20000 : 300);
        const int64_t inc = 1 + rng() % 3;
        std::vector<double> x(static_cast<size_t>(n * inc));
        const double scale = std::pow(10.0, static_cast<double>(static_cast<int>(rng() % 600) - 300));
        for (auto& v : x) v = scale * g(rng) + ((rng() % 5 == 0) ? 1e5 * scale : 0.0);
        const double r = tnx_ob033::detail::dnrm2_f(static_cast<int>(n), x.data(), static_cast<int>(inc));
        const double s1 = sp::dnrm2_s<sp::SoftBinary80>(n, x.data(), inc);
        const double s2 = sp::dnrm2_s<sp::HostBinary80>(n, x.data(), inc);
        CHECK(std::memcmp(&r, &s1, 8) == 0 && std::memcmp(&r, &s2, 8) == 0, "dnrm2 n=%lld", static_cast<long long>(n));
        ReferenceFloat sum = 0.0L;
        for (int64_t i = 0; i < n; ++i) sum += static_cast<ReferenceFloat>(x[i * inc]);
        const double mean = static_cast<double>(sum / static_cast<ReferenceFloat>(n));
        const double m1 = sp::SoftBinary80::column_mean(n, x.data(), inc);
        const double m2 = sp::HostBinary80::column_mean(n, x.data(), inc);
        CHECK(std::memcmp(&mean, &m1, 8) == 0 && std::memcmp(&mean, &m2, 8) == 0, "mean n=%lld", static_cast<long long>(n));
    }
    std::printf("dnrm2 and means done\n");
    // Binary80 lane sums (integer emulation against the x87 unit), including integer data
    // whose sums meet many exact ties, and the binary80 column sums and quotients.
    {
#if defined(PC1_HOST_X87)
        auto f80_of = [](long double v, tnx_dpt::F80& out) {
            unsigned char bytes[16] = {};
            std::memcpy(bytes, &v, 10);
            uint64_t sig;
            std::memcpy(&sig, bytes, 8);
            const int exp = (bytes[8] | (bytes[9] << 8)) & 0x7fff;
            out.m = sig;
            out.e = sig == 0 ? 0 : exp - 16383;
        };
#endif
        int64_t lanes_checked = 0, ties = 0;
        for (int64_t c = 0; c < 4 * blas_cases; ++c) {
            const int64_t n = 1 + rng() % (c % 3 == 0 ? 5000 : 200);
            std::vector<double> x(static_cast<size_t>(n));
            const int mode = static_cast<int>(c % 4);
            for (auto& v : x) {
                if (mode == 0) v = g(rng);
                else if (mode == 1) v = static_cast<double>((1ULL << 31) + rng() % 4096);
                else if (mode == 2) v = static_cast<double>(rng() % 9) * std::ldexp(1.0, static_cast<int>(rng() % 40) - 20);
                else v = std::ldexp(static_cast<double>((1ULL << 52) + rng() % 1024), static_cast<int>(rng() % 60) - 80);
            }
            for (int lane = 0; lane < 4; ++lane) {
                const sp::SoftLane soft = sp::SoftBinary80::lane(n, x.data(), 1, lane);
#if defined(PC1_HOST_X87)
                const long double hard = sp::HostX87::lane(n, x.data(), 1, lane);
                tnx_dpt::F80 h;
                f80_of(hard, h);
                CHECK(soft.special == 0 && soft.sum.m == h.m && (h.m == 0 || soft.sum.e == h.e),
                      "binary80 lane n=%lld mode=%d lane=%d", static_cast<long long>(n), mode, lane);
#endif
                ++lanes_checked;
            }
            // Count the steps that met an exact tie of the window (they take the full addition).
            sp::SoftLane l = sp::SoftBinary80::lane_zero();
            for (int64_t i = 0; i < n; ++i) {
                const tnx_dpt::F80 sq = sp::SoftBinary80::square_of(l, x[i]);
                if (sq.m != 0 && l.sum.m != 0) {
                    uint64_t q = 0;
                    bool stop = false;
                    tnx_dpt::f80_window_increment(sq, l.sum.e, q, stop);
                    if (stop && sq.e <= l.sum.e) ++ties;
                }
                sp::SoftBinary80::add_rounded_square(l, sq);
            }
            // Column sums and quotients.
            using namespace tnx_traj::mst::detail;
            Ext80 sum;
#if defined(PC1_HOST_X87)
            long double hsum = 0.0L;
#else
            namespace curve = tnx_traj::curve;
            auto hsum = curve::ext80_zero();
#endif
            for (int64_t i = 0; i < n; ++i) {
                const double v = (mode == 0) ? x[i] : ((rng() & 1) ? -x[i] : x[i]);
                sum = ext80_add(sum, ext80_from_double(v));
#if defined(PC1_HOST_X87)
                hsum += static_cast<long double>(v);
#else
                hsum = curve::detail::add(hsum, curve::detail::from_double(v, false));
#endif
            }
            const Ext80 quotient = sp::ext80_divide_count(sum, static_cast<uint64_t>(n));
            tnx_dpt::F80 hs, hqq;
#if defined(PC1_HOST_X87)
            const long double hq = hsum / static_cast<long double>(n);
            f80_of(hsum < 0 ? -hsum : hsum, hs);
            f80_of(hq < 0 ? -hq : hq, hqq);
            const bool negative = hsum < 0;
#else
            const auto hq = curve::detail::divide(hsum, curve::detail::from_double(double(n), false));
            hs = {hsum.significand, curve::detail::exponent_of(hsum) - curve::detail::k_bias};
            hqq = {hq.significand, curve::detail::exponent_of(hq) - curve::detail::k_bias};
            const bool negative = curve::detail::sign_of(hsum);
#endif
            CHECK(sum.sig == hs.m && (hs.m == 0 || (sum.exp + 63 == hs.e && sum.neg == negative)),
                  "binary80 column sum n=%lld mode=%d", static_cast<long long>(n), mode);
            CHECK(quotient.sig == hqq.m && (hqq.m == 0 || quotient.exp + 63 == hqq.e),
                  "binary80 quotient n=%lld mode=%d", static_cast<long long>(n), mode);
        }
        std::printf("binary80 lanes %lld checked, %lld window ties met\n", static_cast<long long>(lanes_checked),
                    static_cast<long long>(ties));
    }

    // Whole PC1.
    int64_t per_path[4] = {0, 0, 0, 0};
    for (int64_t c = 0; c < pc1_n; ++c) {
        int64_t rows, cols;
        const int shape = static_cast<int>(rng() % 4);
        const int64_t small = 1 + rng() % (c % 9 == 0 ? 128 : 40);
        if (shape == 0) {   // tall
            cols = small;
            rows = std::max<int64_t>(2, sp::gesdd_mnthr(cols) + static_cast<int64_t>(rng() % (c % 13 == 0 ? max_rows : 300)));
        } else if (shape == 1) {   // tall short
            cols = std::max<int64_t>(2, small);
            const int64_t hi = sp::gesdd_mnthr(cols);
            rows = cols + static_cast<int64_t>(rng() % std::max<int64_t>(1, hi - cols));
        } else if (shape == 2) {   // wide
            rows = std::max<int64_t>(2, small);
            cols = sp::gesdd_mnthr(rows) + static_cast<int64_t>(rng() % (c % 13 == 0 ? max_rows : 300));
        } else {   // wide short
            rows = std::max<int64_t>(2, small);
            const int64_t hi = sp::gesdd_mnthr(rows);
            cols = rows + 1 + static_cast<int64_t>(rng() % std::max<int64_t>(1, hi - rows - 1));
        }
        const pc1_cases::Case cs = pc1_cases::make_case(rng, rows, cols, static_cast<int>(rng() % 12));
        const pc1_cases::Reference ref = pc1_cases::reference(cs);
        const sp::Plan plan = sp::make_plan(rows, cols);
        CHECK(plan.lwork == pc1_cases::query_lwork(rows, cols), "lwork %lld x %lld", static_cast<long long>(rows), static_cast<long long>(cols));
        const int pi = plan.path == sp::kPathTall ? 0 : plan.path == sp::kPathTallShort ? 1 : plan.path == sp::kPathWide ? 2 : 3;
        ++per_path[pi];
        for (int variant = 0; variant < 2; ++variant) {
            const sp::Pc1Values v = variant == 0
                ? sp::evaluate_on_host<sp::HostBinary80>(rows, cols, cs.x.data(), true)
                : sp::evaluate_on_host<sp::SoftBinary80>(rows, cols, cs.x.data(), true);
            const bool ok = v.info == ref.info && v.status == 0 && same_bits(v.singular_values, ref.s) &&
                            same_bits(v.vt, ref.vt);
            CHECK(ok, "pc1 variant %d rows=%lld cols=%lld kind=%d path=%d info=%d/%d s=%d vt=%d", variant,
                  static_cast<long long>(rows), static_cast<long long>(cols), cs.kind, plan.path,
                  v.info, ref.info, same_bits(v.singular_values, ref.s), same_bits(v.vt, ref.vt));
        }
    }
    std::printf("pc1 cases per path: tall %lld, tall short %lld, wide %lld, wide short %lld\n",
                static_cast<long long>(per_path[0]), static_cast<long long>(per_path[1]),
                static_cast<long long>(per_path[2]), static_cast<long long>(per_path[3]));
    std::printf("TOTAL %lld mismatches\n", static_cast<long long>(g_fail));
    return g_fail == 0 ? 0 : 1;
}
