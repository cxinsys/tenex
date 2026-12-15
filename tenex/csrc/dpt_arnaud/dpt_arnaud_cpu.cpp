/* CPU C++ twin of the Arnaud replay (SciPy 1.18.1 eigsh, mode 1, 'LM') and
 * of the Scanpy 1.12.4 diffusion pseudotime post-processing.
 *
 * Numerical provider: self-contained kernels, no external BLAS/LAPACK.
 *   - dnrm2: x87 binary80 accumulation via long double on x86 hosts whose
 *     long double is binary80 (64-bit x87 precision control and nearest
 *     rounding are checked at run time; the call fails closed otherwise), and
 *     the exact integer binary80 emulation of f80.h on every other host
 *     (for example ARM64), which gives the same bits,
 *   - dgemv/dger/daxpy/drot: OpenBLAS SkylakeX operation order
 *     (openblas_order.h, dense/restart.h),
 *   - csr_matvec: SciPy sparsetools order (sequential, unfused),
 *   - small dense LAPACK/Arnaud routines: dense/.
 * Compile with -O2 -ffp-contract=off -fno-fast-math.
 */
#include "arnaud_driver.h"
#include "cpu_vector.h"
#include "dpt_arnaud.h"
#include <cfenv>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <memory>
#include <new>
#include <vector>

#if (defined(__x86_64__) || defined(__i386__)) && LDBL_MANT_DIG == 64 && \
    !defined(TNX_DPT_FORCE_F80_EMULATION) && !defined(_MSC_VER)
#define TNX_DPT_X87 1
#else
#define TNX_DPT_X87 0
#endif
#if (defined(__x86_64__) || defined(__i386__)) && !defined(_MSC_VER)
#include <xmmintrin.h>
#endif
#include "../trajectory/common/parallel_ranges.h"
#include "../test_hooks.h"

namespace tnx_dpt {
namespace cpu_vector {
namespace {
const Kernels *select_kernels() {
    bool avx2 = false;
#if (defined(__x86_64__) || defined(__i386__)) && !defined(TNX_DISABLE_X86_SIMD) && !defined(_MSC_VER)
    __builtin_cpu_init();
    avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
    if (const char *env = tenex_hooks::get("dpt_cpu_isa")) {
        if (std::strcmp(env, "scalar") == 0) return nullptr;
        if (std::strcmp(env, "avx2") != 0)
            throw std::invalid_argument("the hook dpt_cpu_isa must be scalar or avx2");
        if (!avx2)
            throw std::runtime_error("the hook dpt_cpu_isa requests an instruction set this CPU or build does not "
                                     "support, and no other one is used instead");
    }
#if (defined(__x86_64__) || defined(__i386__)) && !defined(TNX_DISABLE_X86_SIMD) && !defined(_MSC_VER)
    if (avx2) return &kAvx2Kernels;
#endif
    return nullptr;
}
}  // namespace

const Kernels *kernels() {
    static const Kernels *selected = select_kernels();
    return selected;
}

const char *isa_name() { return kernels() ? "avx2" : "scalar"; }
}  // namespace cpu_vector

namespace {

// Row-parallel loops below are thread-count invariant: every output element
// is computed by one thread in the original order, and reductions across
// rows keep their sequential order (gemv 'T' block partials are summed in
// block order, the four x87 lanes are independent chains). They run on the
// threads of the host pool of the package (host_loops.h), which a child of
// fork() makes anew, in the arithmetic state of the calling thread.

// body(first, last) on contiguous ranges of [begin, end), on at most `team`
// threads when `parallel`, else body(begin, end) on the calling thread.
template <class Body>
void rows(std::int64_t begin, std::int64_t end, bool parallel, int team, const Body& body) {
    if (end <= begin) return;
    if (!parallel || team <= 1) {
        body(begin, end);
        return;
    }
    tnx_traj::parallel_ranges(end - begin, team, 1, [&](std::int64_t first, std::int64_t last) {
        body(begin + first, begin + last);
    });
}

#if TNX_DPT_X87
double nrm2_x87(std::int64_t n, const double *x, int team = 4) {
    long double lanes[4] = {0.0L, 0.0L, 0.0L, 0.0L};
    const std::int64_t blocks8 = n / 8;
    // (the four lanes on the threads of the host pool, host_loops.h run_units, each lane on one thread)
    const auto lane_sum = [&](std::int64_t lane) {
        // Worker threads must also run with 64-bit x87 precision and nearest
        // rounding; otherwise the lane is poisoned and the replay fails closed.
        unsigned short control = 0;
        __asm__ volatile("fnstcw %0" : "=m"(control));
        if ((control & 0x0F00) != 0x0300 || (_mm_getcsr() & 0x8040u)) {
            lanes[lane] = std::numeric_limits<long double>::quiet_NaN();
            return;
        }
        long double acc = 0.0L;
        for (std::int64_t b = 0; b < blocks8; ++b) {
            const long double u = x[8 * b + lane], v = x[8 * b + lane + 4];
            acc += u * u;
            acc += v * v;
        }
        if (lane == 0)
            for (std::int64_t i = 8 * blocks8; i < n; ++i) { const long double u = x[i]; acc += u * u; }
        lanes[lane] = acc;
    };
    tnx_traj::run_units(4, n >= kParallelRows ? (team < 4 ? (team < 1 ? 1 : team) : 4) : 1, lane_sum);
    const long double a = lanes[2] + lanes[0];
    const long double b = a + lanes[1];
    return static_cast<double>(std::sqrt(b + lanes[3]));
}
#else
// Exact integer binary80 emulation (f80.h): the same lane chains and the same
// bits as the x87 kernel, on hosts without x87 binary80 long double.
double nrm2_x87(std::int64_t n, const double *x, int team = 4) {
    F80 lanes[4] = {F80{0, 0}, F80{0, 0}, F80{0, 0}, F80{0, 0}};
    const std::int64_t blocks8 = n / 8;
    // (the four lanes on the threads of the host pool, host_loops.h run_units, each lane on one thread)
    const auto lane_sum = [&](std::int64_t lane) {
        F80 acc{0, 0};
        for (std::int64_t b = 0; b < blocks8; ++b) {
            acc = f80_add_nonnegative(acc, f80_square_double(x[8 * b + lane]));
            acc = f80_add_nonnegative(acc, f80_square_double(x[8 * b + lane + 4]));
        }
        if (lane == 0)
            for (std::int64_t i = 8 * blocks8; i < n; ++i) acc = f80_add_nonnegative(acc, f80_square_double(x[i]));
        lanes[lane] = acc;
    };
    tnx_traj::run_units(4, n >= kParallelRows ? (team < 4 ? (team < 1 ? 1 : team) : 4) : 1, lane_sum);
    return f80_nrm2_combine(lanes);
}
#endif

// Fail closed unless the host arithmetic is the contract arithmetic: binary64
// round-to-nearest without flush-to-zero, and on x87 hosts 64-bit precision
// control. Arnaud's eps23 = pow(DBL_EPSILON, 2/3) is the constant kEps23 (the
// value of the x86-64 C library 2.39), so it does not depend on the host libm.
int check_host_arithmetic() {
    if (std::fegetround() != FE_TONEAREST) return -41;
#if (defined(__x86_64__) || defined(__i386__)) && !defined(_MSC_VER)
    if (_mm_getcsr() & 0x8040u) return -45;  // MXCSR flush-to-zero or denormals-are-zero
#endif
    {
        volatile double tiny = DBL_MIN;
        volatile double half = 0.5;
        if (tiny * half == 0.0) return -45;  // subnormal results flushed
    }
#if TNX_DPT_X87
    unsigned short control = 0;
    __asm__ volatile("fnstcw %0" : "=m"(control));
    if ((control & 0x0300) != 0x0300) return -40;  // x87 precision control not 64-bit
    if ((control & 0x0C00) != 0x0000) return -41;  // x87 rounding not nearest
    // Test a case where binary80 and binary64 accumulation differ.
    const double sample[3] = {1.0, 0x1p-27, 0x1p-27};
    long double s = 0.0L;
    for (double v : sample) s += static_cast<long double>(v) * v;
    if (s == 1.0L) return -43;
    // The emulated and native binary80 norms must agree on a fixed vector.
    double vec[19];
    for (int i = 0; i < 19; ++i) vec[i] = std::ldexp(1.0 + i * 0x1.3p-17, (i * 7) % 23 - 11);
    if (nrm2_x87(19, vec) != f80_nrm2_sequential(19, vec)) return -44;
#endif
    return 0;
}

struct CpuBackend {
    std::unique_ptr<ArnaudState> state{new ArnaudState()};
    ArnaudState &S = *state;
    std::int64_t n = 0;
    // Worker threads of the row loops (0: those of the host call, host_loops.h) and the vector
    // kernels (nullptr: the scalar functions of openblas_order.h).
    int threads = 0;
    const cpu_vector::Kernels *vk = cpu_vector::kernels();
    int team() const {
        return threads > 0 ? threads : static_cast<int>(std::max<std::int64_t>(1, tnx_traj::host_call_threads()));
    }
    const std::int64_t *indptr = nullptr;
    const std::int32_t *indices = nullptr;
    const double *values = nullptr;
    std::vector<double> V, resid, scratch;
    // Storage of the ncv-sized arrays of the state (ar_bind_storage).
    std::vector<double> arrays;
    double *z = nullptr;
    // Optional trace of each completed column.
    std::vector<std::int64_t> trace_iter;
    std::vector<std::int32_t> trace_col, trace_refine;
    std::vector<double> trace_rnorm, trace_wnorm;
    bool tracing = false;

    int predicate = -1;
    bool skip() const { return S.status != kStatusOk || (predicate >= 0 && S.action != predicate); }
    void set_predicate(int action) { predicate = action; }
    void small(SmallStep step) { if (predicate >= 0 && S.action != predicate) return; ar_run_small(S, step); }
    Control control() const { return ar_control(S); }
    int wanted() const { return S.nev; }
    void set_reflector_index(int i) { S.refl_index = i; }

    void apply_operator(const double *x, double *y) const {
        rows(0, n, n >= kParallelRows, team(), [&](std::int64_t first, std::int64_t last) {
            for (std::int64_t row = first; row < last; ++row) {
                double sum = 0.0;
                for (std::int64_t e = indptr[row]; e < indptr[row + 1]; ++e)
                    sum = sum + values[e] * x[indices[e]];
                y[row] = sum;
            }
        });
    }
    void initial_operator() {
        if (skip()) return;
        apply_operator(resid.data(), scratch.data());
        std::memcpy(resid.data(), scratch.data(), sizeof(double) * n);
    }
    void norm(NormTarget target) {
        if (skip()) return;
        const double value = nrm2_x87(n, resid.data(), threads > 0 ? threads : 4);
        if (target == NormTarget::Rnorm) S.rnorm = value;
        else if (target == NormTarget::Wnorm) S.wnorm = value;
        else S.rnorm1 = value;
    }
    void scale_column(int j) {
        double *column = V.data() + n * j;
        if (skip()) return;
        if (S.scale_mode == 0) {
            const double s = S.scale_value;
            rows(0, n, n >= kParallelRows, team(), [&](std::int64_t first, std::int64_t last) {
                for (std::int64_t i = first; i < last; ++i) column[i] = resid[i] * s;
            });
        } else {
            std::memcpy(column, resid.data(), sizeof(double) * n);
            for (int f = 0; f < S.scale_count; ++f) {
                const double factor = S.scale_factors[f];
                for (std::int64_t i = 0; i < n; ++i) column[i] *= factor;
            }
        }
    }
    void column_operator(int j) { if (skip()) return; apply_operator(V.data() + n * j, resid.data()); }
    std::vector<double> partial;
    void gemv_t(int cols) {
        if (skip()) return;
        const std::int64_t blocks = ob_gemv_t_blocks(n);
        partial.resize(static_cast<std::size_t>(blocks) * cols);
        const std::int64_t total = blocks * cols;
        const int full = cols & ~3;   // columns of the 4x4 kernel (four fused lanes)
        if (vk != nullptr && full > 0) {
            // Each block: the 4x4-kernel columns in vector lanes, the 2- and 1-lane
            // columns by the scalar loop.
            const std::int64_t main_rows = ob_gemv_t_main_rows(n);
            rows(0, blocks, n >= kParallelRows, team(), [&](std::int64_t first, std::int64_t last) {
                for (std::int64_t b = first; b < last; ++b) {
                    const std::int64_t begin = b * 2048;
                    const std::int64_t size = (main_rows - begin) < 2048 ? (main_rows - begin) : 2048;
                    vk->gemv_t_group4(V.data(), n, full, resid.data(), begin, size, partial.data() + b, blocks);
                    for (int col = full; col < cols; ++col)
                        partial[col * blocks + b] = ob_gemv_t_block_value(V.data(), n, n, cols, resid.data(), col, b);
                }
            });
        } else {
            rows(0, total, n >= kParallelRows, team(), [&](std::int64_t first, std::int64_t last) {
                for (std::int64_t t = first; t < last; ++t)
                    partial[t] = ob_gemv_t_block_value(V.data(), n, n, cols, resid.data(),
                                                       static_cast<int>(t / blocks), t % blocks);
            });
        }
        for (int col = 0; col < cols; ++col) {
            double value = 0.0;
            for (std::int64_t b = 0; b < blocks; ++b) value = value + partial[col * blocks + b];
            S.coef[col] = ob_gemv_t_tail(V.data(), n, n, resid.data(), col, value);
        }
    }
    // Row blocks of the vector kernels: 256 rows below n & ~3; the m3 tail rows
    // after them keep the scalar function.
    static constexpr std::int64_t kRowBlock = 256;
    void gemv_n_subtract(int cols) {
        if (skip()) return;
        if (vk != nullptr) {
            const std::int64_t main_rows = n & ~std::int64_t{3};
            const std::int64_t row_blocks = (main_rows + kRowBlock - 1) / kRowBlock;
            rows(0, row_blocks, n >= kParallelRows, team(), [&](std::int64_t first, std::int64_t last) {
                for (std::int64_t b = first; b < last; ++b) {
                    const std::int64_t r0 = b * kRowBlock;
                    const std::int64_t r1 = r0 + kRowBlock < main_rows ? r0 + kRowBlock : main_rows;
                    vk->gemv_n_subtract_rows(V.data(), n, cols, S.coef, r0, r1, resid.data());
                }
            });
            for (std::int64_t row = main_rows; row < n; ++row)
                resid[row] = ob_gemv_n_subtract_row(V.data(), n, n, cols, S.coef, row, resid[row]);
            return;
        }
        rows(0, n, n >= kParallelRows, team(), [&](std::int64_t first, std::int64_t last) {
            for (std::int64_t row = first; row < last; ++row)
                resid[row] = ob_gemv_n_subtract_row(V.data(), n, n, cols, S.coef, row, resid[row]);
        });
    }
    void zero_residual() { if (skip()) return; std::fill(resid.begin(), resid.end(), 0.0); }
    void restart_update(int kev, int kplusp) {
        if (skip()) return;
        const double *h = S.workl;
        const double *q = S.workl + 4 * S.ncv;
        const int ldq = S.ncv, np = kplusp - kev;
        const bool beta = h[kev] > 0.0;
        const double sigma = q[kplusp - 1 + (kev - 1) * ldq];
        double *v = V.data();
        std::int64_t first_scalar_row = 0;
        if (vk != nullptr) {
            const std::int64_t main_rows = n & ~std::int64_t{3};
            const std::int64_t row_blocks = (main_rows + kRowBlock - 1) / kRowBlock;
            rows(0, row_blocks, n >= kParallelRows, team(), [&](std::int64_t first, std::int64_t last) {
                for (std::int64_t b = first; b < last; ++b) {
                    const std::int64_t r0 = b * kRowBlock;
                    const std::int64_t r1 = r0 + kRowBlock < main_rows ? r0 + kRowBlock : main_rows;
                    vk->restart_rows(v, n, kev, kplusp, q, ldq, beta, h[kev], sigma, resid.data(), r0, r1);
                }
            });
            first_scalar_row = main_rows;
        }
        rows(first_scalar_row, n, n - first_scalar_row >= kParallelRows, team(),
             [&](std::int64_t first, std::int64_t last) {
            for (std::int64_t row = first; row < last; ++row) {
                double extra = 0.0;
                if (beta) extra = ob_gemv_n_row(v, n, n, kplusp, q + ldq * kev, row);
                for (int i = 0; i < kev; ++i) {
                    const double w = ob_gemv_n_row(v, n, n, kplusp - i, q + ldq * (kev - i - 1), row);
                    v[row + n * (kplusp - i - 1)] = w;
                }
                for (int i = 0; i < kev; ++i) v[row + n * i] = v[row + n * (np + i)];
                if (beta) v[row + n * kev] = extra;
                resid[row] *= sigma;
                if (beta) resid[row] = fma(h[kev], v[row + n * kev], resid[row]);
            }
        });
    }
    void reflector_apply() {
        if (skip()) return;
        const int i = S.refl_index, lastv = S.refl_lastv;
        if (lastv == 0) return;
        double *c = V.data() + n * i;
        // ILADLR(n, lastv, C, n)
        std::int64_t lastc;
        if (c[n - 1] != 0.0 || c[n - 1 + n * (lastv - 1)] != 0.0) {
            lastc = n;
        } else {
            lastc = 0;
            for (int col = 0; col < lastv; ++col) {
                std::int64_t r = n;
                while (r >= 1 && c[(r - 1) + n * col] == 0.0) --r;
                if (r > lastc) lastc = r;
            }
        }
        S.refl_lastc = lastc;
        rows(0, lastc, lastc >= kParallelRows, team(), [&](std::int64_t first, std::int64_t last) {
            for (std::int64_t row = first; row < last; ++row) {
                const double w = ob_gemv_n_row(c, n, lastc, lastv, S.refl_v, row);
                for (int col = 0; col < lastv; ++col)
                    c[row + n * col] = fma(S.refl_factor[col], w, c[row + n * col]);
            }
        });
    }
    void copy_eigenvectors(int nconv) {
        std::memcpy(z, V.data(), sizeof(double) * n * nconv);
    }
    void trace_column() {
        if (!tracing) return;
        trace_iter.push_back(S.iter);
        trace_col.push_back(S.j - 1);
        trace_refine.push_back(S.aitr_iter);
        trace_rnorm.push_back(S.rnorm);
        trace_wnorm.push_back(S.wnorm);
    }
};

int check_csr(std::int64_t n, const std::int64_t *indptr, const std::int32_t *indices,
              const double *values) {
    if (indptr[0] != 0) return kStatusInvalidArgument;
    for (std::int64_t row = 0; row < n; ++row) {
        if (indptr[row + 1] < indptr[row]) return kStatusInvalidArgument;
        for (std::int64_t e = indptr[row]; e < indptr[row + 1]; ++e) {
            if (indices[e] < 0 || indices[e] >= n) return kStatusInvalidArgument;
            if (!std::isfinite(values[e])) return kStatusNonFinite;
        }
    }
    return 0;
}

std::int64_t uf_find(std::vector<std::int64_t> &parent, std::int64_t x) {
    while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
    return x;
}

}  // namespace
}  // namespace tnx_dpt

using namespace tnx_dpt;

extern "C" int tnx_dpt_cpu_check_arithmetic() { return check_host_arithmetic(); }

namespace tnx_dpt {
namespace {

int eigsh_cpu_impl(std::int64_t n, std::int32_t nev, std::int32_t ncv, std::int64_t maxiter, double tol,
                   const std::int64_t *indptr, const std::int32_t *indices, const double *values,
                   const double *v0, std::int64_t seed, double *evals, double *evecs, double *ritz_estimates,
                   std::int64_t *diagnostics, std::int64_t trace_capacity, std::int64_t *trace_iter,
                   std::int32_t *trace_col, std::int32_t *trace_refine, double *trace_rnorm,
                   double *trace_wnorm, std::int64_t *trace_count, int threads = 0) {
    try {
        if (int s = check_host_arithmetic()) return s;
        if (n < 2 || nev < 1 || nev >= n || !indptr || !indices || !values || !evals || !evecs)
            return kStatusInvalidArgument;
        if (int s = check_csr(n, indptr, indices, values)) return s;
        if (ncv <= 0) {
            std::int64_t d = 2 * static_cast<std::int64_t>(nev) + 1;
            if (d < 20) d = 20;
            if (d > n) d = n;
            ncv = static_cast<std::int32_t>(d);
        }
        if (maxiter <= 0) maxiter = n * 10;
        CpuBackend b;
        b.threads = threads;
        b.n = n; b.indptr = indptr; b.indices = indices; b.values = values;
        b.z = evecs;
        b.arrays.assign(static_cast<std::size_t>((ar_storage_bytes(ncv) + 7) / 8), 0.0);
        ar_bind_storage(b.S, b.arrays.data(), ncv);
        ar_init(b.S, n, nev, ncv, maxiter, tol);
        if (b.S.status != kStatusOk) return b.S.status;
        b.V.assign(static_cast<std::size_t>(n) * ncv, 0.0);
        b.resid.assign(n, 0.0);
        b.scratch.assign(n, 0.0);
        if (v0) {
            for (std::int64_t i = 0; i < n; ++i) {
                if (!std::isfinite(v0[i])) return kStatusNonFinite;
                b.resid[i] = v0[i];
            }
        } else {
            if (seed < 0 || seed > 4294967295LL) return kStatusInvalidArgument;
            tenex_dpt_rng::RandomState rng(static_cast<std::uint32_t>(seed));
            for (std::int64_t i = 0; i < n; ++i) b.resid[i] = rng.normal(2);
        }
        b.tracing = trace_capacity > 0;
        const int status = ar_run(b);
        if (diagnostics) {
            diagnostics[0] = b.S.iter; diagnostics[1] = b.S.nconv; diagnostics[2] = b.S.info;
            diagnostics[3] = b.S.operator_calls + 1; diagnostics[4] = b.S.refinements;
            diagnostics[5] = b.S.columns; diagnostics[6] = ncv; diagnostics[7] = maxiter;
        }
        if (b.tracing && trace_count) {
            const std::int64_t count = static_cast<std::int64_t>(b.trace_iter.size());
            *trace_count = count;
            const std::int64_t m = count < trace_capacity ? count : trace_capacity;
            for (std::int64_t i = 0; i < m; ++i) {
                if (trace_iter) trace_iter[i] = b.trace_iter[i];
                if (trace_col) trace_col[i] = b.trace_col[i];
                if (trace_refine) trace_refine[i] = b.trace_refine[i];
                if (trace_rnorm) trace_rnorm[i] = b.trace_rnorm[i];
                if (trace_wnorm) trace_wnorm[i] = b.trace_wnorm[i];
            }
        }
        if (status != 0) return status;
        for (int i = 0; i < nev; ++i) evals[i] = b.S.d[i];
        if (ritz_estimates)
            for (int i = 0; i < nev; ++i) ritz_estimates[i] = b.S.workl[5 * ncv + i];
        return 0;
    } catch (const std::bad_alloc &) {
        return -100;
    }
}

}  // namespace

int arnaud_eigsh_cpu(std::int64_t n, std::int32_t nev, const std::int64_t *indptr,
                     const std::int32_t *indices, const double *values, const double *v0,
                     std::int64_t seed, double *evals, double *evecs, double *ritz_estimates,
                     std::int64_t *diagnostics, std::int64_t threads) {
    const int team = threads < 0 ? 0 : (threads > 4096 ? 4096 : static_cast<int>(threads));
    return eigsh_cpu_impl(n, nev, 0, 0, 0.0, indptr, indices, values, v0, seed, evals, evecs,
                          ritz_estimates, diagnostics, 0, nullptr, nullptr, nullptr, nullptr, nullptr,
                          nullptr, team);
}

const char *arnaud_status_message(int status) {
    switch (status) {
        case kStatusOk: return "success";
        case kStatusInvalidArgument: return "invalid argument or inconsistent control state";
        case kStatusNonFinite: return "non-finite value in the matrix, start vector or projected problem";
        case kStatusDstqrbFailed: return "dstqrb did not converge (Arnaud dseigt info -8)";
        case kStatusZeroStart: return "initial residual is zero (Arnaud info -9)";
        case kStatusDsteqrFailed: return "dsteqr did not converge in dseupd";
        case kStatusSelectMismatch: return "dseupd converged Ritz value count mismatch (Arnaud info -17)";
        case kStatusInvariantSubspace:
            return "an invariant subspace requires the dgetv0 random restart, which is not reproduced";
        case kStatusNegativeSubdiagonal: return "negative Lanczos subdiagonal (unreachable Arnaud branch)";
        case kStatusNotConverged: return "eigsh did not converge (maxiter reached or no shifts to apply)";
        case kStatusRotation: return "implicit restart rejected a non-finite tridiagonal matrix";
        case -40: return "x87 precision control is not 64-bit (binary80 dnrm2 contract)";
        case -41: return "floating-point rounding mode is not round-to-nearest";
        case -45: return "flush-to-zero or denormals-are-zero is enabled (subnormal results are flushed)";
        case -43: return "long double accumulation is not binary80";
        case -44: return "native and emulated binary80 dnrm2 disagree";
        case -100: return "out of host memory";
        case kStatusHostPinned: return "out of page-locked host memory for the control block of the device run";
        default: return status <= -1000 ? "CUDA runtime error" : "unknown status";
    }
}

}  // namespace tnx_dpt

// eigsh(A, k=nev, which='LM', v0, ncv, maxiter, tol) replay. ncv <= 0 and
// maxiter <= 0 select the SciPy defaults. v0 == nullptr draws
// RandomState(seed).standard_normal(n) natively (seed in [0, 2^32 - 1]).
// Outputs: evals[nev] ascending, evecs[n*nev] column-major, both float64.
// diagnostics[8]: iter, nconv, info, operator calls, refinements, columns,
// ncv, maxiter.
extern "C" int tnx_dpt_arnaud_eigsh_cpu(
    std::int64_t n, std::int32_t nev, std::int32_t ncv, std::int64_t maxiter, double tol,
    const std::int64_t *indptr, const std::int32_t *indices, const double *values,
    const double *v0, std::int64_t seed, double *evals, double *evecs,
    std::int64_t *diagnostics, std::int64_t trace_capacity, std::int64_t *trace_iter,
    std::int32_t *trace_col, std::int32_t *trace_refine, double *trace_rnorm,
    double *trace_wnorm, std::int64_t *trace_count) {
    return tnx_dpt::eigsh_cpu_impl(n, nev, ncv, maxiter, tol, indptr, indices, values, v0, seed, evals,
                                    evecs, nullptr, diagnostics, trace_capacity, trace_iter, trace_col,
                                    trace_refine, trace_rnorm, trace_wnorm, trace_count);
}

// Scanpy DPT from a supplied transitions_sym CSR: eigsh replay, float32 cast,
// column reversal, diffusion distance from the root, connected-component mask
// (weakly connected components of the CSR pattern) and max normalization.
// evals_desc32[n_comps] and evecs_desc32[n*n_comps] are the X_diffmap order.
extern "C" int tnx_dpt_from_transition_cpu(
    std::int64_t n, std::int32_t n_comps, std::int32_t n_dcs, std::int64_t root,
    const std::int64_t *indptr, const std::int32_t *indices, const double *values,
    std::int64_t seed, double *evals64, double *evecs64, float *evals_desc32,
    float *evecs_desc32, float *distance, float *pseudotime, std::int32_t *same_component,
    std::int64_t *diagnostics) {
    if (n < 2 || n_comps < 1 || n_dcs < 1 || n_dcs > n_comps || root < 0 || root >= n ||
        !distance || !pseudotime || !evals64 || !evecs64 || !evals_desc32 || !evecs_desc32)
        return kStatusInvalidArgument;
    const std::int32_t k = static_cast<std::int32_t>(n_comps < n - 1 ? n_comps : n - 1);
    if (n_dcs > k) return kStatusInvalidArgument;
    int status = tnx_dpt_arnaud_eigsh_cpu(n, k, 0, 0, 0.0, indptr, indices, values, nullptr,
                                           seed, evals64, evecs64, diagnostics, 0, nullptr,
                                           nullptr, nullptr, nullptr, nullptr, nullptr);
    if (status) return status;
    for (int c = 0; c < k; ++c) {
        evals_desc32[c] = static_cast<float>(evals64[k - 1 - c]);
        const double *src = evecs64 + n * (k - 1 - c);
        float *dst = evecs_desc32 + n * c;
        for (std::int64_t i = 0; i < n; ++i) dst[i] = static_cast<float>(src[i]);
    }
    // Weakly connected components of the stored pattern.
    std::vector<std::int64_t> parent(n);
    for (std::int64_t i = 0; i < n; ++i) parent[i] = i;
    for (std::int64_t row = 0; row < n; ++row)
        for (std::int64_t e = indptr[row]; e < indptr[row + 1]; ++e) {
            std::int64_t a = uf_find(parent, row), b = uf_find(parent, indices[e]);
            if (a != b) { if (a < b) parent[b] = a; else parent[a] = b; }
        }
    std::int64_t components = 0;
    for (std::int64_t i = 0; i < n; ++i) components += uf_find(parent, i) == i;
    const std::int64_t root_label = uf_find(parent, root);
    float maximum = -INFINITY;
    for (std::int64_t i = 0; i < n; ++i) {
        // Scanpy: eigen_values[j] / (1 - eigen_values[j]) * (b[i,j] - b[:,j]) over j < n_dcs.
        float dynamic = 0.0f, stationary = 0.0f;
        for (int j = 0; j < n_dcs; ++j) {
            const float value = evals_desc32[j];
            if (value < 0.9994f) {
                const float coefficient = value / (1.0f - value);
                const float difference = evecs_desc32[root + n * j] - evecs_desc32[i + n * j];
                const float weighted = coefficient * difference;
                dynamic += weighted * weighted;
            }
        }
        for (int j = 0; j < n_dcs; ++j) {
            const float value = evals_desc32[j];
            if (value >= 0.9994f) {
                const float difference = evecs_desc32[root + n * j] - evecs_desc32[i + n * j];
                stationary += difference * difference;
            }
        }
        const bool same = components == 1 || uf_find(parent, i) == root_label;
        if (same_component) same_component[i] = same ? 1 : 0;
        const float value = same ? std::sqrt(dynamic + stationary) : INFINITY;
        distance[i] = value;
        if (value < INFINITY && value > maximum) maximum = value;
    }
    for (std::int64_t i = 0; i < n; ++i) pseudotime[i] = distance[i] / maximum;
    return 0;
}

// Validation entry points for the binary80 norm.
extern "C" double tnx_dpt_nrm2_x87_cpu(std::int64_t n, const double *x) { return tnx_dpt::nrm2_x87(n, x); }
extern "C" double tnx_dpt_nrm2_f80_sequential_cpu(std::int64_t n, const double *x) {
    return tnx_dpt::f80_nrm2_sequential(n, x);
}
