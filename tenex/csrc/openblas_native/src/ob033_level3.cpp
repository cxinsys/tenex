// DGEMM of OpenBLAS 0.3.33 for the Cooperlake/SkylakeX core, one thread:
//   interface/gemm.c (argument checks, small-matrix dispatch),
//   kernel/x86_64/dgemm_small_kernel_permit_skylakex.c,
//   kernel/x86_64/dgemm_small_kernel_{nn,tn,nt,tt}_skylakex.c (B0 and beta
//   variants), driver/level3/level3.c (single-thread GEMM driver as compiled
//   for the DYNAMIC_ARCH build: the SKYLAKEX branch of the min_jj rule is not
//   compiled, so the first row block uses chunks of 3*GEMM_UNROLL_N columns),
//   kernel/x86_64/dgemm_kernel_16x2_skylakex.c (tile structure and its
//   2- and 4-lane 12-column tiles), kernel/x86_64/dgemm_beta_skylakex.c.
// Compile with -ffp-contract=off.
// TENEX extensions: gemm_kernel_part and gemm_nn_part compute pieces (rows,
// columns, K panels) of the same products with the same operations per
// element; workers() / parallel_ranges lend threads of the host pool of the
// package (host_loops.h) to the independent loops of DGESV (ob033_lapack.cpp).
//
// Ported from OpenBLAS 0.3.33 (BSD-3-Clause, Copyright (c) 2011-2014, The
// OpenBLAS Project; level3.c and interface/gemm.c BSD, Copyright 2009, 2010
// The University of Texas at Austin). See THIRD_PARTY_NOTICES.
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "../../trajectory/common/host_loops.h"
#if defined(__SSE__) || defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#define OB033_HAVE_MXCSR 1
#endif

#include "ob033_internal.h"
#include "../include/openblas033_native.h"
#include "../../test_hooks.h"

namespace tnx_ob033 {

// ============================================================ ISA dispatch
namespace {

Isa detect_best() {
#if (defined(__x86_64__) || defined(__i386__)) && !defined(TNX_DISABLE_X86_SIMD)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx2") &&
        __builtin_cpu_supports("fma"))
        return Isa::avx512;
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return Isa::avx2;
#endif
    return Isa::scalar;
}

bool supported(Isa isa) {
    const Isa best = detect_best();
    return static_cast<int>(isa) <= static_cast<int>(best);
}

struct IsaState {
    Isa isa;
    const detail::KernelTable* table;
};

const detail::KernelTable* table_for(Isa isa) {
    switch (isa) {
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(TNX_DISABLE_X86_SIMD)
        case Isa::avx512: return &detail::kAvx512Kernels;
        case Isa::avx2: return &detail::kAvx2Kernels;
#endif
        default: return &detail::kScalarKernels;
    }
}

IsaState& state() {
    static IsaState s = [] {
        Isa isa = detect_best();
        if (const char* env = tenex_hooks::get("ob033_isa")) {
            Isa want;
            if (std::strcmp(env, "scalar") == 0) want = Isa::scalar;
            else if (std::strcmp(env, "avx2") == 0) want = Isa::avx2;
            else if (std::strcmp(env, "avx512") == 0) want = Isa::avx512;
            else throw std::invalid_argument("the hook ob033_isa must be scalar, avx2 or avx512");
            if (!supported(want))
                throw std::runtime_error("the hook ob033_isa explicitly requests an unsupported instruction set, and no other one is used instead");
            isa = want;
        }
        return IsaState{isa, table_for(isa)};
    }();
    return s;
}

}  // namespace

Isa current_isa() { return state().isa; }

bool set_isa(Isa isa) {
    if (!supported(isa)) return false;
    state() = IsaState{isa, table_for(isa)};
    return true;
}

const char* isa_name(Isa isa) {
    switch (isa) {
        case Isa::avx512: return "avx512";
        case Isa::avx2: return "avx2";
        default: return "scalar";
    }
}

namespace detail {

const KernelTable& kernels() { return *state().table; }

const Config kConfig033 = {33, 192, 384, 43472, false};
const Config kConfig034 = {34, 512, 512, 32240, true};
namespace {
thread_local const Config* g_config = &kConfig033;
}
const Config& cfg() { return *g_config; }
ConfigScope::ConfigScope(const Config& c) : saved_(g_config) { g_config = &c; }
ConfigScope::~ConfigScope() { g_config = saved_; }

namespace {
thread_local int g_workers = 1;
}
int workers() { return g_workers; }
WorkerScope::WorkerScope(int count) : saved_(g_workers) { g_workers = count < 1 ? 1 : count; }
WorkerScope::~WorkerScope() { g_workers = saved_; }

// (the ranges run on the threads of the host pool of the package, trajectory/common/host_loops.h, which a child of
// fork() makes anew, each with the configuration and the SSE state of the calling thread)
void parallel_ranges(blaslong n, blaslong grain, void (*body)(blaslong, blaslong, void*), void* context) {
    if (n <= 0) return;
    blaslong count = g_workers;
    if (grain > 1) count = std::min<blaslong>(count, std::max<blaslong>(1, n / grain));
    count = std::min<blaslong>(count, n);
    if (count > 1) {
        const Config* config = g_config;
        tnx_traj::run_units(count, count, [&](int64_t id) {
            ConfigScope scope(*config);
            const blaslong begin = n * id / count, end = n * (id + 1) / count;
            if (begin < end) body(begin, end, context);
        });
        return;
    }
    body(0, n, context);
}

double* scratch(std::size_t n) {
    thread_local std::vector<double> buf;
    if (buf.size() < n) buf.resize(n);
    return buf.data();
}

// ===================================================== dgemm_kernel tiles
namespace {

// One accumulator of a 12-column tile with 2 (4-row tiles) or 4 (2- and
// 1-row tiles) partial sums: w[l % lanes] over the first k/lanes*lanes
// terms, merged as w0+w1 (lanes 2) or (w0+w1)+(w2+w3) (lanes 4), the
// remaining terms fused afterwards.
inline double lanes_accumulate(int lanes, blaslong k, const double* arow, blaslong lda,
                               const double* bcol) {
    double w[4] = {0.0, 0.0, 0.0, 0.0};
    const blaslong grouped = k / lanes * lanes;
    for (blaslong l = 0; l < grouped; ++l) {
        const int q = static_cast<int>(l % lanes);
        w[q] = std::fma(arow[l * lda], bcol[l], w[q]);
    }
    w[0] = w[0] + w[1];
    if (lanes == 4) {
        w[2] = w[2] + w[3];
        w[0] = w[0] + w[2];
    }
    for (blaslong l = grouped; l < k; ++l) w[0] = std::fma(arow[l * lda], bcol[l], w[0]);
    return w[0];
}

}  // namespace

void gemm_kernel(blaslong m, blaslong n, blaslong k, double alpha, const double* a,
                 blaslong lda, const double* b, blaslong ldb, double* c, blaslong ldc) {
    if (m <= 0 || n <= 0) return;
    const KernelTable& kt = kernels();
    const blaslong rs = m & ~blaslong{7};          // first row of the 4/2/1-row tiles
    const blaslong n12 = (n / 12) * 12;            // columns in 12-column tiles
    kt.chain(rs, n, k, alpha, 0.0, kStoreFma, a, lda, b, ldb, c, ldc);
    if (rs < m) {
        if (n12 < n)
            kt.chain(m - rs, n - n12, k, alpha, 0.0, kStoreFma, a + rs, lda, b + n12 * ldb, ldb,
                     c + rs + n12 * ldc, ldc);
        if (n12 > 0) {
            blaslong r = rs;
            auto tile = [&](blaslong h, int lanes) {
                for (blaslong j = 0; j < n12; ++j)
                    for (blaslong i = r; i < r + h; ++i) {
                        const double acc = lanes_accumulate(lanes, k, a + i, lda, b + j * ldb);
                        double& cij = c[i + j * ldc];
                        cij = std::fma(acc, alpha, cij);
                    }
                r += h;
            };
            if (m & 4) tile(4, 2);
            if (m & 2) tile(2, 4);
            if (m & 1) tile(1, 4);
        }
    }
}

// gemm_kernel restricted to rows [i0, i1) and columns [j0, j1) of its m x n
// block: each of these elements gets exactly the operations it gets in
// gemm_kernel(m, n, k, ...); the elements do not depend on each other. a, b
// and c point at A(i0, 0), B(0, j0) and C(i0, j0).
void gemm_kernel_part(blaslong m, blaslong n, blaslong k, double alpha, const double* a,
                      blaslong lda, const double* b, blaslong ldb, double* c, blaslong ldc,
                      blaslong i0, blaslong i1, blaslong j0, blaslong j1) {
    if (i0 >= i1 || j0 >= j1) return;
    const KernelTable& kt = kernels();
    const blaslong rs = m & ~blaslong{7};
    const blaslong n12 = (n / 12) * 12;
    if (i0 < rs)
        kt.chain(std::min(i1, rs) - i0, j1 - j0, k, alpha, 0.0, kStoreFma, a, lda, b, ldb, c, ldc);
    if (i1 <= rs) return;
    const blaslong t0 = std::max(i0, rs);       // first tail row computed here
    const double* at = a + (t0 - i0);
    double* ct = c + (t0 - i0);
    const blaslong jc = std::max(j0, n12);
    if (jc < j1)
        kt.chain(i1 - t0, j1 - jc, k, alpha, 0.0, kStoreFma, at, lda, b + (jc - j0) * ldb, ldb,
                 ct + (jc - j0) * ldc, ldc);
    const blaslong jt = std::min(j1, n12);
    for (blaslong j = j0; j < jt; ++j)
        for (blaslong i = t0; i < i1; ++i) {
            // the 4-row tile (two partial sums) comes first, then the 2- and 1-row tiles (four)
            const int lanes = ((m & 4) && i < rs + 4) ? 2 : 4;
            const double acc = lanes_accumulate(lanes, k, a + (i - i0), lda, b + (j - j0) * ldb);
            double& cij = c[(i - i0) + (j - j0) * ldc];
            cij = std::fma(acc, alpha, cij);
        }
}

// ================================================== small-matrix kernels
namespace {

// _mm512_reduce_add_pd as expanded by GCC: ((w4+w0)+(w6+w2)) + ((w5+w1)+(w7+w3)).
inline double reduce_g(const double* w) {
    const double t0 = w[4] + w[0], t1 = w[5] + w[1], t2 = w[6] + w[2], t3 = w[7] + w[3];
    const double u0 = t2 + t0, u1 = t3 + t1;
    return u0 + u1;
}
// REDUCE_4 of the small kernels: ((w0+w1)+(w2+w3)) + ((w4+w5)+(w6+w7)).
inline double reduce_p(const double* w) {
    const double r0 = w[0] + w[1], r4 = w[4] + w[5];
    const double r1 = w[2] + w[3], r5 = w[6] + w[7];
    const double t0 = r0 + r1, t4 = r4 + r5;
    return t0 + t4;
}

// Eight partial sums over l (lane l % 8), both operands contiguous in l with
// strides sa and sb.
inline void dot8(blaslong k, const double* x, blaslong sx, const double* y, blaslong sy,
                 double* w) {
    for (int q = 0; q < 8; ++q) w[q] = 0.0;
    for (blaslong l = 0; l < k; ++l) w[l & 7] = std::fma(x[l * sx], y[l * sy], w[l & 7]);
}

enum Red { kRedP, kRedG };

// Store of a dot-like element. P-type (REDUCE_4): s = alpha * P, then the
// B0 store or fma(C, beta, s) (inline asm vfmadd231pd). G-type
// (_mm512_reduce_add_pd): B0 stores alpha * G; with beta the C expression
// alpha * G + beta * C is contracted by GCC 14 as fma(beta, C, alpha * G)
// in the 2-row blocks (the two rows are vectorized together) and as
// fma(alpha, G, beta * C) in the 1-row blocks (checked in the library's
// dgemm_small_kernel_{nn,tn}_COOPERLAKE).
inline void dot_store(Red red, bool two_rows, const double* w, double alpha, double beta, bool b0,
                      double* cij) {
    if (red == kRedP) {
        const double s = alpha * reduce_p(w);
        *cij = b0 ? s : std::fma(*cij, beta, s);
    } else {
        const double g = reduce_g(w);
        if (b0)
            *cij = alpha * g;
        else if (two_rows)
            *cij = std::fma(beta, *cij, alpha * g);
        else
            *cij = std::fma(alpha, g, beta * *cij);
    }
}

// The dot-style block structure shared by the TN kernel (all rows) and the
// NN kernel (its last 1..4 rows when K >= 16): 4-row blocks use REDUCE_4 for
// every column; 2-row and 1-row blocks use REDUCE_4 for 4-column groups and
// _mm512_reduce_add_pd for column pairs and single columns.
template <class RowPtr>
void dot_rows(blaslong i0, blaslong M, blaslong N, blaslong K, RowPtr row, blaslong srow,
              const double* B, blaslong ldb, double alpha, double beta, bool b0, double* C,
              blaslong ldc) {
    double w[8];
    const blaslong rel = M - i0;
    const blaslong m4 = i0 + (rel & ~blaslong{3});
    const blaslong m2 = i0 + (rel & ~blaslong{1});
    const blaslong n4 = N & ~blaslong{3};
    const blaslong n2 = N & ~blaslong{1};
    blaslong i = i0;
    for (; i < m4; i += 4)
        for (blaslong j = 0; j < N; ++j)
            for (blaslong q = 0; q < 4; ++q) {
                dot8(K, row(i + q), srow, B + j * ldb, 1, w);
                dot_store(kRedP, false, w, alpha, beta, b0, &C[(i + q) + j * ldc]);
            }
    auto row_block = [&](blaslong r0, blaslong rows) {
        for (blaslong j = 0; j < N; ++j) {
            const Red red = (j < n4) ? kRedP : kRedG;
            (void)n2;
            for (blaslong q = 0; q < rows; ++q) {
                dot8(K, row(r0 + q), srow, B + j * ldb, 1, w);
                dot_store(red, rows == 2, w, alpha, beta, b0, &C[(r0 + q) + j * ldc]);
            }
        }
    };
    for (; i < m2; i += 2) row_block(i, 2);
    for (; i < M; i += 1) row_block(i, 1);
}

void small_nn(blaslong M, blaslong N, blaslong K, const double* A, blaslong lda, double alpha,
              const double* B, blaslong ldb, double beta, bool b0, double* C, blaslong ldc) {
    const KernelTable& kt = kernels();
    const int store = b0 ? kStoreMul : kStoreMulBeta;
    const blaslong m8 = M & ~blaslong{7};
    kt.chain(m8, N, K, alpha, beta, store, A, lda, B, ldb, C, ldc);
    const blaslong mm = M - m8;
    if (!mm) return;
    if (mm > 4 || K < 16) {
        kt.chain(mm, N, K, alpha, beta, store, A + m8, lda, B, ldb, C + m8, ldc);
        return;
    }
    auto row = [&](blaslong i) { return A + i; };
    dot_rows(m8, M, N, K, row, lda, B, ldb, alpha, beta, b0, C, ldc);
}

void small_tn(blaslong M, blaslong N, blaslong K, const double* A, blaslong lda, double alpha,
              const double* B, blaslong ldb, double beta, bool b0, double* C, blaslong ldc) {
    auto row = [&](blaslong i) { return A + i * lda; };
    dot_rows(0, M, N, K, row, 1, B, ldb, alpha, beta, b0, C, ldc);
}

// NT / TT small kernels: one FMA chain per element (B and/or A transposed).
void small_xt(bool ta, blaslong M, blaslong N, blaslong K, const double* A, blaslong lda,
              double alpha, const double* B, blaslong ldb, double beta, bool b0, double* C,
              blaslong ldc) {
    std::vector<double> bt(static_cast<std::size_t>(K * N));
    for (blaslong j = 0; j < N; ++j)
        for (blaslong l = 0; l < K; ++l) bt[static_cast<std::size_t>(l + j * K)] = B[j + l * ldb];
    std::vector<double> at;
    const double* aview = A;
    blaslong aview_ld = lda;
    if (ta) {
        at.resize(static_cast<std::size_t>(M * K));
        for (blaslong l = 0; l < K; ++l)
            for (blaslong i = 0; i < M; ++i) at[static_cast<std::size_t>(i + l * M)] = A[l + i * lda];
        aview = at.data();
        aview_ld = std::max<blaslong>(M, 1);
    }
    kernels().chain(M, N, K, alpha, beta, b0 ? kStoreMul : kStoreMulBeta, aview, aview_ld,
                    bt.data(), std::max<blaslong>(K, 1), C, ldc);
}

}  // namespace

// ============================================================ level3.c
namespace {

void beta_operation(blaslong m, blaslong n, double beta, double* c, blaslong ldc) {
    if (m == ldc && beta == 0.0) {
        std::memset(c, 0, static_cast<std::size_t>(m * n) * sizeof(double));
        return;
    }
    if (m == 0 || n == 0) return;
    for (blaslong j = 0; j < n; ++j) {
        double* cj = c + j * ldc;
        if (beta == 0.0)
            for (blaslong i = 0; i < m; ++i) cj[i] = 0.0;
        else
            for (blaslong i = 0; i < m; ++i) cj[i] = cj[i] * beta;
    }
}

void gemm_driver(int transa, int transb, blaslong M, blaslong N, blaslong K, double alpha,
                 const double* a, blaslong lda, const double* b, blaslong ldb, double beta,
                 double* c, blaslong ldc) {
    if (beta != 1.0) beta_operation(M, N, beta, c, ldc);
    if (K == 0) return;
    if (alpha == 0.0) return;
    const blaslong l2size = gemm_p() * gemm_q();
    (void)l2size;
    std::vector<double> apack, bpack;
    for (blaslong js = 0; js < N; js += gemm_r()) {
        const blaslong min_j = std::min(N - js, gemm_r());
        blaslong min_l = 0;
        for (blaslong ls = 0; ls < K; ls += min_l) {
            min_l = K - ls;
            if (min_l >= gemm_q() * 2) {
                min_l = gemm_q();
            } else if (min_l > gemm_q()) {
                min_l = ((min_l / 2 + kUnrollM - 1) / kUnrollM) * kUnrollM;
            }
            // B block (min_l x min_j) as a column-major view.
            const double* bv;
            blaslong ldbv;
            if (transb & 1) {
                bpack.resize(static_cast<std::size_t>(min_l * min_j));
                for (blaslong j = 0; j < min_j; ++j)
                    for (blaslong l = 0; l < min_l; ++l)
                        bpack[static_cast<std::size_t>(l + j * min_l)] = b[(js + j) + (ls + l) * ldb];
                bv = bpack.data();
                ldbv = min_l;
            } else {
                bv = b + ls + js * ldb;
                ldbv = ldb;
            }
            auto a_view = [&](blaslong is, blaslong min_i, blaslong* ldav) -> const double* {
                if (transa & 1) {
                    apack.resize(static_cast<std::size_t>(min_i * min_l));
                    for (blaslong l = 0; l < min_l; ++l)
                        for (blaslong i = 0; i < min_i; ++i)
                            apack[static_cast<std::size_t>(i + l * min_i)] = a[(ls + l) + (is + i) * lda];
                    *ldav = min_i;
                    return apack.data();
                }
                *ldav = lda;
                return a + is + ls * lda;
            };
            blaslong min_i = M;
            if (min_i >= gemm_p() * 2) {
                min_i = gemm_p();
            } else if (min_i > gemm_p()) {
                min_i = ((min_i / 2 + kUnrollM - 1) / kUnrollM) * kUnrollM;
            }
            {
                blaslong ldav;
                const double* av = a_view(0, min_i, &ldav);
                // First row block: the kernel is called on column chunks of
                // at most 3*GEMM_UNROLL_N = 6 columns, so no 12-column tile
                // occurs and every element is one FMA chain.
                kernels().chain(min_i, min_j, min_l, alpha, 0.0, kStoreFma, av, ldav, bv, ldbv,
                                c + js * ldc, ldc);
            }
            for (blaslong is = min_i; is < M; is += min_i) {
                min_i = M - is;
                if (min_i >= gemm_p() * 2) {
                    min_i = gemm_p();
                } else if (min_i > gemm_p()) {
                    min_i = ((min_i / 2 + kUnrollM - 1) / kUnrollM) * kUnrollM;
                }
                blaslong ldav;
                const double* av = a_view(is, min_i, &ldav);
                gemm_kernel(min_i, min_j, min_l, alpha, av, ldav, bv, ldbv, c + is + js * ldc, ldc);
            }
        }
    }
}

}  // namespace

// The K panels [ls, ls + min_l) of the level-3 driver for inner dimension K.
blaslong gemm_panel_length(blaslong K, blaslong ls) {
    blaslong min_l = K - ls;
    if (min_l >= gemm_q() * 2) {
        min_l = gemm_q();
    } else if (min_l > gemm_q()) {
        min_l = ((min_l / 2 + kUnrollM - 1) / kUnrollM) * kUnrollM;
    }
    return min_l;
}

blaslong gemm_k_panel_floor(blaslong K, blaslong l) {
    blaslong ls = 0;
    while (ls < K) {
        const blaslong next = ls + gemm_panel_length(K, ls);
        if (next > l) break;
        ls = next;
    }
    return ls;
}

blaslong gemm_nn_chain_rows(blaslong M) {
    if (M <= 0) return 0;
    auto block = [](blaslong rest) {
        blaslong min_i = rest;
        if (min_i >= gemm_p() * 2) {
            min_i = gemm_p();
        } else if (min_i > gemm_p()) {
            min_i = ((min_i / 2 + kUnrollM - 1) / kUnrollM) * kUnrollM;
        }
        return min_i;
    };
    // The first row block runs the chain kernel on all its rows.
    for (blaslong is = block(M); is < M;) {
        const blaslong min_i = block(M - is);
        if (min_i & 7) return is + (min_i & ~blaslong{7});
        is += min_i;
    }
    return M;
}

bool gemm_nn_part(blaslong M, blaslong N, blaslong K, double alpha, const double* a, blaslong lda,
                  const double* b, blaslong ldb, double* c, blaslong ldc, blaslong r0, blaslong r1,
                  blaslong c0, blaslong c1, blaslong k0, blaslong k1) {
    if (M <= 0 || N <= 0 || K < 0 || r0 < 0 || r1 > M || r0 > r1 || c0 < 0 || c1 > N || c0 > c1 ||
        k0 < 0 || k1 > K || k0 > k1)
        return false;
    if (gemm_k_panel_floor(K, k0) != k0 || (k1 < K && gemm_k_panel_floor(K, k1) != k1)) return false;
    if (r0 == r1 || c0 == c1) return true;
    if (k0 == 0)  // the beta = 0 step of the driver
        for (blaslong j = c0; j < c1; ++j)
            for (blaslong i = r0; i < r1; ++i) c[(i - r0) + (j - c0) * ldc] = 0.0;
    if (K == 0 || alpha == 0.0) return true;
    for (blaslong js = 0; js < N; js += gemm_r()) {
        const blaslong min_j = std::min(N - js, gemm_r());
        const blaslong cj0 = std::max(c0, js), cj1 = std::min(c1, js + min_j);
        if (cj0 >= cj1) continue;
        blaslong min_l = 0;
        for (blaslong ls = 0; ls < K && ls < k1; ls += min_l) {
            min_l = gemm_panel_length(K, ls);
            if (ls < k0) continue;
            const double* bv = b + (ls - k0) + (cj0 - c0) * ldb;
            double* cv = c + (cj0 - c0) * ldc;
            blaslong min_i = M;
            if (min_i >= gemm_p() * 2) {
                min_i = gemm_p();
            } else if (min_i > gemm_p()) {
                min_i = ((min_i / 2 + kUnrollM - 1) / kUnrollM) * kUnrollM;
            }
            // First row block: one FMA chain per element.
            {
                const blaslong i0 = r0, i1 = std::min(r1, min_i);
                if (i0 < i1)
                    kernels().chain(i1 - i0, cj1 - cj0, min_l, alpha, 0.0, kStoreFma,
                                    a + (i0 - r0) + (ls - k0) * lda, lda, bv, ldb, cv + (i0 - r0), ldc);
            }
            for (blaslong is = min_i; is < M && is < r1; is += min_i) {
                min_i = M - is;
                if (min_i >= gemm_p() * 2) {
                    min_i = gemm_p();
                } else if (min_i > gemm_p()) {
                    min_i = ((min_i / 2 + kUnrollM - 1) / kUnrollM) * kUnrollM;
                }
                const blaslong i0 = std::max(r0, is), i1 = std::min(r1, is + min_i);
                if (i0 >= i1) continue;
                gemm_kernel_part(min_i, min_j, min_l, alpha, a + (i0 - r0) + (ls - k0) * lda, lda, bv,
                                 ldb, cv + (i0 - r0), ldc, i0 - is, i1 - is, cj0 - js, cj1 - js);
            }
        }
    }
    return true;
}

}  // namespace detail

// ======================================================= dgemm_ interface
namespace detail {
void dgemm_entry(const char* transa_p, const char* transb_p, const int* m_p, const int* n_p,
           const int* k_p, const double* alpha_p, const double* a, const int* lda_p,
           const double* b, const int* ldb_p, const double* beta_p, double* c, const int* ldc_p,
           std::size_t, std::size_t) {
    const blaslong m = *m_p, n = *n_p, k = *k_p;
    const blaslong lda = *lda_p, ldb = *ldb_p, ldc = *ldc_p;
    const double alpha = *alpha_p, beta = *beta_p;
    char ta = static_cast<char>(std::toupper(static_cast<unsigned char>(*transa_p)));
    char tb = static_cast<char>(std::toupper(static_cast<unsigned char>(*transb_p)));
    int transa = -1, transb = -1;
    if (ta == 'N') transa = 0;
    if (ta == 'T') transa = 1;
    if (ta == 'R') transa = 0;
    if (ta == 'C') transa = 1;
    if (tb == 'N') transb = 0;
    if (tb == 'T') transb = 1;
    if (tb == 'R') transb = 0;
    if (tb == 'C') transb = 1;
    const blaslong nrowa = (transa & 1) ? k : m;
    const blaslong nrowb = (transb & 1) ? n : k;
    blasint info = 0;
    if (ldc < m) info = 13;
    if (ldb < nrowb) info = 10;
    if (lda < nrowa) info = 8;
    if (k < 0) info = 5;
    if (n < 0) info = 4;
    if (m < 0) info = 3;
    if (transb < 0) info = 2;
    if (transa < 0) info = 1;
    if (info) {
        xerbla("DGEMM ", info);
        return;
    }
    if (m == 0 || n == 0) return;
    // dgemm_small_kernel_permit_skylakex.c
    const double mnk = static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
    bool small = !(mnk > 100.0 * 100.0 * 100.0);
    if (small && transa && !transb && (m * n > 1200 || k < 32)) small = false;
    if (small) {
        const bool b0 = (beta == 0.0);
        if (!transa && !transb)
            small_nn(m, n, k, a, lda, alpha, b, ldb, beta, b0, c, ldc);
        else if (transa && !transb)
            small_tn(m, n, k, a, lda, alpha, b, ldb, beta, b0, c, ldc);
        else
            small_xt(transa != 0, m, n, k, a, lda, alpha, b, ldb, beta, b0, c, ldc);
        return;
    }
    gemm_driver(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}
}  // namespace detail

}  // namespace tnx_ob033
