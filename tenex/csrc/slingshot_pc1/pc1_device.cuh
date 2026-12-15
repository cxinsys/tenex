// CUDA kernels of the first principal component of a single-cluster Slingshot lineage
// (shared code: pc1_svd.h). The cell-scale steps run as grid kernels with the element
// functions of the shared code:
//   * column means: one thread per column, a sequential binary80 sum over the rows in
//     row order (the operation order of the reference; documented exception to the rule
//     that no thread sums cell-scale data);
//   * centering, DLANGE('M'), DLASCL: one thread per element;
//   * DLARFG of each Householder vector: one block; its DNRM2 runs the four
//     extended-precision lanes of nrm2.S in four threads, each a sequential binary80
//     sum (the same documented exception), its DSCAL uses the whole block;
//   * DLARF1F from the left (tall path): lastv and lastc by atomic maxima, the DGEMV_T
//     values of each column in each 2048-row block of dgemv_t_4.c in one thread, their
//     sum over the blocks and the tail rows in one thread per column (at most
//     rows / 2048 + 3 additions), DGER with one thread per element;
//   * DLARF1F from the right (wide path, at most 128 rows): one thread per row for the
//     DGEMV_N row, which the reference evaluates as one FMA chain over the columns, and
//     DGER with one thread per element;
//   * the product of the wide path, VT = VT_L Q: one thread per element.
// The bidiagonal phase (DGEBD2, DBDSDC, DORMBR('P') of a matrix with at most 128 rows
// or columns) runs in one block of kBlockThreads threads (Team of pc1_svd.h).
// Every number stays on the device; the host reads one int32 status record at the end.
// Build with --fmad=false and without fast-math.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "pc1_svd.h"

namespace tnx_pt::slingshot_pc1 {

constexpr int kBlockThreads = 256;
constexpr int kGridThreads = 256;
constexpr int64_t kMaxGridBlocks = 4096;

// Device record of one evaluation.
struct DeviceState {
    unsigned long long anrm_bits;    // max |a| as bits (non-negative doubles order as integers)
    unsigned long long lastv_index;  // largest r >= 1 with v[r] != 0 (lastv = 1 + this)
    unsigned long long lastc;        // ILADLC / ILADLR result
    // The record the host reads: status (StatusBit values), INFO of DGESDD, whether the
    // first singular value is finite.
    int32_t status;
    int32_t info;
    int32_t first_value_finite;
    int32_t nan_seen;
    int32_t team_flag;
    int32_t scaling;
    int32_t steps;
    int32_t pad;
    double anrm;
    double mul[6];
};

// Device buffers of one evaluation (sizes in device_buffer_doubles).
struct DeviceBuffers {
    double* a;         // rows x cols, column-major: the centered rows, then the factors
    double* means;     // cols
    double* tau;       // minmn
    double* work;      // max(rows, cols)
    double* partial;   // gemv_t_blocks(rows) x cols (tall path), rows x (cols / 4 + 1) (wide)
    double* small;     // small_work_doubles(plan)
    double* singular;  // minmn
    double* vt;        // minmn x cols, column-major (full only)
    double* loading;   // cols
    double* sdev;      // 1
    DeviceState* state;
};

inline int64_t grid_for(int64_t n) {
    int64_t blocks = (n + kGridThreads - 1) / kGridThreads;
    if (blocks < 1) blocks = 1;
    return blocks < kMaxGridBlocks ? blocks : kMaxGridBlocks;
}

__device__ inline idx global_thread() {
    return blockIdx.x * static_cast<idx>(blockDim.x) + threadIdx.x;
}
__device__ inline idx grid_stride() { return gridDim.x * static_cast<idx>(blockDim.x); }

// ------------------------------------------------------------ preparation
__global__ void finite_kernel(const double* x, idx n, DeviceState* s) {
    bool bad = false;
    for (idx e = global_thread(); e < n; e += grid_stride())
        if (!sg_isfinite(x[e])) bad = true;
    if (bad) atomicOr(&s->status, int32_t{kStatusNonfiniteInput});
}

__global__ void mean_kernel(const double* x, idx rows, idx cols, double* means) {
    const idx c = global_thread();
    if (c >= cols) return;
    means[c] = SoftBinary80::column_mean(rows, x + c, cols);
}

// a = x - mean in column-major order, and DLANGE('M') of a.
__global__ void center_kernel(const double* x, idx rows, idx cols, const double* means,
                              double* a, DeviceState* s) {
    unsigned long long largest = 0;
    bool nan_seen = false;
    for (idx e = global_thread(); e < rows * cols; e += grid_stride()) {
        const idx c = e / rows, r = e % rows;
        const double v = d_sub(x[r * cols + c], means[c]);
        a[e] = v;
        const double m = sg_fabs(v);
        if (sg_isnan(m)) {
            nan_seen = true;
        } else {
            const unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(m));
            if (bits > largest) largest = bits;
        }
    }
    __shared__ unsigned long long block_max[kGridThreads];
    block_max[threadIdx.x] = largest;
    __syncthreads();
    for (int width = blockDim.x / 2; width > 0; width /= 2) {
        if (static_cast<int>(threadIdx.x) < width &&
            block_max[threadIdx.x + width] > block_max[threadIdx.x])
            block_max[threadIdx.x] = block_max[threadIdx.x + width];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicMax(&s->anrm_bits, block_max[0]);
    if (nan_seen) atomicOr(&s->nan_seen, 1);
}

// Scaling decision of DGESDD and the DLASCL multipliers.
__global__ void scaling_kernel(DeviceState* s) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    if (s->nan_seen) {
        s->info = -4;
        return;
    }
    const double anrm = __longlong_as_double(static_cast<long long>(s->anrm_bits));
    s->anrm = anrm;
    if (!sg_isfinite(anrm)) {
        // A centered coordinate left the binary64 range: no factorization (the iterative
        // kernels skip when info is not zero).
        s->status |= kStatusCenteredOverflow;
        s->info = -4;
        return;
    }
    s->scaling = gesdd_scaling(anrm);
    s->steps = 0;
    if (s->scaling != 0) {
        const ScaleSteps steps =
            dlascl_steps(anrm, s->scaling == 1 ? kGesddSmall : kGesddBig);
        s->steps = steps.count;
        if (steps.count > 6) s->status |= kStatusOutsideDomain;
        for (int q = 0; q < 6; ++q) s->mul[q] = (q < steps.count) ? steps.mul[q] : 1.0;
    }
}

__global__ void scale_kernel(double* a, idx n, const DeviceState* s) {
    if (s->info != 0 || s->scaling == 0 || s->steps <= 0 || s->steps > 6) return;
    const int steps = s->steps;
    for (idx e = global_thread(); e < n; e += grid_stride()) {
        double v = a[e];
        for (int q = 0; q < steps; ++q) v = d_mul(v, s->mul[q]);
        a[e] = v;
    }
}

// ------------------------------------------------------------ Householder steps
// DLARFG of one vector in one block; resets the lastv / lastc record of the following
// DLARF1F.
__global__ void __launch_bounds__(kBlockThreads)
dlarfg_kernel(double* alpha, double* x, idx n, idx incx, double* tau, DeviceState* s) {
    __shared__ __align__(16) unsigned char scratch[kTeamScratchBytes];
    const Team t{static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x), scratch, &s->team_flag};
    dlarfg<SoftBinary80>(t, n, alpha, x, incx, tau);
    if (t.leader()) {
        s->lastv_index = 0;
        s->lastc = 0;
    }
}

__global__ void reset_kernel(DeviceState* s) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        s->lastv_index = 0;
        s->lastc = 0;
    }
}

// lastv of DLARF1F: the largest r >= 1 with v[r] != 0 (v has n elements).
__global__ void lastv_kernel(const double* v, idx n, idx incv, const double* tau,
                             DeviceState* s) {
    if (*tau == 0.0) return;
    unsigned long long largest = 0;
    for (idx r = 1 + global_thread(); r < n; r += grid_stride())
        if (v[r * incv] != 0.0) largest = static_cast<unsigned long long>(r);
    if (largest > 0) atomicMax(&s->lastv_index, largest);
}

// lastc = ILADLC(lastv, ncols, C): the last column with a nonzero in rows [0, lastv).
__global__ void lastc_left_kernel(const double* c, idx ncols, idx ldc, const double* tau,
                                  DeviceState* s) {
    if (*tau == 0.0) return;
    const idx lastv = 1 + static_cast<idx>(s->lastv_index);
    for (idx j = global_thread(); j < ncols; j += grid_stride())
        for (idx r = 0; r < lastv; ++r)
            if (c[r + j * ldc] != 0.0) {
                atomicMax(&s->lastc, static_cast<unsigned long long>(j + 1));
                break;
            }
}

// lastc = ILADLR(mrows, lastv, C): the last row with a nonzero in columns [0, lastv).
__global__ void lastc_right_kernel(const double* c, idx mrows, idx ldc, const double* tau,
                                   DeviceState* s) {
    if (*tau == 0.0) return;
    const idx lastv = 1 + static_cast<idx>(s->lastv_index);
    for (idx j = global_thread(); j < lastv; j += grid_stride())
        for (idx r = mrows - 1; r >= 0; --r)
            if (c[r + j * ldc] != 0.0) {
                atomicMax(&s->lastc, static_cast<unsigned long long>(r + 1));
                break;
            }
}

// DGEMV_T of DLARF1F('L'): the value of column j in row block b (A = C + 1, x = v + 1).
__global__ void gemv_t_block_kernel(const double* c, idx ldc, const double* v, const double* tau,
                                    const DeviceState* s, idx ncols_max, idx blocks_max,
                                    double* partial) {
    if (*tau == 0.0) return;
    const idx lastv = 1 + static_cast<idx>(s->lastv_index);
    const idx lastc = static_cast<idx>(s->lastc);
    const idx mg = lastv - 1;
    if (lastc == 0 || mg == 0) return;
    const idx blocks = gemv_t_blocks(mg);
    for (idx e = global_thread(); e < blocks_max * ncols_max; e += grid_stride()) {
        const idx b = e / ncols_max, j = e % ncols_max;
        if (j >= lastc || b >= blocks) continue;
        const idx row = b * kGemvNbMax;
        partial[e] = gemv_t_block_value(gemv_t_kernel(j, lastc), gemv_t_block_rows(b, mg),
                                        c + 1 + row + j * ldc, v + 1 + row, 1);
    }
}

// The rest of DLARF1F('L') for column j: the block values in block order, the tail rows,
// the two DAXPY steps (or the DSCAL of lastv == 1).
__global__ void gemv_t_finish_kernel(double* c, idx ldc, const double* v, const double* tau,
                                     const DeviceState* s, idx ncols_max, const double* partial,
                                     double* work) {
    const double tauv = *tau;
    if (tauv == 0.0) return;
    const idx lastv = 1 + static_cast<idx>(s->lastv_index);
    const idx lastc = static_cast<idx>(s->lastc);
    for (idx j = global_thread(); j < lastc; j += grid_stride()) {
        if (lastv == 1) {
            const double f = d_sub(1.0, tauv);
            if (f != 1.0) c[j * ldc] = d_mul(c[j * ldc], f);
            continue;
        }
        const idx mg = lastv - 1;
        const int kernel = gemv_t_kernel(j, lastc);
        double y = 0.0;
        const idx blocks = gemv_t_blocks(mg);
        for (idx b = 0; b < blocks; ++b)
            y = gemv_t_add_block(kernel, y, partial[b * ncols_max + j], 1.0, 1);
        const idx m1 = mg & -4;
        y = gemv_t_tail(j, mg, lastc, 1.0, c + 1 + m1, ldc, v + 1 + m1, 1, 1, y);
        const double wj = d_fma(1.0, c[j * ldc], y);
        work[j] = wj;
        c[j * ldc] = d_fma(-tauv, wj, c[j * ldc]);
    }
}

// DGER of DLARF1F('L'): C(1 + r, j) = fma(-tau work[j], v[1 + r], C(1 + r, j)).
__global__ void ger_left_kernel(double* c, idx ldc, const double* v, const double* tau,
                                const DeviceState* s, idx mrows_max, idx ncols_max,
                                const double* work) {
    const double tauv = *tau;
    const idx mg = static_cast<idx>(s->lastv_index);
    const idx lastc = static_cast<idx>(s->lastc);
    if (tauv == 0.0 || mg == 0 || lastc == 0) return;
    for (idx e = global_thread(); e < mrows_max * ncols_max; e += grid_stride()) {
        const idx r = e % mrows_max, j = e / mrows_max;
        if (r >= mg || j >= lastc) continue;
        c[1 + r + j * ldc] = d_fma(d_mul(-tauv, work[j]), v[1 + r], c[1 + r + j * ldc]);
    }
}

// The 4x4 kernel values of the DGEMV_N of DLARF1F('R') (A = C(:, 1:), x = v + incv): row
// r < lastc & -4, column group g, stored at groups[g * rows_max + r].
__global__ void gemv_n_groups_kernel(const double* c, idx ldc, const double* v, idx incv,
                                     const double* tau, const DeviceState* s, idx rows_max,
                                     idx groups_max, double* groups) {
    if (*tau == 0.0) return;
    const idx lastv = 1 + static_cast<idx>(s->lastv_index);
    const idx lastc = static_cast<idx>(s->lastc);
    const idx n1 = (lastv - 1) >> 2;
    const idx m1 = lastc & -4;
    for (idx e = global_thread(); e < rows_max * groups_max; e += grid_stride()) {
        const idx r = e % rows_max, g = e / rows_max;
        if (r >= m1 || g >= n1) continue;
        groups[e] = gemv_n_group(r, g, c + ldc, ldc, v + incv, incv);
    }
}

// DGEMV_N row of DLARF1F('R') (from the group values) and its two DAXPY steps (or the
// DSCAL of lastv == 1).
__global__ void gemv_n_row_kernel(double* c, idx ldc, const double* v, idx incv,
                                  const double* tau, const DeviceState* s, double* work,
                                  const double* groups, idx rows_max) {
    const double tauv = *tau;
    if (tauv == 0.0) return;
    const idx lastv = 1 + static_cast<idx>(s->lastv_index);
    const idx lastc = static_cast<idx>(s->lastc);
    for (idx r = global_thread(); r < lastc; r += grid_stride()) {
        if (lastv == 1) {
            const double f = d_sub(1.0, tauv);
            if (f != 1.0) c[r] = d_mul(c[r], f);
            continue;
        }
        const double y = gemv_n_row(r, lastc, lastv - 1, 1.0, c + ldc, ldc, v + incv, incv, 0.0, 1,
                                    groups, rows_max);
        const double wr = d_fma(1.0, c[r], y);
        work[r] = wr;
        c[r] = d_fma(-tauv, wr, c[r]);
    }
}

// DGER of DLARF1F('R'): C(r, 1 + j) = fma(-tau v[1 + j], work[r], C(r, 1 + j)).
__global__ void ger_right_kernel(double* c, idx ldc, const double* v, idx incv,
                                 const double* tau, const DeviceState* s, idx mrows_max,
                                 idx ncols_max, const double* work) {
    const double tauv = *tau;
    const idx nc = static_cast<idx>(s->lastv_index);
    const idx lastc = static_cast<idx>(s->lastc);
    if (tauv == 0.0 || nc == 0 || lastc == 0) return;
    for (idx e = global_thread(); e < mrows_max * ncols_max; e += grid_stride()) {
        const idx r = e % mrows_max, j = e / mrows_max;
        if (r >= lastc || j >= nc) continue;
        c[r + (1 + j) * ldc] = d_fma(d_mul(-tauv, v[(1 + j) * incv]), work[r], c[r + (1 + j) * ldc]);
    }
}

// DSCAL(n, -tau, x, incx) of DORGL2.
__global__ void dscal_neg_tau_kernel(double* x, idx n, idx incx, const double* tau) {
    const double alpha = -*tau;
    if (incx <= 0 || n <= 0 || alpha == 1.0) return;
    for (idx j = global_thread(); j < n; j += grid_stride()) x[j * incx] = d_mul(x[j * incx], alpha);
}

// The end of step i of DORGL2 (zero-based): A(i, i) = 1 - tau, A(i, 0..i-1) = 0.
__global__ void orgl2_row_kernel(double* a, idx lda, idx i, const double* tau, DeviceState* s) {
    for (idx l = global_thread(); l <= i; l += grid_stride())
        a[i + l * lda] = (l == i) ? d_sub(1.0, *tau) : 0.0;
    if (global_thread() == 0) {
        s->lastv_index = 0;
        s->lastc = 0;
    }
}

// The matrix that enters DGEBD2: the triangle R (upper) or L (lower) with zeros, or the
// whole matrix.
__global__ void copy_small_kernel(const double* a, idx lda, idx m, idx n, int part,
                                  double* b) {
    for (idx e = global_thread(); e < m * n; e += grid_stride()) {
        const idx i = e % m, j = e / m;
        const bool keep = (part == 0) || (part == 1 && i <= j) || (part == 2 && i >= j);
        b[e] = keep ? a[i + j * lda] : 0.0;
    }
}

// ------------------------------------------------------------ bidiagonal phase
__global__ void __launch_bounds__(kBlockThreads)
bidiagonal_kernel(Plan p, double* small, DeviceState* s, double* singular, double* vt_full,
                  double* loading, double* sdev, int full) {
    __shared__ __align__(16) unsigned char scratch[kTeamScratchBytes];
    const Team t{static_cast<int>(threadIdx.x), static_cast<int>(blockDim.x), scratch, &s->team_flag};
    if (s->info != 0) return;
    const SmallWork w = bind_small_work(small, p);
    bidiagonal_phase<SoftBinary80>(t, p, w, s->anrm, s->scaling, &s->info);
    const idx k = p.minmn;
    PC1_FOR(t, i, k) singular[i] = w.d[i];
    if (p.path != kPathWide) {
        PC1_FOR(t, j, p.cols) loading[j] = w.vt[j * k];
        if (full) PC1_FOR(t, e, k * p.cols) vt_full[e] = w.vt[e];
    }
    if (t.leader()) {
        sdev[0] = first_standard_deviation(w.d[0], p.rows);
        s->first_value_finite = sg_isfinite(w.d[0]) ? 1 : 0;
        s->status |= s->team_flag & kStatusOutsideDomain;
    }
}

// VT = VT_L Q of the wide path: row 0 (the loading) or every row.
__global__ void wide_vt_kernel(idx rows, idx cols, const double* vtl, const double* q,
                               double* loading, double* vt_full, int full,
                               const DeviceState* s) {
    if (s->info != 0) return;
    const idx count_rows = full ? rows : 1;
    for (idx e = global_thread(); e < count_rows * cols; e += grid_stride()) {
        const idx i = e % count_rows, j = e / count_rows;
        const double v = wide_vt_element(rows, cols, vtl, q, i, j);
        if (i == 0) loading[j] = v;
        if (full) vt_full[j * rows + i] = v;
    }
}

// ------------------------------------------------------------ driver
inline int64_t partial_doubles(const Plan& p) {
    if (p.path == kPathTall) return gemv_t_blocks(p.rows) * p.cols;
    if (p.path == kPathWide) return p.rows * (p.cols / 4 + 1);
    return 1;
}

inline int64_t device_buffer_doubles(const Plan& p, bool full) {
    const int64_t partial = partial_doubles(p);
    return padded8(p.rows * p.cols) + padded8(p.cols) + padded8(p.minmn) +
           padded8(imax(p.rows, p.cols)) + padded8(partial) + padded8(small_work_doubles(p)) +
           padded8(p.minmn) + padded8(full ? p.minmn * p.cols : 1) + padded8(p.cols) + 8 +
           padded8(static_cast<int64_t>((sizeof(DeviceState) + 7) / 8));
}

inline DeviceBuffers bind_device_buffers(double* base, const Plan& p, bool full) {
    DeviceBuffers b;
    double* q = base;
    b.a = q;
    q += padded8(p.rows * p.cols);
    b.means = q;
    q += padded8(p.cols);
    b.tau = q;
    q += padded8(p.minmn);
    b.work = q;
    q += padded8(imax(p.rows, p.cols));
    b.partial = q;
    q += padded8(partial_doubles(p));
    b.small = q;
    q += padded8(small_work_doubles(p));
    b.singular = q;
    q += padded8(p.minmn);
    b.vt = q;
    q += padded8(full ? p.minmn * p.cols : 1);
    b.loading = q;
    q += padded8(p.cols);
    b.sdev = q;
    q += 8;
    b.state = reinterpret_cast<DeviceState*>(q);
    return b;
}

// Launches the whole evaluation on `stream` (x: rows x cols, row-major, on the device).
// The caller reads b.state afterwards.
inline cudaError_t run_on_device(const Plan& p, const double* x, const DeviceBuffers& b,
                                 cudaStream_t stream, bool full) {
    const idx m = p.rows, n = p.cols, k = p.minmn;
    cudaError_t err = cudaMemsetAsync(b.state, 0, sizeof(DeviceState), stream);
    if (err != cudaSuccess) return err;
    finite_kernel<<<grid_for(m * n), kGridThreads, 0, stream>>>(x, m * n, b.state);
    mean_kernel<<<grid_for(n), kGridThreads, 0, stream>>>(x, m, n, b.means);
    center_kernel<<<grid_for(m * n), kGridThreads, 0, stream>>>(x, m, n, b.means, b.a, b.state);
    scaling_kernel<<<1, 1, 0, stream>>>(b.state);
    scale_kernel<<<grid_for(m * n), kGridThreads, 0, stream>>>(b.a, m * n, b.state);
    const SmallWork w = bind_small_work(b.small, p);
    double* a = b.a;
    const idx lda = m;
    if (p.path == kPathTall) {
        const idx blocks_max = gemv_t_blocks(m);
        for (idx i = 0; i < n; ++i) {
            double* alpha = a + i + i * lda;
            double* x_next = a + imin(i + 1, m - 1) + i * lda;
            dlarfg_kernel<<<1, kBlockThreads, 0, stream>>>(alpha, x_next, m - i, 1, b.tau + i,
                                                          b.state);
            if (i < n - 1) {
                const idx mrows = m - i, ncols = n - i - 1;
                double* c = a + i + (i + 1) * lda;
                lastv_kernel<<<grid_for(mrows), kGridThreads, 0, stream>>>(alpha, mrows, 1,
                                                                            b.tau + i, b.state);
                lastc_left_kernel<<<grid_for(ncols), kGridThreads, 0, stream>>>(
                    c, ncols, lda, b.tau + i, b.state);
                gemv_t_block_kernel<<<grid_for(blocks_max * ncols), kGridThreads, 0, stream>>>(
                    c, lda, alpha, b.tau + i, b.state, ncols, blocks_max, b.partial);
                gemv_t_finish_kernel<<<grid_for(ncols), kGridThreads, 0, stream>>>(
                    c, lda, alpha, b.tau + i, b.state, ncols, b.partial, b.work);
                ger_left_kernel<<<grid_for((mrows - 1) * ncols), kGridThreads, 0, stream>>>(
                    c, lda, alpha, b.tau + i, b.state, mrows - 1, ncols, b.work);
            }
        }
        copy_small_kernel<<<grid_for(n * n), kGridThreads, 0, stream>>>(a, lda, n, n, 1, w.b);
    } else if (p.path == kPathWide) {
        for (idx i = 0; i < m; ++i) {
            double* alpha = a + i + i * lda;
            double* x_next = a + i + imin(i + 1, n - 1) * lda;
            dlarfg_kernel<<<1, kBlockThreads, 0, stream>>>(alpha, x_next, n - i, lda, b.tau + i,
                                                          b.state);
            if (i < m - 1) {
                const idx mrows = m - i - 1, ncols = n - i;
                double* c = a + (i + 1) + i * lda;
                lastv_kernel<<<grid_for(ncols), kGridThreads, 0, stream>>>(alpha, ncols, lda,
                                                                            b.tau + i, b.state);
                lastc_right_kernel<<<grid_for(ncols), kGridThreads, 0, stream>>>(
                    c, mrows, lda, b.tau + i, b.state);
                gemv_n_groups_kernel<<<grid_for(mrows * ((ncols - 1) / 4)), kGridThreads, 0, stream>>>(
                    c, lda, alpha, lda, b.tau + i, b.state, mrows, (ncols - 1) / 4, b.partial);
                gemv_n_row_kernel<<<grid_for(mrows), kGridThreads, 0, stream>>>(
                    c, lda, alpha, lda, b.tau + i, b.state, b.work, b.partial, mrows);
                ger_right_kernel<<<grid_for(mrows * (ncols - 1)), kGridThreads, 0, stream>>>(
                    c, lda, alpha, lda, b.tau + i, b.state, mrows, ncols - 1, b.work);
            }
        }
        copy_small_kernel<<<grid_for(m * m), kGridThreads, 0, stream>>>(a, lda, m, m, 2, w.b);
        // DORGL2 with k = m.
        reset_kernel<<<1, 1, 0, stream>>>(b.state);
        for (idx i = m - 1; i >= 0; --i) {
            double* row = a + i + i * lda;
            if (i + 1 < n) {
                if (i + 1 < m) {
                    const idx mrows = m - i - 1, ncols = n - i;
                    double* c = a + (i + 1) + i * lda;
                    lastv_kernel<<<grid_for(ncols), kGridThreads, 0, stream>>>(row, ncols, lda,
                                                                                b.tau + i, b.state);
                    lastc_right_kernel<<<grid_for(ncols), kGridThreads, 0, stream>>>(
                        c, mrows, lda, b.tau + i, b.state);
                    gemv_n_groups_kernel<<<grid_for(mrows * ((ncols - 1) / 4)), kGridThreads, 0,
                                           stream>>>(c, lda, row, lda, b.tau + i, b.state, mrows,
                                                     (ncols - 1) / 4, b.partial);
                    gemv_n_row_kernel<<<grid_for(mrows), kGridThreads, 0, stream>>>(
                        c, lda, row, lda, b.tau + i, b.state, b.work, b.partial, mrows);
                    ger_right_kernel<<<grid_for(mrows * (ncols - 1)), kGridThreads, 0, stream>>>(
                        c, lda, row, lda, b.tau + i, b.state, mrows, ncols - 1, b.work);
                }
                dscal_neg_tau_kernel<<<grid_for(n - i - 1), kGridThreads, 0, stream>>>(
                    row + lda, n - i - 1, lda, b.tau + i);
            }
            orgl2_row_kernel<<<grid_for(i + 1), kGridThreads, 0, stream>>>(a, lda, i, b.tau + i,
                                                                            b.state);
        }
    } else {
        copy_small_kernel<<<grid_for(m * n), kGridThreads, 0, stream>>>(a, lda, m, n, 0, w.b);
    }
    bidiagonal_kernel<<<1, kBlockThreads, 0, stream>>>(p, b.small, b.state, b.singular, b.vt,
                                                       b.loading, b.sdev, full ? 1 : 0);
    if (p.path == kPathWide) {
        const idx count = (full ? m : 1) * n;
        wide_vt_kernel<<<grid_for(count), kGridThreads, 0, stream>>>(m, n, w.vt, a, b.loading,
                                                                     b.vt, full ? 1 : 0, b.state);
    }
    (void)k;
    return cudaGetLastError();
}

}  // namespace tnx_pt::slingshot_pc1
