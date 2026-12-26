// Multivariate histogram transfer entropy (mHTE) on CUDA. Included in gaussian_te_cuda.cu after
// gaussian_te_multivariate.cuh: the PCA (sampled rows, int8 digit products, eigensolver), the PC columns of the design
// (int8 digit products of the standardized values and the axes), the int8 digit products of the regression and the
// target moments are the kernels of the multivariate Gaussian TE (mGTE), with a constant column added to the design. The estimator is described in histogram_te_multivariate_common.h.
//
// Values and bits. The standardized series and the changes of the targets are the correctly rounded doubles of their
// exact values (histogram_te_canonical.h), so values that are equal in exact arithmetic are equal doubles and no
// quantile cut separates them. The PCA covariance of each block of sampled rows and the cross products of the
// regression are the exact sums of the products of 63-bit integers, rounded once. Every other float value comes from
// kernels with a fixed order of IEEE operations (the device code is compiled with --fmad=false and the host code with
// -ffp-contract=off; fma() where written): the eigensolver, the factorization of each target in one block (each element
// by the operations of the CPU path in their order). The summaries of each row are the doubles nearest to the exact sums
// over its conditioning row (histogram_te::exact_summaries), decided by a float filter with a rigorous error bound and
// else by the exact sums. The quantile cuts are exact order statistics (radix selection on the order keys), and
// the histogram counts are integers (atomic integer additions, exact in any order). So the scores depend on the shape
// and the arguments only: not on the GPU model, the number of multiprocessors, the plan, batch_cells or the free
// memory; and the CPU path (histogram_te_multivariate_cpu.cpp) computes the same bits.
//
// Types. The standardized series, the design and the regression products are float64, as in mGTE (the exact integer
// products round float64 values to 63 bits). The filter of the summaries is float64 (one chain of u for each pair and
// one of beta for each row); the exact sums are fixed-point limbs of 64 bits. The counts are int32 in shared memory (a
// few hundred rows of a block) and int64 in global memory (the rows of a call are not bounded by 2^32).
//
// Memory plan (in multivariate_histogram). The call keeps the normalized series of all cells on the device when they
// fit (else every pass uploads and normalizes its cells again), and sizes the cells of one launch, the columns of one
// selection of cuts, the targets of one block and the TFs of one tile of a block from what the call needs and the
// device memory available when it starts. Only a call whose smallest plan (one cell, one column, one target with one
// TF) does not fit raises a ValueError, before any work. A call whose memory other processes take while it runs starts
// again with a smaller plan (multivariate_histogram).

#include <ATen/Parallel.h>

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <cstring>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include "histogram_te_canonical.h"
#include "histogram_te_multivariate_zero.h"
#include "histogram_te_multivariate_pca_host.h"
#include "histogram_te_host_fpu.h"
#include "histogram_te_multivariate_common.h"

namespace hte = histogram_te;
namespace hcan = histogram_te::canonical;

constexpr int kHteTileSources = 32;    // most sources of a tile of the count kernel
constexpr int kHteRowGroups = 16;      // most groups of 8 rows of a tile (128 rows)
constexpr int kHteChunk = 16;          // design columns staged in shared memory at a time (the rows of a tile, two
                                       // coefficient tiles and the count table of 4 bins fit the 64 KB of a block of
                                       // compute capability 7.5)
constexpr int64_t kHteBlockRows = 512; // about the rows of one block of the count kernel (its counts are flushed once)
constexpr int kHteMomentParts = 64;    // parts of the rows of a launch for the exact target moments

// The shape of the tiles of the count kernel for `count` sources: the sources split evenly into ceil(count / 32) tiles
// of `sources` each, plus `extra` lanes (the shared chain T of the summaries), and the 256 threads of a block into
// `lanes` x `groups` (thread t: lane t % lanes, rows 8 (t / lanes) .. + 7 of a tile of 8 groups rows), so that no
// thread works for a padded source. block_rows: whole tiles of about kHteBlockRows rows.
struct HteTileShape {
    int tiles, sources, lanes, groups, rows;
    int64_t block_rows;
};
__host__ __device__ inline HteTileShape hte_tile_shape(int count, int extra) {
    HteTileShape shape;
    shape.tiles = (count + kHteTileSources - 1) / kHteTileSources;
    shape.sources = (count + shape.tiles - 1) / shape.tiles;
    shape.lanes = shape.sources + extra;
    shape.groups = 256 / shape.lanes < kHteRowGroups ? 256 / shape.lanes : kHteRowGroups;
    shape.rows = 8 * shape.groups;
    shape.block_rows = int64_t(shape.rows) * ((kHteBlockRows + shape.rows - 1) / shape.rows);
    return shape;
}


// The design columns: the TFs, the PCs (the kernels of mGTE) and the constant (last column).
// flag = 1 when a value is not zero
__global__ void hte_any_nonzero(const double* values, int64_t size, int* flag) {
    for (int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; id < size; id += int64_t(gridDim.x) * blockDim.x)
        if (values[id] != 0.0) {
            atomicOr(flag, 1);
            return;
        }
}

__global__ void hte_design_constant(double* design, int64_t rows, int q) {
    for (int64_t n = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; n < rows; n += int64_t(gridDim.x) * blockDim.x)
        design[n * q + q - 1] = 1.0;
}

// Values of sampled rows: out[w total + first + j] = series[(row_j + shift) stride + column_w] (less
// series[row_j stride + column_w] with `difference`), row_j = rows[j] - row_offset, column_w = columns[c0 + w] or
// c0 + w. Each sampled row of the series is one row of the output for every column.
__global__ void hte_gather(const double* series, int64_t row_offset, const int64_t* rows, int64_t count, int64_t first,
                           int64_t total, int stride, int c0, int width, const int* columns, int shift, bool difference,
                           double* out) {
    const int64_t size = count * width;
    for (int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; e < size; e += int64_t(gridDim.x) * blockDim.x) {
        const int64_t j = e / width;
        const int w = int(e % width);
        const int column = columns ? columns[c0 + w] : c0 + w;
        const int64_t row = rows[j] - row_offset;
        double value = series[(row + shift) * stride + column];
        if (difference) value -= series[row * stride + column];
        out[int64_t(w) * total + first + j] = value;
    }
}

// Rows of a launch (lagged rows first_row .. first_row + count of the call) of the summary sample: design rows
// copied to sample_design (the sampled lagged rows `rows`, relative to the launch: rows[j] - first_row).
__global__ void hte_gather_design(const double* design, const int64_t* rows, int64_t count, int64_t first_row,
                                  int64_t first, int q, double* sample_design) {
    const int64_t size = count * q;
    for (int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; e < size; e += int64_t(gridDim.x) * blockDim.x) {
        const int64_t j = e / q;
        const int c = int(e % q);
        sample_design[(first + j) * q + c] = design[(rows[j] - first_row) * q + c];
    }
}

// Cuts of each segment (m values at values + segment stride, segment = blockIdx.x): for each quantile level the
// order statistics lo and hi (hi = lo + 1 or the last), exact: lo by a radix selection on the order keys (8 passes of
// 8 bits; each pass counts the keys of the current prefix in shared integers), hi from the number of values at or
// below it and the smallest value above it; then the interpolation of NumPy. A segment whose flag (when given) is not
// kScored is left as is.
__global__ void hte_select_cuts(const double* values, int64_t stride, int64_t m, int nb, const unsigned char* flags,
                                int flag_stride, double* cuts) {
    __shared__ unsigned int histogram[256];
    __shared__ unsigned long long prefix_shared;
    __shared__ long long rank_shared;
    __shared__ unsigned long long at_or_below, smallest_above;
    const int64_t segment = blockIdx.x;
    if (flags && flags[segment / flag_stride] != hte::kScored) return;
    const double* x = values + segment * stride;
    for (int level = 1; level < nb; ++level) {
        int64_t lo, hi;
        double gamma;
        hte::quantile_position(m, level, nb, lo, hi, gamma);
        unsigned long long prefix = 0, mask = 0;
        long long rank = lo;
        for (int shift = 56; shift >= 0; shift -= 8) {
            for (int b = threadIdx.x; b < 256; b += blockDim.x) histogram[b] = 0;
            __syncthreads();
            for (int64_t e = threadIdx.x; e < m; e += blockDim.x) {
                const unsigned long long key = hte::order_key(x[e]);
                if ((key & mask) == prefix) atomicAdd(&histogram[(key >> shift) & 255], 1u);
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                long long below = 0;
                int b = 0;
                for (; b < 255; ++b) {
                    if (below + histogram[b] > rank) break;
                    below += histogram[b];
                }
                prefix_shared = prefix | (static_cast<unsigned long long>(b) << shift);
                rank_shared = rank - below;
            }
            __syncthreads();
            prefix = prefix_shared;
            rank = rank_shared;
            mask |= 255ull << shift;
        }
        if (threadIdx.x == 0) {
            at_or_below = 0;
            smallest_above = ~0ull;
        }
        __syncthreads();
        for (int64_t e = threadIdx.x; e < m; e += blockDim.x) {
            const unsigned long long key = hte::order_key(x[e]);
            if (key <= prefix) atomicAdd(&at_or_below, 1ull);
            else atomicMin(&smallest_above, key);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            const double a = hte::key_value(prefix);
            const double b = at_or_below > static_cast<unsigned long long>(hi) ? a : hte::key_value(smallest_above);
            cuts[segment * (nb - 1) + level - 1] = hte::quantile_value(a, b, gamma);
        }
        __syncthreads();
    }
}

constexpr int kSolveThreads = 256;
// the series of one block of the exact host path for each thread (multivariate_histogram_te_cuda, normalize)
constexpr int64_t kExactBlock = 4;
// The design factor of the call (one block of kSolveThreads threads): the operations of histogram_te::design_factor
// (the CPU path) with each element computed by the same IEEE operations in the same order. The threads share the
// elements of each step (the scaling of a column, then its update of the trailing lower triangle). The TF flags follow
// on one thread (hte_design_flags: histogram_te::design_flags with the exact relations that the host decided from the
// factor's drops; scratch of 3 q).
// histogram_te::design_factor on the threads of one block (skip: the column left out, -1 for none)
__device__ void hte_factor_block(const double* gram, int q, double scale, int skip, double* work, int* keep_c) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, warps = kSolveThreads / 32;
    double* lower = work;
    double* original = work + int64_t(q) * q;
    for (int a = warp; a < q; a += warps) {
        for (int b = lane; b <= a; b += 32) lower[int64_t(a) * q + b] = hte::design_element(gram, q, scale, skip, a, b);
        if (lane == 0) original[a] = hte::design_element(gram, q, scale, skip, a, a);
    }
    __syncthreads();
    __shared__ double pivot_shared;
    __shared__ int kept_shared;
    for (int j = 0; j < q; ++j) {
        if (tid == 0) {
            const double d = lower[int64_t(j) * q + j];
            const int kept = d > gaussian_te::kVarianceFloor * original[j] ? 1 : 0;
            keep_c[j] = kept;
            const double pivot = kept ? sqrt(d) : 0.0;
            lower[int64_t(j) * q + j] = pivot;
            pivot_shared = pivot;
            kept_shared = kept;
        }
        __syncthreads();
        const double pivot = pivot_shared;
        const int kept = kept_shared;
        for (int i = j + 1 + tid; i < q; i += kSolveThreads) {
            double& x = lower[int64_t(i) * q + j];
            x = kept ? x / pivot : 0.0;
        }
        __syncthreads();
        for (int i = j + 1 + warp; i < q; i += warps) {
            const double li = lower[int64_t(i) * q + j];
            for (int c = j + 1 + lane; c <= i; c += 32) lower[int64_t(i) * q + c] -= li * lower[int64_t(c) * q + j];
        }
        __syncthreads();
    }
}
__global__ void __launch_bounds__(kSolveThreads) hte_design_factor(const double* gram, int q, double scale,
                                                                   double* work, int* keep_c) {
    hte_factor_block(gram, q, scale, -1, work, keep_c);
}
__global__ void hte_design_flags(const double* gram, const double* work, const int* keep_c, int q, int k,
                                 double scale, unsigned char* tf_flags, double* scratch, const unsigned char* exact) {
    if (threadIdx.x == 0 && blockIdx.x == 0)
        hte::design_flags(gram, work, keep_c, q, k, scale, tf_flags, scratch, -1, exact);
}

// Targets g0 .. g0 + count - 1 from the design factor (one block for each target): for a target that is a TF
// (slot_of[b] >= 0), a factor of the design without its own column in own_factors + slot design_doubles(q): its own
// factor of the design without the column and its own flags when it needs one (own_of[b],
// histogram_te::own_factor_needed; x_all: 3 q and slot_flags: k for each slot), else the rank-one removal
// (histogram_te::own_column, the rows of each column on the threads); then histogram_te::target_solve and the flags on
// one thread.
__global__ void __launch_bounds__(kSolveThreads) hte_solve(
        const double* cross, const double* moments, const int* source_of_gene, int h0, int chunk, int k, int q,
        double scale, int g0, const double* design_work, const int* keep_c, const unsigned char* tf_flags,
        const int* slot_of, const int* own_of, const double* gram, double* own_factors, double* x_all,
        unsigned char* slot_flags, int* keep_t_all, double* work_all, int* keep_all, double* beta_all,
        unsigned char* flags_all) {
    const int p = q + 1;
    const int b = blockIdx.x, g = g0 + b;
    const int self = source_of_gene[g];
    const int slot = slot_of[b];
    const double* lower = design_work;
    const unsigned char* flags_source = tf_flags;
    int* keep_t = keep_t_all + int64_t(b) * q;
    for (int a = threadIdx.x; a < q; a += kSolveThreads) keep_t[a] = slot >= 0 && a == self ? 0 : keep_c[a];
    if (slot >= 0 && own_of[b]) {
        double* out = own_factors + int64_t(slot) * hte::design_doubles(q);
        __syncthreads();
        hte_factor_block(gram, q, scale, self, out, keep_t);
        __syncthreads();
        if (threadIdx.x == 0)
            hte::design_flags(gram, out, keep_t, q, k, scale, slot_flags + int64_t(slot) * k,
                              x_all + int64_t(slot) * 3 * q, self);
        flags_source = slot_flags + int64_t(slot) * k;
        lower = out;
    } else if (slot >= 0) {
        double* out = own_factors + int64_t(slot) * hte::design_doubles(q);
        double* x = x_all + int64_t(slot) * 3 * q;
        for (int64_t e = threadIdx.x; e < hte::design_doubles(q); e += kSolveThreads) out[e] = design_work[e];
        __syncthreads();
        for (int i = threadIdx.x; i < q; i += kSolveThreads) {
            x[i] = i > self ? design_work[int64_t(i) * q + self] : 0.0;
            out[int64_t(i) * q + self] = 0.0;
            out[int64_t(self) * q + i] = 0.0;
        }
        __syncthreads();
        __shared__ double rot[3];
        __shared__ int pivoted;
        for (int kk = self + 1; kk < q; ++kk) {
            if (threadIdx.x == 0) pivoted = hte::own_column_pivot(out, x, keep_c, q, kk, rot) ? 1 : 0;
            __syncthreads();
            if (pivoted)
                for (int i = kk + 1 + threadIdx.x; i < q; i += kSolveThreads) hte::own_column_row(out, x, q, kk, i, rot);
            __syncthreads();
        }
        lower = out;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        hte::target_solve(lower, keep_t, cross + int64_t(g - h0) * q, cross + (int64_t(chunk) + g - h0) * q,
                          moments + 3 * int64_t(g), q, scale, work_all + int64_t(b) * hte::target_doubles(q),
                          beta_all + int64_t(b) * p, keep_all + int64_t(b) * p);
        hte::target_flags(lower, keep_t, flags_source, self, k, q, moments + 3 * int64_t(g),
                          work_all + int64_t(b) * hte::target_doubles(q), keep_all + int64_t(b) * p,
                          flags_all + int64_t(b) * k);
    }
}

// The coefficients of the summaries of the sources [s0, s0 + count) of targets g0 .. (one block for each target, one
// thread for each source): a_i by histogram_te::target_column, then u and v by histogram_te::summary_column, held in
// columns i - s0 of u and v (p rows of `count` columns for each target); tile_flags[b count + i - s0] the flags of the
// tile (for the selection of the cuts).
__global__ void __launch_bounds__(kSolveThreads) hte_columns(
        const double* design_work, const int* slot_of, const double* own_factors, const double* work_all,
        const int* keep_all, const double* beta_all, const unsigned char* flags_all, int k, int q, int s0, int count,
        bool change, double* u_all, double* v_all, unsigned char* tile_flags) {
    const int p = q + 1;
    const int b = blockIdx.x;
    const double* work = work_all + int64_t(b) * hte::target_doubles(q);
    const int* keep = keep_all + int64_t(b) * p;
    const double* beta = beta_all + int64_t(b) * p;
    const unsigned char* flags = flags_all + int64_t(b) * k;
    double* u = u_all + int64_t(b) * p * count;
    double* v = v_all + int64_t(b) * p * count;
    for (int local = threadIdx.x; local < count; local += blockDim.x) {
        const int i = s0 + local;
        const bool scored = flags[i] == hte::kScored;
        tile_flags[int64_t(b) * count + local] = flags[i];
        if (scored)
            hte::target_column(slot_of[b] >= 0 ? own_factors + int64_t(slot_of[b]) * hte::design_doubles(q) : design_work,
                               keep, q, 1 + i,
                               work, u + local, count);
        hte::summary_column(u + local, count, v + local, count, beta, p, 1 + i, scored, change);
    }
}

// The supports of the xhat coefficients of the pairs of a tile (one thread for each pair; histogram_te::zero::
// ZeroTest::support_from): the kept columns above 2^-30 of the largest magnitude, count -1 when more than
// kMostSupport (or a pair that is not scored), their columns and values (kMostSupport for each pair).
__global__ void hte_supports(const double* u_all, const int* keep_all, const unsigned char* tile_flags, int q, int s0,
                             int count, int targets, int* support_count, int* support_cols, double* support_vals) {
    const int p = q + 1;
    const int64_t pairs = int64_t(targets) * count;
    for (int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; e < pairs; e += int64_t(gridDim.x) * blockDim.x) {
        const int b = int(e / count), l = int(e % count), at = 1 + s0 + l;
        const double* u = u_all + int64_t(b) * p * count + l;
        const int* keep = keep_all + int64_t(b) * p;
        if (tile_flags[e] != hte::kScored) {
            support_count[e] = -1;
            continue;
        }
        double top = 0.0;
        for (int c = 0; c < p; ++c)
            if (keep[c] && c != at) top = fmax(top, fabs(u[int64_t(c) * count]));
        int n = 0;
        if (top > 0.0 && isfinite(top)) {
            const double floor_value = ldexp(top, -30);
            for (int c = 0; c < p && n >= 0; ++c) {
                if (!keep[c] || c == at || !(fabs(u[int64_t(c) * count]) > floor_value)) continue;
                if (n == hte::zero::kMostSupport) {
                    n = -1;
                    break;
                }
                support_cols[e * hte::zero::kMostSupport + n] = c;
                support_vals[e * hte::zero::kMostSupport + n] = u[int64_t(c) * count];
                ++n;
            }
        }
        support_count[e] = n;
    }
}

// The decisions of the zero test applied to the coefficients of a tile (one block for each listed pair; ZeroTest::
// apply_decision): pair[r] (b count + l), exact[r] (bit 1: u exact, bit 2: v exact), the listed columns and values
// of u (offset_u[r] .. + count_u[r]) and of v (offset_v[r] .. + count_v[r]); a NaN value leaves the float
// coefficient; the masks of the exact zeros of a side that is not exact at mask_u[r], mask_v[r] (bytes, -1: none).
// A coefficient of v that no decision fixes stays NaN (not decided).
__global__ void hte_apply_decisions(const int64_t* pair, const unsigned char* exact, const int64_t* offset_u,
                                    const int* count_u, const int64_t* offset_v, const int* count_v,
                                    const int64_t* mask_u, const int64_t* mask_v, const int* cols, const double* vals,
                                    const uint8_t* masks, const int* keep_all, int q, int s0, int count,
                                    double* u_all, double* v_all) {
    const int p = q + 1;
    const int r = blockIdx.x;
    const int64_t e = pair[r];
    const int b = int(e / count), l = int(e % count), at = 1 + s0 + l;
    const int* keep = keep_all + int64_t(b) * p;
    for (int c = threadIdx.x; c < p; c += blockDim.x) {
        if (!keep[c] || c == at) continue;
        for (int side = 0; side < 2; ++side) {
            const int64_t begin = side == 0 ? offset_u[r] : offset_v[r];
            const int n = side == 0 ? count_u[r] : count_v[r];
            const int64_t mask = side == 0 ? mask_u[r] : mask_v[r];
            double& x = (side == 0 ? u_all : v_all)[int64_t(b) * p * count + int64_t(c) * count + l];
            int64_t found = -1;
            for (int j = 0; j < n && found < 0; ++j)
                if (cols[begin + j] == c) found = begin + j;
            if (found < 0) {
                if ((exact[r] & (side == 0 ? 1 : 2)) || (mask >= 0 && ((masks[mask + c / 8] >> (c % 8)) & 1u))) x = 0.0;
            } else if (!isnan(vals[found])) {
                x = vals[found];
            }
        }
    }
}

// The error bounds of the filter of the pairs of a tile (one thread for each pair; histogram_te::summary_bounds with
// the decided coefficients): eps_all[2 (b count + l) + 0, 1] (xhat, yhat); 0 for a pair that is not scored. A pair
// with a coefficient that is not finite becomes unidentifiable (histogram_te::coefficients_finite; nonfinite_source >=
// 0: tests, that source of every target as if it had one).
__global__ void hte_bounds(const double* u_all, const double* v_all, const double* beta_all, unsigned char* tile_flags,
                           int q, int k, int n_pc, int e_z, int e_pc, int s0, int count, int targets, bool change,
                           int nonfinite_source, double* eps_all) {
    const int p = q + 1;
    const int64_t pairs = int64_t(targets) * count;
    for (int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; e < pairs; e += int64_t(gridDim.x) * blockDim.x) {
        const int b = int(e / count), l = int(e % count);
        double* eps = eps_all + 2 * e;
        const int64_t base = int64_t(b) * p * count + l;
        if (tile_flags[e] == hte::kScored &&
            (s0 + l == nonfinite_source || !hte::coefficients_finite(u_all + base, count, beta_all + int64_t(b) * p, p)))
            tile_flags[e] = hte::kUnidentifiable;
        if (tile_flags[e] != hte::kScored) {
            eps[0] = eps[1] = 0.0;
            continue;
        }
        hte::summary_bounds(u_all + base, v_all + base, count, beta_all + int64_t(b) * p, p,
                            1 + s0 + l, k, n_pc, e_z, e_pc, change, eps);
    }
}

// The exact sums of the summaries on the device. The limbs in use of a sum span a few limbs for the rows of a design,
// so each thread holds them in a ring of kHteRing limbs on its stack (well within the default stack of a CUDA thread:
// the kernels need no larger stack, and so no local memory beyond what every context has). A sum that spans more
// limbs (terms far apart in magnitude) takes a pair of full accumulators from a pool in device memory: one pair for
// each warp the device holds, taken with a lock of its own, which the call plans and frees (hte_exact_pool_slots).
constexpr int kHteRing = 16;
struct HteExactPool {
    unsigned int* locks;
    hte::ExactAcc* sums;            // two for each slot (u, y)
    int slots;
};
inline int64_t hte_exact_pool_slots(int device) {
    int multiprocessors = 0, threads = 0;
    GTE_CUDA_CHECK(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device));
    GTE_CUDA_CHECK(cudaDeviceGetAttribute(&threads, cudaDevAttrMaxThreadsPerMultiProcessor, device));
    return std::max<int64_t>(1, int64_t(multiprocessors) * threads / 32);
}
inline size_t hte_exact_pool_bytes(int64_t slots) {
    return size_t(slots) * (2 * sizeof(hte::ExactAcc) + sizeof(unsigned int));
}

// The exact summaries of a row whose sums are wide for the ring, in a slot of the pool (the slot is free again after;
// a thread that finds every slot taken waits for one, which the other threads give back without waiting themselves).
__device__ __noinline__ void hte_exact_wide(double own, const double* design_row, const double* u, const double* v,
                                            int64_t stride, const double* beta, int p, int at, bool change, int need,
                                            double* xhat, double* yhat, HteExactPool pool) {
    int slot = int((uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) % uint64_t(pool.slots));
    while (atomicCAS(pool.locks + slot, 0u, 1u) != 0u) slot = slot + 1 == pool.slots ? 0 : slot + 1;
    __threadfence();
    hte::exact_summaries(own, design_row, u, v, stride, beta, p, at, change, need, pool.sums[2 * slot],
                         pool.sums[2 * slot + 1], *xhat, *yhat);
    __threadfence();
    atomicExch(pool.locks + slot, 0u);
}

// The exact summaries of one row and pair, out of line (the ring of its accumulators lives on the stack, apart from
// the registers of the count kernel).
__device__ __noinline__ void hte_exact_row(double own, const double* design_row, const double* u, const double* v,
                                           int64_t stride, const double* beta, int p, int at, bool change, int need,
                                           double* xhat, double* yhat, HteExactPool pool) {
    hte::ExactRing<kHteRing> u_sum, y_sum;
    if (!hte::exact_summaries(own, design_row, u, v, stride, beta, p, at, change, need, u_sum, y_sum, *xhat, *yhat))
        hte_exact_wide(own, design_row, u, v, stride, beta, p, at, change, need, xhat, yhat, pool);
}

// The exact summaries of the summary sample (one thread for each sampled row and pair of the tile): sample_values
// [(b count + l) 2 m + j] = yhat, [.. + m + j] = xhat (tests).
__global__ void hte_sample_exact(const double* now_sample, const double* summary_design, const double* u_all,
                                 const double* v_all, const double* beta_all,
                                 const unsigned char* tile_flags, int64_t m, int q, int s0, int count, int targets,
                                 bool change, double* sample_values, HteExactPool pool) {
    const int p = q + 1;
    const int64_t size = int64_t(targets) * count * m;
    for (int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; e < size; e += int64_t(gridDim.x) * blockDim.x) {
        const int64_t j = e % m, pair = e / m;
        const int b = int(pair / count), l = int(pair % count);
        if (tile_flags[pair] != hte::kScored) continue;
        const int64_t base = int64_t(b) * p * count + l;
        double xhat, yhat;
        hte_exact_row(now_sample[int64_t(b) * m + j], summary_design + j * q, u_all + base, v_all + base, count,
                      beta_all + int64_t(b) * p, p, 1 + s0 + l, change, 3, &xhat, &yhat, pool);
        sample_values[pair * 2 * m + j] = yhat;
        sample_values[pair * 2 * m + m + j] = xhat;
    }
}

// Rows of a pass: the value of target g at row n is at ((n / usable) steps + n % usable) stride + (g -
// first_column) column_stride from `now` (time t) and `future` (time t + tau); the design row at design + n q. The
// rows of a launch: the normalized series (stride genes, column_stride 1); the summary sample: one column of
// sampled current values for each target (steps = usable = stride = 1, column_stride the rows; no future values).
struct HteRows {
    const double* design;
    const double* now;
    const double* future;
    const double* change;      // the canonical change of the target (change form), else nullptr: F = future
    int64_t rows;
    int steps;
    int usable;
    int64_t stride;
    int64_t column_stride;
    int first_column;
    __device__ __forceinline__ int64_t at(int64_t n, int g) const {
        return ((n / usable) * steps + n % usable) * stride + int64_t(g - first_column) * column_stride;
    }
};

// The counts (kSample false) or the filter values of the summaries (kSample true: sample_values[(b count + l) 2 m +
// n] = yhat_f, [.. + m + n] = xhat_f) of the targets g0 + blockIdx.y and the sources of source tile blockIdx.z of a
// tile of `count` sources (s0 .. s0 + count - 1; hte_tile_shape with one extra lane), rows block_rows blockIdx.x ...
// The buffers of the tile hold `count` sources for each target: the coefficients a (p rows of count columns), the
// error bounds, the flags, the filter thresholds and the counts (local source l = i - s0). A tile of 8 groups rows:
// the design rows [y_g(t), C], the coefficients a and beta in shared memory kHteChunk columns at a time; each thread
// forms the chain A_f of 8 rows for its source, and the extra lane the chain T_f of the same rows with beta (one fused
// multiply-add for each column, in their order). The bins of yhat and xhat come from the filter values when the
// thresholds decide them (histogram_te::certain_key_bin), else from the exact sums (hte_exact_row): the bins of the
// exact values in every case. Then x_i, F, the bins (as order keys) and one integer count in the shared table of the
// source, flushed to the counts of the pair once for the block. Without summaries (kSummaries false) the state is
// (bin of y_g(t), bin of F, bin of x_i): the pairwise histogram TE.
// The cuts of a pair in a count pass. Without state (nullptr) the thresholds are those of the exact cuts. With state,
// a pair whose exact cut is not known yet (state 0) takes the thresholds of the interval of its cut that the filter
// values of the sample give (hte_cut_intervals): a row that they decide counts, a row that they do not marks the pair
// (needs) and waits; the pass after the exact cuts of the marked pairs (recount) counts exactly those rows, with the
// exact sums and the exact cuts. A pair whose exact cut is known (state 1) takes exact_thresholds and its exact cuts.
// When the summary sample holds every lagged row of the call in order, the first pass of a launch reads the filter
// values of its rows from the sample (sample_values, rows sample_offset .. of sample_rows: the same chains of the same
// design rows, so the same values) and forms no chains of its own; the recount forms them again.
struct HteCutState {
    const uint64_t* exact_thresholds;
    const unsigned char* state;
    unsigned char* needs;
    const unsigned char* recount;
    const double* sample_values;
    int64_t sample_offset;
    int64_t sample_rows;
    HteExactPool pool;              // the full accumulators of the wide sums
};

// Three blocks of the count passes with the exact sums on a multiprocessor of compute capability 8.0 and newer (1,536
// threads or more): at most 85 registers; the out-of-line exact sums (hte_exact_row) would otherwise raise them to 125
// registers on sm_120 and leave two blocks (5% slower in the 240 cases on an RTX PRO 6000). The instances without
// exact sums (the sample filter, conditioning="target") keep their own register counts (43 on sm_120: five blocks).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define HTE_COUNT_MIN_BLOCKS 3
#else
#define HTE_COUNT_MIN_BLOCKS 1
#endif
#define HTE_COUNT_PARAMETERS                                                                                         \
    HteRows R, int q, const double* coefficients, const double* beta_all, const uint64_t* thresholds,                  \
        const unsigned char* flags, const int* source_of_gene, const double* summary_cuts, const double* source_cuts,  \
        const double* future_cuts, const double* own_cuts, int g0, int s0, int count, int nb, bool change,             \
        bool exact_all, const double* summary_v, HteCutState C, unsigned long long* counts, double* sample_values
#define HTE_COUNT_ARGUMENTS                                                                                          \
    R, q, coefficients, beta_all, thresholds, flags, source_of_gene, summary_cuts, source_cuts, future_cuts, own_cuts, \
        g0, s0, count, nb, change, exact_all, summary_v, C, counts, sample_values
template <bool kSummaries, bool kSample, bool kReuse>
__device__ __forceinline__ void hte_count_body(HTE_COUNT_PARAMETERS) {
    extern __shared__ unsigned int table[];
    __shared__ double ds[8 * kHteRowGroups][kHteChunk + 1];
    __shared__ double us[kHteChunk][kHteTileSources + 2];
    __shared__ double ts[8 * kHteRowGroups];
    if (R.rows == 0) return;                                   // the empty launch before the plan
    const HteTileShape shape = hte_tile_shape(count, kSummaries ? 1 : 0);
    const int b = blockIdx.y, g = g0 + b;
    const int l0 = blockIdx.z * shape.sources;
    const int width = count - l0 < shape.sources ? count - l0 : shape.sources;    // the sources of this tile
    const int tx = threadIdx.x % shape.lanes, ty = threadIdx.x / shape.lanes;
    const bool working = ty < shape.groups;                                           // a thread of the tile
    const bool chain_lane = kSummaries && working && tx == width;                    // the lane of T_f
    const int l = l0 + tx, i = s0 + l, at = 1 + i;
    const int p = q + 1;
    const int states = kSummaries ? nb * nb * nb * nb : nb * nb * nb;
    const double* U = coefficients ? coefficients + int64_t(b) * p * count : nullptr;
    const double* V = summary_v ? summary_v + int64_t(b) * p * count : nullptr;
    const double* beta = beta_all ? beta_all + int64_t(b) * p : nullptr;
    const int64_t pair = int64_t(b) * count + l;
    const bool active = working && tx < width &&
                        (kSummaries ? flags[pair] == hte::kScored && (!C.recount || C.recount[pair])
                                    : source_of_gene[g] != i);
    // interval: the thresholds of the interval of the cut (deciding which rows wait); recount: the pass of those rows
    const bool recount = C.recount != nullptr;
    const bool interval = kSummaries && !kSample && active && !recount && C.state && !C.state[pair];
    constexpr bool reuse = kSummaries && !kSample && kReuse;   // the values of the sample (a kernel of its own)
    // a block without a pair of the pass (the rows of a recount wait for a few pairs only) has nothing to count
    if (!__syncthreads_or(active ? 1 : 0)) return;
    if (!kSample)
        for (int e = threadIdx.x; e < shape.sources * states; e += blockDim.x) table[e] = 0u;
    // the keys of the cuts of F and of the source, and the filter thresholds of the pair
    uint64_t future_keys[3], source_keys[3], high_y[3], low_y[3], high_x[3], low_x[3];
    double b_at = 0.0;
    if (active && !kSample) {
        for (int j = 0; j < nb - 1; ++j) {
            future_keys[j] = hte::sort_key(future_cuts[int64_t(g) * (nb - 1) + j]);
            source_keys[j] = hte::sort_key(source_cuts[int64_t(i) * (nb - 1) + j]);
        }
        if (kSummaries) {
            const uint64_t* th = (C.state && !interval && !recount ? C.exact_thresholds : thresholds) +
                                 pair * 4 * (nb - 1);
            for (int j = 0; j < nb - 1; ++j) {
                high_y[j] = th[j];
                low_y[j] = th[(nb - 1) + j];
                high_x[j] = th[2 * (nb - 1) + j];
                low_x[j] = th[3 * (nb - 1) + j];
            }
        }
    }
    const double* cut_y = kSummaries && active && !kSample ? summary_cuts + (int64_t(b) * count + l) * 2 * (nb - 1)
                                                           : nullptr;
    if (kSummaries && active) b_at = beta[at];
    __syncthreads();
    const int64_t n_begin = int64_t(blockIdx.x) * shape.block_rows;
    const int64_t n_end = n_begin + shape.block_rows < R.rows ? n_begin + shape.block_rows : R.rows;
    for (int64_t t0 = n_begin; t0 < n_end; t0 += shape.rows) {
        double acc[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        if constexpr (kSummaries && !reuse) {
            for (int c0 = 0; c0 < p; c0 += kHteChunk) {
                __syncthreads();
                for (int e = threadIdx.x; e < shape.rows * kHteChunk; e += blockDim.x) {
                    const int rr = e / kHteChunk, cc = e % kHteChunk;
                    const int64_t n = t0 + rr;
                    const int c = c0 + cc;
                    double v = 0.0;
                    if (n < n_end && c < p) v = c == 0 ? R.now[R.at(n, g)] : R.design[n * q + c - 1];
                    ds[rr][cc] = v;
                }
                for (int e = threadIdx.x; e < kHteChunk * (width + 1); e += blockDim.x) {
                    const int cc = e / (width + 1), s = e % (width + 1);
                    const int c = c0 + cc;
                    us[cc][s] = c >= p ? 0.0 : s < width ? U[int64_t(c) * count + l0 + s] : beta[c];
                }
                __syncthreads();
                if (active || chain_lane) {
                    const int columns = p - c0 < kHteChunk ? p - c0 : kHteChunk;
                    for (int cc = 0; cc < columns; ++cc) {
                        const double u = us[cc][tx];
#pragma unroll
                        for (int r = 0; r < 8; ++r) acc[r] = fma(ds[ty * 8 + r][cc], u, acc[r]);
                    }
                }
            }
            __syncthreads();
            if (chain_lane)
                for (int r = 0; r < 8; ++r) ts[ty * 8 + r] = acc[r];
            __syncthreads();
        }
        if (active) {
#pragma unroll 1
            for (int r = 0; r < 8; ++r) {
                const int64_t n = t0 + ty * 8 + r;
                if (n >= n_end) break;
                const int64_t at_row = R.at(n, g);
                const double now = R.now[at_row];
                if constexpr (kSummaries) {
                    const double x = R.design[n * q + i];
                    double xhat, yhat;
                    if constexpr (reuse) {
                        const double* values = C.sample_values + pair * 2 * C.sample_rows + C.sample_offset + n;
                        yhat = values[0];
                        xhat = values[C.sample_rows];
                    } else {
                        hte::approximate_summaries(acc[r], ts[ty * 8 + r], b_at, x, now, change, xhat, yhat);
                    }
                    if constexpr (kSample) {
                        double* out = sample_values + (int64_t(b) * count + l) * 2 * R.rows;
                        out[n] = yhat;
                        out[R.rows + n] = xhat;
                        continue;
                    } else {
                        int bin_y, bin_x;
                        const bool certain = !exact_all && fabs(yhat) < HUGE_VAL && fabs(xhat) < HUGE_VAL &&
                                             hte::certain_key_bin(hte::sort_key(yhat), high_y, low_y, nb, bin_y) &&
                                             hte::certain_key_bin(hte::sort_key(xhat), high_x, low_x, nb, bin_x);
                        if (recount && certain) continue;                  // counted by the pass before
                        if (interval && !certain) {                        // waits for the exact cut
                            C.needs[pair] = 1;
                            continue;
                        }
                        if (!certain) {
                            hte_exact_row(now, R.design + n * q, U + l, V + l, count, beta, p, at, change, 3,
                                          &xhat, &yhat, C.pool);
                            bin_y = hte::bin_of(yhat, cut_y, nb);
                            bin_x = hte::bin_of(xhat, cut_y + (nb - 1), nb);
                        }
                        const double F = R.change ? R.change[at_row] : R.future[at_row];
                        const int state = ((bin_y * nb + bin_x) * nb + hte::key_bin(hte::sort_key(F), future_keys, nb)) *
                                              nb + hte::key_bin(hte::sort_key(x), source_keys, nb);
                        atomicAdd(&table[tx * states + state], 1u);
                    }
                } else {
                    const double F = R.change ? R.change[at_row] : R.future[at_row];
                    const double x = R.design[n * q + i];
                    const int state = (hte::bin_of(now, own_cuts + int64_t(g) * (nb - 1), nb) * nb +
                                       hte::key_bin(hte::sort_key(F), future_keys, nb)) * nb +
                                      hte::key_bin(hte::sort_key(x), source_keys, nb);
                    atomicAdd(&table[tx * states + state], 1u);
                }
            }
        }
    }
    if constexpr (!kSample) {
        __syncthreads();
        for (int e = threadIdx.x; e < shape.sources * states; e += blockDim.x) {
            const int s = e / states;
            if (s < width && table[e])
                atomicAdd(&counts[(int64_t(b) * count + l0 + s) * states + e % states],
                          static_cast<unsigned long long>(table[e]));
        }
    }
}

// The count kernel (hte_count_body): without the exact sums (the sample filter, conditioning="target") with the
// registers the compiler chooses, and the count passes with the exact sums (hte_count_exact) within
// HTE_COUNT_MIN_BLOCKS blocks of a multiprocessor.
template <bool kSummaries, bool kSample, bool kReuse = false>
__global__ void __launch_bounds__(256) hte_count(HTE_COUNT_PARAMETERS) {
    hte_count_body<kSummaries, kSample, kReuse>(HTE_COUNT_ARGUMENTS);
}
template <bool kReuse>
__global__ void __launch_bounds__(256, HTE_COUNT_MIN_BLOCKS) hte_count_exact(HTE_COUNT_PARAMETERS) {
    hte_count_body<true, false, kReuse>(HTE_COUNT_ARGUMENTS);
}

// The key of the value of rank `rank` (0-based) among the m values x of a segment, by radix selection on the sort
// keys (8 passes of 8 bits; all threads of the block take part). histogram: 256 shared counters.
__device__ uint64_t hte_block_select(const double* x, int64_t m, int64_t rank, unsigned int* histogram,
                                     unsigned long long* prefix_shared, long long* rank_shared) {
    unsigned long long prefix = 0, mask = 0;
    long long remaining = rank;
    for (int shift = 56; shift >= 0; shift -= 8) {
        for (int v = threadIdx.x; v < 256; v += blockDim.x) histogram[v] = 0;
        __syncthreads();
        for (int64_t e = threadIdx.x; e < m; e += blockDim.x) {
            const unsigned long long key = hte::sort_key(x[e]);
            if ((key & mask) == prefix) atomicAdd(&histogram[(key >> shift) & 255], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            long long below = 0;
            int v = 0;
            for (; v < 255; ++v) {
                if (below + histogram[v] > remaining) break;
                below += histogram[v];
            }
            *prefix_shared = prefix | (static_cast<unsigned long long>(v) << shift);
            *rank_shared = remaining - below;
        }
        __syncthreads();
        prefix = *prefix_shared;
        remaining = *rank_shared;
        mask |= 255ull << shift;
        __syncthreads();
    }
    return prefix;
}

// The value of rank hi (> lo) among the m values x of a segment, from the key of the value of rank lo: that value
// again when more than hi values lie at or below it, else the smallest value above it (one pass; all threads of the
// block take part).
__device__ double hte_block_next(const double* x, int64_t m, uint64_t lo_key, int64_t hi,
                                 unsigned long long* at_or_below, unsigned long long* smallest_above) {
    if (threadIdx.x == 0) {
        *at_or_below = 0;
        *smallest_above = ~0ull;
    }
    __syncthreads();
    for (int64_t e = threadIdx.x; e < m; e += blockDim.x) {
        const unsigned long long key = hte::sort_key(x[e]);
        if (key <= lo_key) atomicAdd(at_or_below, 1ull);
        else atomicMin(smallest_above, key);
    }
    __syncthreads();
    const double value = *at_or_below > static_cast<unsigned long long>(hi) ? hte::key_value(lo_key)
                                                                          : hte::key_value(*smallest_above);
    __syncthreads();
    return value;
}

// The intervals of the cuts of the summaries from the filter values of the sample, and their filter thresholds, one
// block for each segment (pair, summary: yhat then xhat). The order statistics of the filter values lie within eps
// (and half an ulp) of those of the exact summaries, so the cut c = quantile_value(z_lo, z_hi, gamma) of the exact
// values lies within delta of the same interpolation of the filter values (delta: eps and the roundings of both
// interpolations); thresholds: filter_thresholds of the upper end for high, of the lower end for low (the layout of
// hte_summary_cuts). A row decided by them lies on the side of the exact cut that they say.
__global__ void __launch_bounds__(256) hte_cut_intervals(const double* values, int64_t m, int nb,
                                                         const unsigned char* flags, const double* eps_all,
                                                         uint64_t* thresholds) {
    __shared__ unsigned int histogram[256];
    __shared__ unsigned long long prefix_shared;
    __shared__ long long rank_shared;
    __shared__ unsigned long long at_or_below, smallest_above;
    if (m == 0) return;
    const int64_t segment = blockIdx.x, pair = segment / 2;
    const int which = int(segment % 2);
    if (flags[pair] != hte::kScored) return;
    const double* x = values + segment * m;
    const double eps = eps_all[2 * pair + (which == 0 ? 1 : 0)];
    for (int level = 1; level < nb; ++level) {
        int64_t lo, hi;
        double gamma;
        hte::quantile_position(m, level, nb, lo, hi, gamma);
        const uint64_t lo_key = hte_block_select(x, m, lo, histogram, &prefix_shared, &rank_shared);
        const double v_lo = hte::key_value(lo_key);
        const double v_hi = hi == lo ? v_lo : hte_block_next(x, m, lo_key, hi, &at_or_below, &smallest_above);
        if (threadIdx.x == 0) {
            uint64_t* th = thresholds + pair * 4 * (nb - 1) + which * 2 * (nb - 1);
            const double c = hte::quantile_value(v_lo, v_hi, gamma);
            const double delta = eps * (1.0 + 0x1p-40) + 0x1p-48 * (fabs(v_lo) + fabs(v_hi) + 2.0 * eps) + 0x1p-1060;
            if (!(delta < HUGE_VAL) || !(fabs(c) < HUGE_VAL)) {
                th[level - 1] = ~0ull;                      // nothing is decided: every row waits for the exact cut
                th[(nb - 1) + level - 1] = 0ull;
            } else {
                uint64_t unused;
                hte::filter_thresholds(nextafter(c + delta, HUGE_VAL), eps, th[level - 1], unused);
                hte::filter_thresholds(nextafter(c - delta, -HUGE_VAL), eps, unused, th[(nb - 1) + level - 1]);
            }
        }
        __syncthreads();
    }
}

// The cuts of the summaries of the sample and their filter thresholds, one block for each segment (pair, summary:
// yhat then xhat): for each quantile level the exact order statistics lo and hi of the exact summaries, then the
// interpolation of NumPy. The filter values (in values) give the order statistics within the bound eps; the rows whose
// filter values lie in the window of histogram_te::order_window take their exact sums (at most kHteCandidates; more
// take the exact sums of every row of the segment into values and select among them), the others are exactly below or
// above. thresholds: per pair, high and low of the yhat cuts, then of the xhat cuts (histogram_te::filter_thresholds).
constexpr int kHteCandidates = 1024;
__global__ void __launch_bounds__(256) hte_summary_cuts(
        double* values, int64_t m, int nb, const unsigned char* flags, const double* eps_all, const double* now_sample,
        const double* summary_design, const double* u_all, const double* beta_all, int q, int s0, int count,
        bool change, const double* v_all, const unsigned char* only, double* cuts, uint64_t* thresholds,
        HteExactPool pool) {
    __shared__ unsigned int histogram[256];
    __shared__ unsigned long long prefix_shared;
    __shared__ long long rank_shared;
    __shared__ int candidates, below_count;
    __shared__ int candidate_row[kHteCandidates];
    __shared__ double candidate_value[kHteCandidates];
    __shared__ double order_value[2];
    __shared__ unsigned long long at_or_below, smallest_above;
    if (m == 0) return;                                        // the empty launch before the plan
    const int64_t segment = blockIdx.x, pair = segment / 2;
    const int which = int(segment % 2);                        // 0: yhat, 1: xhat
    if (flags[pair] != hte::kScored || (only && !only[pair])) return;
    const int p = q + 1;
    const int b = int(pair / count), l = int(pair % count);
    double* x = values + segment * m;
    const double eps = eps_all[2 * pair + (which == 0 ? 1 : 0)];
    const double* u = u_all + int64_t(b) * p * count + l;
    const double* beta = beta_all + int64_t(b) * p;
    const int at = 1 + s0 + l;
    const double* v = v_all + int64_t(b) * p * count + l;
    bool exact_values = false;                                 // values holds the exact summaries of every row
    for (int level = 1; level < nb; ++level) {
        int64_t lo, hi;
        double gamma;
        hte::quantile_position(m, level, nb, lo, hi, gamma);
        const uint64_t lo_key = hte_block_select(x, m, lo, histogram, &prefix_shared, &rank_shared);
        const double v_lo = hte::key_value(lo_key);
        const double v_hi = hi == lo ? v_lo : hte_block_next(x, m, lo_key, hi, &at_or_below, &smallest_above);
        double value_lo = v_lo, value_hi = v_hi;
        if (!exact_values) {
            double below, above;
            hte::order_window(v_lo, v_hi, eps, below, above);
            if (threadIdx.x == 0) {
                candidates = 0;
                below_count = 0;
            }
            __syncthreads();
            for (int64_t e = threadIdx.x; e < m; e += blockDim.x) {
                const double v = x[e];
                if (v < below) {
                    atomicAdd(&below_count, 1);
                } else if (!(v > above)) {
                    const int slot = atomicAdd(&candidates, 1);
                    if (slot < kHteCandidates) candidate_row[slot] = int(e);
                }
            }
            __syncthreads();
            const int n_candidates = candidates;
            if (n_candidates <= kHteCandidates) {
                for (int c = threadIdx.x; c < n_candidates; c += blockDim.x) {
                    const int64_t j = candidate_row[c];
                    double xhat, yhat;
                    hte_exact_row(now_sample[int64_t(b) * m + j], summary_design + j * q, u, v, count, beta, p, at,
                                  change, which == 0 ? 2 : 1, &xhat, &yhat, pool);
                    candidate_value[c] = which == 0 ? yhat : xhat;
                }
                __syncthreads();
                // the exact statistics of rank lo - below and hi - below among the candidates
                const int64_t want_lo = lo - below_count, want_hi = hi - below_count;
                for (int c = threadIdx.x; c < n_candidates; c += blockDim.x) {
                    const uint64_t key = hte::sort_key(candidate_value[c]);
                    int64_t less = 0, equal = 0;
                    for (int o = 0; o < n_candidates; ++o) {
                        const uint64_t other = hte::sort_key(candidate_value[o]);
                        less += other < key ? 1 : 0;
                        equal += other == key ? 1 : 0;
                    }
                    if (want_lo >= less && want_lo < less + equal) order_value[0] = candidate_value[c];
                    if (want_hi >= less && want_hi < less + equal) order_value[1] = candidate_value[c];
                }
                __syncthreads();
                value_lo = order_value[0];
                value_hi = order_value[1];
                __syncthreads();
            } else {
                // too many rows near the statistics: the exact summaries of every row, then the selection on them
                for (int64_t j = threadIdx.x; j < m; j += blockDim.x) {
                    double xhat, yhat;
                    hte_exact_row(now_sample[int64_t(b) * m + j], summary_design + j * q, u, v, count, beta, p, at,
                                  change, which == 0 ? 2 : 1, &xhat, &yhat, pool);
                    x[j] = which == 0 ? yhat : xhat;
                }
                __syncthreads();
                exact_values = true;
            }
        }
        if (exact_values) {
            const uint64_t key = hte_block_select(x, m, lo, histogram, &prefix_shared, &rank_shared);
            value_lo = hte::key_value(key);
            value_hi = hi == lo ? value_lo : hte_block_next(x, m, key, hi, &at_or_below, &smallest_above);
        }
        if (threadIdx.x == 0) {
            const double cut = hte::quantile_value(value_lo, value_hi, gamma);
            cuts[pair * 2 * (nb - 1) + which * (nb - 1) + level - 1] = cut;
            uint64_t* th = thresholds + pair * 4 * (nb - 1) + which * 2 * (nb - 1);
            hte::filter_thresholds(cut, eps, th[level - 1], th[(nb - 1) + level - 1]);
        }
        __syncthreads();
    }
}

// The scores of targets g0 .. g0 + targets - 1 and the sources s0 .. s0 + count - 1 of a tile (one thread for each
// pair) from their counts (flags and counts of the tile: `count` sources for each target).
template <typename T>
__global__ void hte_finish(const unsigned long long* counts, const unsigned char* flags, const int* source_of_gene,
                           int width, int g0, int targets, int s0, int count, int n_conditions, int nb, T* te) {
    const int states = n_conditions * nb * nb;
    for (int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; e < int64_t(targets) * count;
         e += int64_t(gridDim.x) * blockDim.x) {
        const int b = int(e / count), i = s0 + int(e % count);
        const bool scored = flags ? flags[e] == hte::kScored : source_of_gene[g0 + b] != i;
        const double value = scored ? hte::conditional_information(counts + e * states, n_conditions, nb) : 0.0;
        te[int64_t(i) * width + g0 + b] = T(value);
    }
}

// ---------------------------------------------------------------- canonical standardization of the series
// The series of the counts of one cell and gene (stride genes); a negative or nonfinite count is read as 0 and flagged.
// Integer counts are keyed by their value (below 2^53, else by the key of their double) and take their fixed-point
// log1p from the table below kTableSize - 1, without floating-point work.
template <typename T>
struct HteCountSeries {
    const T* src;
    int64_t stride;
    const hcan::Fix* table;
    int* invalid;
    __device__ double value(int t) const {
        double v = double(src[int64_t(t) * stride]);
        if (!isfinite(v) || v < 0.0) {
            atomicOr(invalid, 1);
            v = 0.0;
        }
        return v;
    }
    __device__ int64_t key(int t) const {
        if constexpr (std::is_integral<T>::value) {
            const T v = src[int64_t(t) * stride];
            if constexpr (std::is_signed<T>::value) {
                if (v < 0) {
                    atomicOr(invalid, 1);
                    return 0;
                }
            }
            const uint64_t u = uint64_t(v);
            return u < (1ull << 53) ? int64_t(u) : hcan::double_key(double(u));
        } else {
            return hcan::double_key(value(t));
        }
    }
    __device__ hcan::Fix fixed_log(int t) const {
        int k = 0;
        if constexpr (std::is_integral<T>::value) {
            const int64_t c = key(t);
            if (c < hcan::kTableSize - 1) return table[c];
            return hcan::fixed_of(hcan::log1p_dd(value(t), k));
        } else {
            const double x = value(t);
            const int c = hcan::small_integer(x);
            if (c >= 0) return table[c];
            return hcan::fixed_of(hcan::log1p_dd(x, k));
        }
    }
};
// the accumulated counts of a source (stride k) with their precomputed fixed-point log1p values (the limbs as the bits
// of doubles: the high limbs in the z buffer, read before each z is written)
struct HteValueSeries {
    const double* src;
    const double* high;
    const double* low;
    int64_t stride;
    __device__ double value(int t) const { return src[int64_t(t) * stride]; }
    __device__ int64_t key(int t) const { return hcan::double_key(value(t)); }
    __device__ hcan::Fix fixed_log(int t) const {
        return {hcan::double_bits(low[int64_t(t) * stride]), hcan::double_bits(high[int64_t(t) * stride])};
    }
};

// z (and with change the change F at times f0 .. f1 - 1) of the counts of every gene of `cells` cells: one thread for
// each series; a series with an undecided value is flagged (undecided[cell genes + gene]) for the exact host values.
template <typename T>
__global__ void hte_standardize_counts(const T* counts, int cells, int steps, int genes, const hcan::Fix* table,
                                       const int* spf, int tau, int f0, int f1, double* z, double* change, int* invalid,
                                       unsigned char* undecided, int* undecided_count) {
    const int64_t size = int64_t(cells) * genes;
    for (int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; id < size; id += int64_t(gridDim.x) * blockDim.x) {
        const int64_t cell = id / genes;
        const int g = int(id % genes);
        const HteCountSeries<T> series{counts + cell * steps * genes + g, genes, table, invalid};
        double* zc = z + cell * steps * genes + g;
        double* fc = change ? change + cell * steps * genes + g : nullptr;
        const bool decided = hcan::standardize(series, steps, spf, zc, genes, fc, genes, tau, f0, f1);
        undecided[id] = decided ? 0 : 1;
        if (!decided) atomicAdd(undecided_count, 1);
    }
}

// The exponentially accumulated counts of the sources (activity = decay activity + count, in time order).
template <typename T>
__global__ void hte_activity(const T* counts, int cells, int steps, int genes, int k, const int* sources, double decay,
                             double* out, int* invalid) {
    const int64_t size = int64_t(cells) * k;
    for (int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; id < size; id += int64_t(gridDim.x) * blockDim.x) {
        const int64_t cell = id / k;
        const int i = int(id % k);
        const T* src = counts + cell * steps * genes + sources[i];
        double activity = 0.0;
        for (int t = 0; t < steps; ++t) {
            double value = double(src[int64_t(t) * genes]);
            if (!isfinite(value) || value < 0.0) {
                atomicOr(invalid, 1);
                value = 0.0;
            }
            activity = decay * activity + value;
            if (!isfinite(activity)) {
                atomicOr(invalid, 2);
                activity = 0.0;
            }
            out[(cell * steps + t) * k + i] = activity;
        }
    }
}

// the fixed-point log1p of every accumulated count (one thread for each value): the limbs as the bits of doubles
__global__ void hte_value_logs(const double* values, int64_t size, const hcan::Fix* table, double* high, double* low) {
    for (int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; id < size; id += int64_t(gridDim.x) * blockDim.x) {
        const double x = values[id];
        const int c = hcan::small_integer(x);
        hcan::Fix f;
        if (c >= 0) {
            f = table[c];
        } else {
            int k = 0;
            f = hcan::fixed_of(hcan::log1p_dd(x, k));
        }
        high[id] = hcan::bits_double(f.hi);
        low[id] = hcan::bits_double(f.lo);
    }
}

// z of the accumulated counts of the sources (values: cells x steps x k) from their fixed-point log1p values
// (hte_value_logs; the high limbs are in z)
__global__ void hte_standardize_values(const double* values, const double* low, int cells, int steps, int k,
                                       const int* spf, double* z, unsigned char* undecided, int* undecided_count) {
    const int64_t size = int64_t(cells) * k;
    for (int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; id < size; id += int64_t(gridDim.x) * blockDim.x) {
        const int64_t cell = id / k;
        const int i = int(id % k);
        const int64_t at = cell * steps * k + i;
        const HteValueSeries series{values + at, z + at, low + at, k};
        const bool decided = hcan::standardize(series, steps, spf, z + at, k, nullptr, 0, 0, 0, 0);
        undecided[id] = decided ? 0 : 1;
        if (!decided) atomicAdd(undecided_count, 1);
    }
}

// ---------------------------------------------------------------- exact products rounded once
// products (column j, design column i at j q + i) = the exact sum over the rows of the products of the 63-bit integers
// of the two columns (sum over the orders d of the exact order sums times 2^(7 (16 - d))), times 2^(e_i + e_j - 126),
// rounded once.
// exact[j q + i] holds the exact sum itself (the zero test of the coefficients).
__global__ void hte_products_exact(const long long* orders, const int* exponents, double* products, int q,
                                   int c_first, int width, hte::Wide* exact) {
    const int64_t size = int64_t(q) * width;
    for (int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; id < size; id += int64_t(gridDim.x) * blockDim.x) {
        const int i = int(id % q), j = int(id / q);
        hte::Wide x;
        for (int d = 0; d < kMultivariateOrders; ++d)
            hte::wide_add_shifted(x, orders[int64_t(d) * size + id], 7 * (kMultivariateOrders - 1 - d));
        products[int64_t(c_first + j) * q + i] = hte::wide_to_double(x, exponents[i] + exponents[c_first + j] - 126);
        exact[id] = x;
    }
}

// x += a b (the signed 128-bit product, exact)
__device__ __forceinline__ void hte_wide_add_product(hte::Wide& x, long long a, long long b) {
    const unsigned long long low = static_cast<unsigned long long>(a) * static_cast<unsigned long long>(b);
    const long long high = __mul64hi(a, b);
    const unsigned long long part[3] = {low, static_cast<unsigned long long>(high), high < 0 ? ~0ull : 0ull};
    unsigned long long carry = 0;
    for (int i = 0; i < 3; ++i) {
        const unsigned long long sum = x.w[i] + part[i];
        const unsigned long long c1 = sum < x.w[i] ? 1ull : 0ull;
        const unsigned long long total = sum + carry;
        const unsigned long long c2 = total < sum ? 1ull : 0ull;
        x.w[i] = total;
        carry = c1 | c2;
    }
}
__device__ __forceinline__ void hte_wide_add(hte::Wide& x, const hte::Wide& y) {
    unsigned long long carry = 0;
    for (int i = 0; i < 3; ++i) {
        const unsigned long long sum = x.w[i] + y.w[i];
        const unsigned long long c1 = sum < x.w[i] ? 1ull : 0ull;
        const unsigned long long total = sum + carry;
        const unsigned long long c2 = total < sum ? 1ull : 0ull;
        x.w[i] = total;
        carry = c1 | c2;
    }
}

// The exact target moments of the rows of a launch (the zero test): for each gene the sums of the products of the
// 63-bit integers (exponent e) of the current values with themselves and with the future values, over part y of
// part_rows rows: parts[(y genes + g) 2 + 0 / 1].
__global__ void hte_moments_exact(const double* normalized, int64_t rows, int genes, int steps, int usable, int burn,
                                  int tau, int e, int64_t part_rows, hte::Wide* parts) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= genes) return;
    const int64_t r0 = int64_t(blockIdx.y) * part_rows, r1 = r0 + part_rows < rows ? r0 + part_rows : rows;
    hte::Wide xx, xy;
    for (int64_t n = r0; n < r1; ++n) {
        const int64_t cell = n / usable;
        const int64_t at = (cell * steps + burn + (n - cell * usable)) * genes + g;
        const long long x = llrint(ldexp(normalized[at], 63 - e));
        const long long y = llrint(ldexp(normalized[at + int64_t(tau) * genes], 63 - e));
        hte_wide_add_product(xx, x, x);
        hte_wide_add_product(xy, x, y);
    }
    parts[(int64_t(blockIdx.y) * genes + g) * 2] = xx;
    parts[(int64_t(blockIdx.y) * genes + g) * 2 + 1] = xy;
}
// totals[e] += the parts of entry e (exact: any order)
__global__ void hte_add_wides(const hte::Wide* parts, int parts_count, int64_t size, hte::Wide* totals) {
    for (int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; id < size; id += int64_t(gridDim.x) * blockDim.x)
        for (int part = 0; part < parts_count; ++part) hte_wide_add(totals[id], parts[int64_t(part) * size + id]);
}

// Digits of the columns [c_first, c_first + width) of the rows [first, first + count) of a launch (the integers of
// multivariate_int8_digits): plane u of width_pad rows of rows_pad digits (digit u of column c_first + j at row r: plane
// u, row j, entry r; zero beyond the segment and the columns). Column j of [design (q), current values of the targets
// [h0, h0 + chunk), their future values]. Tiles of 32 rows x 32 columns, read along the columns and written along the
// rows.
__global__ void hte_int8_digits(const double* design, const double* normalized, const int* exponents, int8_t* out,
                                int64_t first, int64_t count, int c_first, int width, int width_pad, int64_t rows_pad,
                                int q, int h0, int chunk, int genes, int steps, int usable, int burn, int tau) {
    __shared__ int8_t tile[kMultivariateSlices][32][33];
    const int j0 = blockIdx.x * 32;
    const int64_t k0 = int64_t(blockIdx.y) * 32;
    for (int rr = threadIdx.y; rr < 32; rr += blockDim.y) {
        const int j = j0 + threadIdx.x;
        const int64_t r = k0 + rr;
        long long m = 0;
        if (j < width && r < count) {
            const int column = c_first + j;
            const int64_t n = first + r;
            double x;
            if (column < q) {
                x = design[n * q + column];
            } else {
                const int64_t cell = n / usable;
                const int t = int(n - cell * usable);
                x = column < q + chunk ? normalized[(cell * steps + burn + t) * genes + h0 + (column - q)]
                                       : normalized[(cell * steps + burn + tau + t) * genes + h0 + (column - q - chunk)];
            }
            m = llrint(ldexp(x, 7 * kMultivariateSlices - exponents[column]));      // to nearest, |m| < 2^63
        }
        const unsigned long long a = m < 0 ? 0ull - static_cast<unsigned long long>(m)
                                           : static_cast<unsigned long long>(m);
#pragma unroll
        for (int u = 0; u < kMultivariateSlices; ++u) {
            const int digit = int((a >> (7 * (kMultivariateSlices - 1 - u))) & 127ull);
            tile[u][threadIdx.x][rr] = static_cast<int8_t>(m < 0 ? -digit : digit);
        }
    }
    __syncthreads();
    for (int jj = threadIdx.y; jj < 32; jj += blockDim.y) {
        const int j = j0 + jj;
        const int64_t r = k0 + threadIdx.x;
        if (j >= width_pad || r >= rows_pad) continue;
#pragma unroll
        for (int u = 0; u < kMultivariateSlices; ++u)
            out[(int64_t(u) * width_pad + j) * rows_pad + r] = j < width ? tile[u][jj][threadIdx.x] : int8_t(0);
    }
}

// orders (order d of block column j and design column i at (d width + j) q + i) += the int32 sums of the GEMM of a
// segment and a tile of design columns [i0, i0 + cols): c column-major with S cols_pad rows (digit s of design column
// i0 + i at row s cols_pad + i) and S width_pad columns (digit u of block column j at column u width_pad + j). Each
// thread adds the pairs of one order (exact integer sums: the order of the additions changes no value).
__global__ void hte_int8_accumulate(const int32_t* c, long long* orders, int q, int i0, int cols, int cols_pad,
                                    int width, int width_pad) {
    const int64_t rows_c = int64_t(kMultivariateSlices) * cols_pad;
    const int64_t size = int64_t(kMultivariateOrders) * cols * width;
    for (int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; id < size; id += int64_t(gridDim.x) * blockDim.x) {
        const int i = int(id % cols);
        const int64_t rest = id / cols;
        const int j = int(rest % width);
        const int d = int(rest / width);
        long long sum = 0;
        for (int u = d >= kMultivariateSlices ? d - kMultivariateSlices + 1 : 0; u <= d && u < kMultivariateSlices; ++u)
            sum += c[(int64_t(u) * width_pad + j) * rows_c + int64_t(d - u) * cols_pad + i];
        orders[(int64_t(d) * width + j) * q + i0 + i] += sum;
    }
}

// covariance (a, b) += the exact sum over the rows of one PCA block of the products of the 63-bit integers of the two
// genes, times 2^(2 e - 126), rounded once (the int32 digit sums of the GEMM of a tile of genes b, as
// multivariate_int8_cov_add reads them).
__global__ void hte_covariance_exact(const int32_t* c, int genes, int64_t genes_pad, int b0, int width, int width_pad,
                                     int e, double* covariance) {
    const int64_t rows_c = int64_t(kMultivariateSlices) * genes_pad;
    const int64_t plane = rows_c * width_pad;
    const int64_t size = int64_t(genes) * width;
    for (int64_t id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; id < size; id += int64_t(gridDim.x) * blockDim.x) {
        const int a = int(id % genes), column = int(id / genes);
        hte::Wide x;
        for (int d = 0; d < kMultivariateOrders; ++d) {
            long long order = 0;
            for (int u = d >= kMultivariateSlices ? d - kMultivariateSlices + 1 : 0; u <= d && u < kMultivariateSlices;
                 ++u)
                order += c[u * plane + int64_t(column) * rows_c + int64_t(d - u) * genes_pad + a];
            hte::wide_add_shifted(x, order, 7 * (kMultivariateOrders - 1 - d));
        }
        covariance[int64_t(b0 + column) * genes + a] += hte::wide_to_double(x, 2 * e - 126);
    }
}

// The kernels of the call, loaded before the free memory is read (multivariate_load of mGTE: with lazy loading the
// module of a kernel takes device memory at its first launch); the largest stack of each thread among them.
size_t hte_load_kernels() {
    size_t stack = 0;
    stack = std::max(stack, multivariate_load(multivariate_pca_gather));
    stack = std::max(stack, multivariate_load(multivariate_pca_center));
    stack = std::max(stack, multivariate_load(multivariate_pca_offset));
    stack = std::max(stack, multivariate_load(multivariate_int8_block_digits));
    stack = std::max(stack, multivariate_load(hte_covariance_exact));
    stack = std::max(stack, multivariate_load(hte_moments_exact));
    stack = std::max(stack, multivariate_load(hte_add_wides));
    stack = std::max(stack, multivariate_load(multivariate_sum_blocks));
    stack = std::max(stack, multivariate_load(multivariate_add_ring));
    stack = std::max(stack, multivariate_load(eigen_reflect));
    stack = std::max(stack, multivariate_load(eigen_symv));
    stack = std::max(stack, multivariate_load(eigen_wvector));
    stack = std::max(stack, multivariate_load(eigen_update));
    stack = std::max(stack, multivariate_load(eigen_tridiagonalize));
    stack = std::max(stack, multivariate_load(eigen_largest));
    stack = std::max(stack, multivariate_load(eigen_scale_matrix));
    stack = std::max(stack, multivariate_load(eigen_unscale_values));
    stack = std::max(stack, multivariate_load(eigen_bounds));
    stack = std::max(stack, multivariate_load(eigen_values));
    stack = std::max(stack, multivariate_load(eigen_vectors));
    stack = std::max(stack, multivariate_load(eigen_back));
    stack = std::max(stack, multivariate_load(multivariate_design_sources));
    stack = std::max(stack, multivariate_load(multivariate_axis_digits));
    stack = std::max(stack, multivariate_load(multivariate_int8_design_pcs));
    stack = std::max(stack, multivariate_load(hte_products_exact));
    stack = std::max(stack, multivariate_load(hte_int8_digits));
    stack = std::max(stack, multivariate_load(hte_int8_accumulate));
    stack = std::max(stack, multivariate_load(hte_value_logs));
    stack = std::max(stack, multivariate_load(hte_standardize_values));
    stack = std::max(stack, multivariate_load(multivariate_moments<double>));
    stack = std::max(stack, multivariate_load(multivariate_add_chunks));
    stack = std::max(stack, multivariate_load(hte_design_constant));
    stack = std::max(stack, multivariate_load(hte_any_nonzero));
    stack = std::max(stack, multivariate_load(hte_gather));
    stack = std::max(stack, multivariate_load(hte_gather_design));
    stack = std::max(stack, multivariate_load(hte_select_cuts));
    stack = std::max(stack, multivariate_load(hte_solve));
    stack = std::max(stack, multivariate_load(hte_design_factor));
    stack = std::max(stack, multivariate_load(hte_design_flags));
    stack = std::max(stack, multivariate_load(hte_supports));
    stack = std::max(stack, multivariate_load(hte_apply_decisions));
    stack = std::max(stack, multivariate_load(hte_columns));
    stack = std::max(stack, multivariate_load(hte_bounds));
    stack = std::max(stack, multivariate_load(hte_sample_exact));
    stack = std::max(stack, multivariate_load(hte_summary_cuts));
    stack = std::max(stack, multivariate_load(hte_cut_intervals));
    stack = std::max(stack, multivariate_load(hte_count<true, true>));
    stack = std::max(stack, multivariate_load(hte_count_exact<false>));
    stack = std::max(stack, multivariate_load(hte_count_exact<true>));
    stack = std::max(stack, multivariate_load(hte_count<false, false>));
    stack = std::max(stack, multivariate_load(hte_finish<float>));
    stack = std::max(stack, multivariate_load(hte_finish<double>));
    return stack;
}

// The state of the attempts of one call: the device memory that the plan of the attempt counted on (0 before the plan
// is made), and before that the device memory known to be needed and the device memory available (for the handoff to
// the host when the device cannot take even the parts before the plan).
struct HteAttempts {
    size_t planned = 0;
    size_t smallest = 0;                     // the smallest plan with the local memory (once the kernels are loaded)
    size_t needed = 0;                       // the smallest plan, before the setup
    size_t available = 0;
    size_t setup = 0;                        // the setup the attempt measured (setup_measured), else 0
    size_t setup_image = 0;                  // the first cuBLAS use under EAGER within `setup` (0: none)
    bool setup_measured = false;
    size_t cached = 0;                       // the segment of the scratch of the first product
    bool warm = false;                       // the state of the device when the attempt started
    bool untouched = false;                  // and whether no allocation of the process was on it then
    size_t image = 0;                        // and the code of cuBLAS that a new handle loads (eager loading)
    int kind = 1;                            // 1: with a cuBLAS handle, 2: without one
    bool handle_failed = false;              // cublasCreate found no device memory for a new handle
    std::optional<MultivariateBlas> blas;    // the handle of the call, the same in all its attempts
};

// One attempt of multivariate_histogram with at most `limit` bytes of device memory: the scores (sources x genes) and
// the plan: the cells of one launch, the columns of one selection of cuts, the targets of one block, the device
// memory of the smallest plan, the device memory that the attempt counted on, whether the normalized series of all
// cells stay on the device (1, else 0), the number of launches in flight, the restarts (set by multivariate_histogram),
// the product columns of one pass of the regression and the targets whose products are held at once (0 without
// summaries), the TFs of one tile of a target block, the passes over the cells and whether the standardized series
// stayed in the host cache (1, else 0).
//   Sample rows (sorted, distinct; CPU int64): pca_rows and level_rows index the rows cell * steps + t of the series,
// change_rows and summary_rows the lagged rows cell * usable + t (time burn + t, usable = steps - tau - burn).
std::tuple<torch::Tensor, std::vector<int64_t>> multivariate_histogram_attempt(
        const torch::Tensor& counts, const std::vector<int>& sources, int tau, int burn, double half_life, int n_pc,
        const torch::Tensor& pca_rows_tensor, const torch::Tensor& level_rows_tensor,
        const torch::Tensor& change_rows_tensor, const torch::Tensor& summary_rows_tensor, int nb, bool change,
        bool summaries, bool output_float64, int device_index, int batch_cells, int batch_targets, size_t limit,
        int64_t restarts, HteAttempts& attempts, int target_begin, int target_end) {
    const hte::HostFpuScope fpu;          // IEEE round to nearest without flush to zero on this thread
    for (const torch::Tensor* t : {&pca_rows_tensor, &level_rows_tensor, &change_rows_tensor, &summary_rows_tensor})
        TORCH_CHECK(t->device().is_cpu() && t->scalar_type() == torch::kInt64 && t->dim() == 1 && t->is_contiguous(),
                    "sample rows must be contiguous CPU int64 vectors");
    TORCH_CHECK(counts.dim() == 3 && counts.is_contiguous() && (counts.device().is_cpu() || counts.is_cuda()),
                "counts must be a contiguous cells x time x genes CPU or CUDA tensor");
    TORCH_CHECK(!counts.is_cuda() || counts.get_device() == device_index, "counts must be on the requested CUDA device");
    TORCH_CHECK(counts.size(0) > 0 && counts.size(0) <= INT32_MAX && counts.size(1) <= INT32_MAX &&
                    counts.size(2) > 0 && counts.size(2) <= INT32_MAX / 3, "invalid count series dimensions");
    const int cells = counts.size(0), steps = counts.size(1), genes = counts.size(2);
    if (target_end == -1) target_end = genes;
    TORCH_CHECK_VALUE(target_begin >= 0 && target_begin < target_end && target_end <= genes,
                      "invalid target range");
    const int target_count = target_end - target_begin;
    TORCH_CHECK(tau > 0 && tau < steps && burn >= 0 && burn < steps - tau,
                "tau and burn_in must leave at least one valid lagged row in each cell");
    TORCH_CHECK(nb >= 2 && nb <= 4, "num_bins must be 2, 3 or 4");
    TORCH_CHECK(!sources.empty() && n_pc >= 0 && n_pc <= genes && int64_t(sources.size()) + n_pc + 2 <= 65535,
                "invalid number of TFs or principal components");
    TORCH_CHECK(summaries || n_pc == 0, "the pairwise conditioning takes no principal components");
    TORCH_CHECK_VALUE(std::isfinite(half_life) && half_life >= 0.0, "half_life must be finite and nonnegative");
    TORCH_CHECK(batch_cells >= 0 && batch_targets >= 0, "batch_cells and batch_targets must be nonnegative");
    const int k = sources.size(), q = k + n_pc + 1, p = q + 1, usable = steps - tau - burn;
    const int64_t total_rows = int64_t(cells) * usable;
    TORCH_CHECK(!summaries || total_rows > p, "too few lagged rows for the requested predictors");
    const int64_t launch_cells = (int64_t(INT32_MAX) - 64) / steps;
    TORCH_CHECK_VALUE(launch_cells >= 1, "one cell of ", steps, " time points exceeds the rows of a CUDA launch");
    std::vector<int> source_of_gene(genes, -1);
    for (int i = 0; i < k; ++i) {
        const int64_t gene = sources[i];
        TORCH_CHECK(gene >= 0 && gene < genes && source_of_gene[gene] < 0, "sources must be distinct valid gene indices");
        source_of_gene[gene] = i;
    }
    auto rows_of = [](const torch::Tensor& t) {
        return c10::ArrayRef<int64_t>(t.data_ptr<int64_t>(), t.numel());
    };
    const auto pca_rows = rows_of(pca_rows_tensor), level_rows = rows_of(level_rows_tensor);
    const auto change_lagged = rows_of(change_rows_tensor), summary_lagged = rows_of(summary_rows_tensor);
    auto check_rows = [](c10::ArrayRef<int64_t> rows, int64_t limit, const char* what) {
        TORCH_CHECK(rows.empty() || (rows.front() >= 0 && rows.back() < limit && std::is_sorted(rows.begin(), rows.end()) &&
                                     std::adjacent_find(rows.begin(), rows.end()) == rows.end()),
                    what, " sample rows must be distinct, sorted and in range");
    };
    check_rows(pca_rows, int64_t(cells) * steps, "PCA");
    check_rows(level_rows, int64_t(cells) * steps, "level");
    check_rows(change_lagged, total_rows, "change");
    check_rows(summary_lagged, total_rows, "summary");
    TORCH_CHECK(n_pc == 0 ? pca_rows.empty() : pca_rows.size() > size_t(n_pc),
                "PCA sample rows: more rows than components, and none without components");
    TORCH_CHECK(!level_rows.empty(), "the level sample needs at least one row");
    TORCH_CHECK(!change || !change_lagged.empty(), "the change sample needs at least one row");
    TORCH_CHECK(!summaries || !summary_lagged.empty(), "the summary sample needs at least one row");
    // the lagged samples as rows of the series (time t of the lagged row)
    auto series_rows = [&](c10::ArrayRef<int64_t> lagged) {
        std::vector<int64_t> out(lagged.size());
        for (size_t j = 0; j < lagged.size(); ++j)
            out[j] = (lagged[j] / usable) * steps + burn + lagged[j] % usable;
        return out;
    };
    const std::vector<int64_t> change_rows = series_rows(change_lagged), summary_rows = series_rows(summary_lagged);
    const bool own_cuts_needed = !summaries || !change;
    const int64_t level_count = level_rows.size(), change_count = change ? change_rows.size() : 0;
    const int64_t m = summaries ? int64_t(summary_rows.size()) : 0;
    const int states = summaries ? nb * nb * nb * nb : nb * nb * nb;

    const auto device = c10::Device(c10::kCUDA, c10::DeviceIndex(device_index));
    const c10::cuda::CUDAGuard guard(device);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device.index()).stream();
    const auto options = torch::TensorOptions().device(device).dtype(output_float64 ? torch::kFloat64 : torch::kFloat32);

    // ------------------------------------------------------------------ the plan
    // The kernels of the call are loaded (they take device memory when they are first launched) and its cuBLAS handle
    // made and used once before the free memory is read. Every buffer counts the memory that the caching allocator of
    // PyTorch takes for it when no cached block holds it (multivariate_segment). The plan of the call fixes whether the
    // series stay resident, the launches in flight and the cells of a launch; each stage then releases the cached
    // blocks of the stages before it and sizes its own batches from the memory free when it starts.
    // the free memory and the PyTorch cache when the attempt starts (the memory that the call finds:
    // multivariate_free_at_start; the setup that it takes: multivariate_setup_bytes)
    size_t free_before = 0;
    {
        size_t total_bytes = 0;
        GTE_CUDA_CHECK(cudaMemGetInfo(&free_before, &total_bytes));
    }
    const size_t reserved_before = multivariate_reserved_bytes(device_index);
    const bool untouched = multivariate_first_allocation(device_index);    // multivariate_setup_bound
    attempts.untouched = untouched;
    attempts.image = multivariate_eager_need(device_index, tenex_code::kBlasInt8);   // (its int8 products)
    const int64_t pool_slots = summaries ? hte_exact_pool_slots(device_index) : 0;
    // the host memory available to the host parts of the call, read once for the attempt
    const size_t host_room = hte::host_room();
    auto seg = [](size_t bytes) -> size_t { return bytes ? multivariate_segment(bytes) : 0; };
    // the segment of the PyTorch cache that the setup takes: the scratch of the first product (calls with a cuBLAS handle)
    const bool takes_handle = summaries || n_pc > 0;
    attempts.cached = takes_handle ? seg(kMultivariateFirstProductBytes) : 0;
    attempts.available = multivariate_free_at_start(free_before);
    attempts.handle_failed = false;
    const size_t d = sizeof(double);
    const size_t upload = counts.is_cuda() ? 0 : size_t(counts.element_size());
    const size_t cell_series = size_t(steps) * genes;
    const size_t series_cell = cell_series * d, raw_cell = cell_series * upload;
    const size_t activity_cell = half_life > 0.0 ? size_t(steps) * k * d : 0;
    const size_t change_cell = change ? cell_series * d : 0;           // the canonical change of the targets
    const size_t resident_bytes = seg(size_t(cells) * series_cell) + seg(size_t(cells) * activity_cell) +
                                  seg(size_t(cells) * change_cell);
    const size_t gram_size = size_t(q) * q;
    const int64_t pca_count = n_pc > 0 ? int64_t(pca_rows.size()) : 0;
    const int64_t pca_block = n_pc > 0 ? std::min<int64_t>(kPcaBlockRows, pca_count) : 0;
    const int64_t pca_blocks = n_pc > 0 ? (pca_count + pca_block - 1) / pca_block : 0;
    const int64_t genes_pad16 = multivariate_round16(genes);
    // the PC projection on int8 tensor cores (as mGTE): the digits of the axes, the scales of the rows and the axes,
    // and the block of eight warps: p tiles of 8 axes (all axes up to 64) and m tiles of 16 rows (mma.sync, code for
    // compute capability 8.0 and newer) or 32 rows (WMMA, 7.x) for the other warps, fewer m tiles when their staging
    // exceeds the shared memory of a block on the device (the tiles change no value). The kernel body and the
    // shared-memory attribute (set once for each device, never lowered) come from multivariate_projection_setup.
    const int p_pad = (n_pc + 7) / 8 * 8, projection_genes = int(genes_pad16);
    const int e_projection_rows = multivariate_scale_exponent(std::sqrt(double(steps - 1)));
    const int e_projection_axes = multivariate_scale_exponent(1.0);
    const MultivariateProjection projection = n_pc > 0 ? multivariate_projection_setup(device_index)
                                                       : MultivariateProjection{};
    const int projection_p_tiles = std::max(1, std::min(p_pad / 8, 8));
    const int projection_axes_block = 8 * projection_p_tiles;
    const int projection_rows_block = n_pc > 0 ? multivariate_projection_rows(projection.mma, projection_p_tiles,
                                                                              projection.smem_limit) : 16;
    const size_t projection_smem = multivariate_projection_smem(projection.mma, projection_rows_block,
                                                                projection_axes_block);
    // the whole call: the output, the indices, the log table, the cuts, the sample rows on the device, the axes and
    // their digits, the design rows of the summary sample and the target moments
    auto common_bytes = [&]() -> size_t { return seg(size_t(k) * target_count * (output_float64 ? 8 : 4)) + seg(size_t(k) * sizeof(int)) +
        seg(size_t(genes) * sizeof(int)) + seg(sizeof(int)) + seg(size_t(hcan::kTableSize) * sizeof(hcan::Fix)) +
        seg(size_t(hcan::kTableSize) * sizeof(int)) + seg(2 * sizeof(int)) +
        seg(size_t(k) * (nb - 1) * d) + 2 * seg(size_t(genes) * (nb - 1) * d) + seg(size_t(level_count) * 8) +
        seg(size_t(change_count) * 8) + 2 * seg(size_t(m) * 8) + seg(size_t(n_pc) * genes * d) +
        seg(size_t(n_pc) * d) + seg(size_t(m) * q * d) +
        seg(n_pc > 0 ? size_t(kMultivariateSlices) * p_pad * projection_genes : 0) +
        (summaries ? seg(3 * size_t(genes) * d) + seg(hte_exact_pool_bytes(pool_slots)) : 0); };
    // PCA (as mGTE): covariance, sums, eigensolver, the rows of the sample, the ring of gathered blocks, the int8 digits
    // of a block and the int32 sums of a tile of genes
    const int64_t block_pad = multivariate_round16(std::max<int64_t>(pca_block, 1));
    auto pca_bytes = [&](int64_t tile, int64_t ring) -> size_t {
        if (n_pc == 0) return 0;
        return seg(size_t(genes) * genes * d) + 2 * seg(size_t(genes) * d) + seg(size_t(pca_count) * 8) +
               seg(size_t(ring) * pca_block * genes * d) + seg(size_t(ring) * genes * d) +
               seg(size_t(kMultivariateSlices) * genes_pad16 * block_pad) +
               seg(size_t(tile) * kMultivariateSlices * kMultivariateSlices * genes_pad16 * sizeof(int32_t)) +
               8 * seg(size_t(std::max(genes, 4)) * d) + seg(size_t(n_pc) * genes * d) +
               seg(size_t(n_pc) * 5 * genes * d) + seg(sizeof(int));
    };
    // The PCA with the covariance on the host (histogram_te::HostPca, the same bits) when the device has no room for the
    // covariance of all genes: on the device only the sampled rows, a block of them and the axes; on the host the
    // covariance, a block of rows as values and as integers, and the copy of a gathered block.
    const size_t pca_host_bytes = n_pc > 0 ? hte::HostPca::bytes(genes, pca_block, n_pc) +
                                                 size_t(pca_block) * genes * d : 0;
    const bool pca_host_possible = n_pc > 0 && pca_host_bytes + size_t(k) * genes * d <= host_room;
    auto pca_device_bytes = [&]() -> size_t {
        if (n_pc == 0) return 0;
        const size_t on_host = seg(size_t(pca_count) * 8) + seg(size_t(pca_block) * genes * d) +
                               seg(size_t(n_pc) * genes * d) + seg(size_t(n_pc) * d);
        return pca_host_possible ? std::min(pca_bytes(16, 1), on_host) : pca_bytes(16, 1);
    };
    // the buffers of a launch: the uploaded counts and, without resident series, the standardized series, the
    // standardized accumulated counts and the change; the accumulated counts before their standardization, the low
    // parts of their log1p values and the flags of the series with an undecided value
    auto launch_bytes = [&](int64_t n, int slots, bool resident) -> size_t {
        return size_t(slots) * (seg(size_t(n) * raw_cell) +
                                (resident ? 0 : seg(size_t(n) * series_cell) + seg(size_t(n) * activity_cell) +
                                                seg(size_t(n) * change_cell))) +
               2 * seg(size_t(n) * activity_cell) + seg(size_t(n) * (size_t(genes) + k));
    };
    auto design_bytes = [&](int64_t n) { return seg(size_t(n) * usable * q * d); };
    // The regression (FP64 products as exact integer products on int8 tensor cores): the design of a launch, the
    // moments of its chunks, the open moments and the scales of the columns, and for a block of `width` product
    // columns, a tile of `tile` design columns and a segment of `rows` rows: the digits of the tile and of the block,
    // the int32 sums of their GEMM and the int64 order sums of the block. Every one of these axes splits (a block is
    // one pass over the cells), so the smallest regression is one cell, 16 rows, 16 columns and 16 design columns.
    const int64_t chunk_rows = multivariate_chunk_cells(usable) * usable;
    auto launch_chunks_of = [&](int64_t n) { return (n * usable + chunk_rows - 1) / chunk_rows + 1; };
    // The products of a chunk of `product_targets` targets (the Gram matrix of the design and the cross products of
    // the current and future values of the targets of the chunk) stay until the last target block of the chunk.
    int64_t product_targets = genes;
    // (with the design factor of the call: L and the diagonal, its keep and flags, and the scratch of its flags)
    auto products_bytes = [&]() -> size_t {
        return summaries ? seg((gram_size + 2 * size_t(product_targets) * q) * d) +
                           seg(size_t(hte::design_doubles(q)) * d) + seg(size_t(q) * sizeof(int)) + seg(size_t(k)) +
                           seg(3 * size_t(q) * d) + seg(size_t(q) + k) : 0; };
    auto regression_bytes = [&](int64_t n, int64_t rows, int64_t width, int64_t tile) -> size_t {
        if (!summaries) return 0;
        const size_t width_pad = size_t(multivariate_round16(width)), tile_pad = size_t(multivariate_round16(tile));
        return design_bytes(n) + seg(size_t(launch_chunks_of(n)) * 3 * genes * d) + seg(6 * size_t(genes) * d) +
               seg((size_t(q) + 2 * size_t(product_targets)) * sizeof(int)) +
               seg(size_t(kMultivariateSlices) * tile_pad * size_t(rows)) +
               seg(size_t(kMultivariateSlices) * width_pad * size_t(rows)) +
               seg(size_t(kMultivariateSlices) * kMultivariateSlices * tile_pad * width_pad * sizeof(int32_t)) +
               seg(size_t(kMultivariateOrders) * q * size_t(width) * sizeof(long long)) +
               // the exact sums of a block and the exact target moments (parts and totals), for the zero test
               seg(size_t(q) * width * sizeof(hte::Wide)) + seg(size_t(kHteMomentParts) * 2 * genes * sizeof(hte::Wide)) +
               seg(2 * size_t(genes) * sizeof(hte::Wide));
    };
    const int64_t smallest_tile = std::min<int64_t>(16, q);
    // the selection of cuts of `w` columns: the sampled values
    const int64_t cut_rows = std::max(level_count, change_count);
    auto cut_bytes = [&](int64_t w) { return seg(size_t(cut_rows) * w * d); };
    // a block of t targets and a tile of s sources: for each target the factorization work, beta, the flags and the
    // current values of the summary sample; for each pair of the tile the coefficients u and v, the flags, the
    // summaries of the sample and their cuts and the counts; and the design of a count launch. The TF axis splits into
    // tiles, and every target uses the design factor of the call (q^2, with the products), so a target holds O(q).
    auto target_bytes = [&](int64_t t, int64_t s, int64_t n) -> size_t {
        size_t bytes = seg(size_t(t) * s * states * 8) + design_bytes(n);
        if (summaries)
            bytes += seg(size_t(t) * hte::target_doubles(q) * d) + seg(size_t(t) * p * sizeof(int)) +
                     seg(size_t(t) * (q + 1) * sizeof(int)) + seg(size_t(t) * sizeof(int)) +
                     seg(size_t(std::min<int64_t>(t, k)) * size_t(hte::design_doubles(q)) * d) +
                     seg(size_t(std::min<int64_t>(t, k)) * 3 * q * d) + seg(size_t(std::min<int64_t>(t, k)) * k) +
                     seg(size_t(t) * p * d) + seg(size_t(t) * k) + 2 * seg(size_t(t) * p * s * d) +
                     seg(size_t(t) * s) + seg(size_t(t) * s * 2 * m * d) + seg(size_t(t) * s * 2 * (nb - 1) * d) +
                     seg(size_t(t) * m * d) +
                     seg(size_t(t) * s * sizeof(int)) + seg(size_t(t) * s * hte::zero::kMostSupport * (sizeof(int) + d)) +
                     // the decisions of the zero test of a tile: records, listed columns and values, zero masks
                     seg(size_t(t) * s * (5 * 8 + 2 * sizeof(int) + 1)) +
                     seg(size_t(t) * s * hte::zero::kMostListed * (sizeof(int) + d)) +
                     seg(size_t(t) * s * 2 * ((size_t(p) + 7) / 8)) +
                     // the filter: two error bounds, the thresholds of the intervals and of the exact cuts and three
                     // states of each pair
                     seg(size_t(t) * s * 2 * d) + 2 * seg(size_t(t) * s * 4 * (nb - 1) * sizeof(uint64_t)) +
                     3 * seg(size_t(t) * s);
        return bytes;
    };
    auto need = [&](bool resident, int64_t n, int slots, int64_t w, int64_t t, int64_t s) {
        const size_t series = resident ? resident_bytes : 0;
        return common_bytes() + products_bytes() + series + launch_bytes(n, slots, resident) +
               std::max({pca_device_bytes(), regression_bytes(n, 16, 16, smallest_tile), cut_bytes(w),
                         target_bytes(t, s, n)});
    };
    const int64_t granule = std::min<int64_t>({cells, launch_cells, batch_cells > 0 ? int64_t(batch_cells)
                                                                                   : int64_t(cells)});
    int64_t regression_granule = granule;
    while (regression_granule > 1 && launch_chunks_of(regression_granule) > 65535) regression_granule /= 2;
    // the cut columns of all kinds (one selection when they fit)
    const int64_t column_granule = int64_t(k) + (own_cuts_needed ? int64_t(genes) : 0) + (change ? int64_t(genes) : 0);
    const size_t largest = need(true, regression_granule, 2, column_granule, std::min<int64_t>(genes, 65535), k);
    product_targets = 1;
    const size_t smallest = std::min(need(false, 1, 1, 1, 1, 1), need(true, 1, 1, 1, 1, 1));
    // The setup, once the smallest plan is known: the cuBLAS handle (a new one takes the default workspace of cuBLAS),
    // the modules of the kernels and the first product. A device that cannot take the setup hands the call to the host
    // with the whole need: the smallest plan and the setup (multivariate_setup_known stands in for the setup it could
    // not measure).
    attempts.needed = smallest;
    attempts.kind = takes_handle ? 1 : 2;
    attempts.warm = multivariate_setup_warm(device_index, attempts.kind, takes_handle);
    // a device without room for the parts that do not split hands the call to the host before the setup: a failed
    // cublasCreate keeps driver memory of its own, which the result of the host work needs
    TORCH_CHECK_WITH(OutOfMemoryError, multivariate_device_bytes(device_index, smallest, 0) >= smallest, "the device "
                     "has less free memory than the ", smallest, " bytes of the parts that do not split");
    // the handle and the setup of the call: those of its first attempt in every later one (multivariate_attempt of mGTE)
    const bool handle_here = takes_handle && !attempts.blas.has_value();    // in the setup window of this attempt
    if (handle_here) attempts.blas.emplace(device_index, stream, tenex_code::kBlasInt8, &attempts.handle_failed);
    std::optional<MultivariateBlas>& blas = attempts.blas;
    size_t counts_stack = 0;                 // the stack of each thread of the kernels (their local memory)
    AT_DISPATCH_ALL_TYPES_AND2(at::ScalarType::UInt16, at::ScalarType::UInt32, counts.scalar_type(),
                              "multivariate histogram TE counts", [&] {
        counts_stack = std::max(multivariate_load(hte_standardize_counts<scalar_t>),
                                multivariate_load(hte_activity<scalar_t>));
    });
    const size_t kernel_stack = std::max(counts_stack, hte_load_kernels());
    // The kernels keep their exact sums in rings within the default stack of a CUDA thread (1024 bytes; the wide sums
    // in the pool of the call), so a call takes no local memory beyond what the context has and never sets the stack
    // limit. Only below a limit that is smaller than their stack (set by the process) does CUDA raise it at the first
    // launch, for every thread the device holds, and keep that memory: the plan counts it (local_bytes).
    const size_t local_bytes = multivariate_local_bytes(device_index, kernel_stack);
    // what the setup took (the free memory that a call needs when it starts counts it: smallest_bytes)
    if (!attempts.setup_measured) {
        if (takes_handle) multivariate_blas_first_products(blas->handle, stream);
        const size_t earlier = blas.has_value() && !handle_here ? blas->made_bytes() : 0;
        const size_t image = handle_here && blas->made() ? attempts.image : 0;
        const size_t bound = multivariate_setup_bound(device_index, attempts.kind, handle_here && blas->made(),
                                                      untouched, image);
        attempts.setup = multivariate_setup_bytes(device_index, attempts.kind, earlier, bound, free_before,
                                                  reserved_before, attempts.cached, attempts.warm, image);
        attempts.setup_image = std::min(image, attempts.setup);
        attempts.setup_measured = true;
    }
    const size_t setup_bytes = attempts.setup;
    attempts.smallest = smallest + local_bytes;
    // the device memory of the call (device_room, with the local memory) and that of its buffers (capacity)
    const size_t device_room = std::min(multivariate_device_bytes(device_index, largest + local_bytes, 0, setup_bytes),
                                        limit);
    const size_t capacity = device_room > local_bytes ? device_room - local_bytes : 0;
    // The parts that do not split (the output, the design rows of the summary sample, the Gram
    // matrix of the design and its factor, one cell of a launch, one column of the cuts, one target and one TF, the PCA
    // covariance or a block of its rows) do not fit the device: the caller runs the call on the host through the CPU
    // path (the same bits), within the host plan of that path. Plan: -1, the smallest bytes (with the local memory of
    // the kernels), the device memory available, the state of that need (0: exact) and the new handle within it (0: not
    // named). A handle that the attempt made is given back (MultivariateBlas).
    auto to_host = [&]() {
        return std::tuple<torch::Tensor, std::vector<int64_t>>{
            torch::empty({0}, torch::TensorOptions().dtype(torch::kFloat64)),
            std::vector<int64_t>{-1, int64_t(std::min<size_t>(smallest + local_bytes + setup_bytes, INT64_MAX)),
                                 int64_t(std::min<size_t>(device_room + setup_bytes, INT64_MAX)), 0, 0}};
    };
    if (smallest > capacity) return to_host();
    auto most = [&](int64_t high, auto fits) {   // the most units up to high for which fits(units) holds (fits(1) holds)
        int64_t low = 1;
        while (low < high) {
            const int64_t mid = low + (high - low + 1) / 2;
            if (fits(mid)) low = mid;
            else high = mid - 1;
        }
        return low;
    };
    const bool resident = need(true, 1, 1, 1, 1, 1) <= capacity;
    const int64_t target_limit = std::min<int64_t>(target_count, batch_targets > 0 ? batch_targets : 65535);
    const int slots = need(resident, 1, 2, 1, 1, 1) <= capacity ? 2 : 1;
    // Every target block takes one count pass over all cells (and without resident series one upload and
    // standardization of all cells), while the cells of a launch only need to fill the device. So the launch first
    // leaves room for the largest target block that a launch of fill_cells cells (one thread for each gene of a cell
    // on every thread the device holds) allows, and then takes as many cells as that room keeps.
    int device_multiprocessors = 0, device_threads = 0;
    GTE_CUDA_CHECK(cudaDeviceGetAttribute(&device_multiprocessors, cudaDevAttrMultiProcessorCount, device_index));
    GTE_CUDA_CHECK(cudaDeviceGetAttribute(&device_threads, cudaDevAttrMaxThreadsPerMultiProcessor, device_index));
    const int64_t fill_cells = std::min<int64_t>(regression_granule, std::max<int64_t>(
        1, (int64_t(device_multiprocessors) * device_threads + genes - 1) / genes));
    // (with their products: a chunk of products holds at least the targets of a block, and the products of all
    // targets at once when the room left allows, else one regression for each chunk of targets). A block holds all
    // sources when one target with all of them fits, else one target and a tile of the sources (whole tiles of 32
    // when more than one tile fits).
    // When not even one target with all sources fits next to a launch of fill_cells cells, the launch takes the cells
    // that half of the memory above the smallest plan holds, and the target block (its sources first) the rest.
    const bool fills = need(resident, fill_cells, slots, 1, 1, k) <= capacity;
    int64_t half_cells = fill_cells;
    if (!fills) {
        const size_t base = need(resident, 1, slots, 1, 1, 1), half = (capacity - base) / 2;
        half_cells = most(fill_cells, [&](int64_t n) { return need(resident, n, slots, 1, 1, 1) - base <= half; });
    }
    const int64_t preferred_sources = fills ? k : most(k, [&](int64_t s) {
        return need(resident, half_cells, slots, 1, 1, s) <= capacity; });
    const int64_t preferred_targets = preferred_sources < k ? 1 : most(target_limit, [&](int64_t t) {
        product_targets = t;
        return need(resident, half_cells, slots, 1, t, k) <= capacity; });
    product_targets = preferred_targets;
    const int64_t group_cells = most(regression_granule, [&](int64_t n) {
        return need(resident, n, slots, 1, preferred_targets, preferred_sources) <= capacity; });
    product_targets = preferred_targets - 1 + most(target_count - preferred_targets + 1, [&](int64_t x) {
        product_targets = preferred_targets - 1 + x;
        return need(resident, group_cells, slots, 1, preferred_targets, preferred_sources) <= capacity; });
    // The host memory of the zero test of the coefficients (histogram_te::zero), planned within the available host
    // memory next to the output: the exact sums of the Gram matrix, of the products of a chunk of targets and of the
    // target moments (24 bytes each), the inverses of the Gram matrix modulo the filter primes and the Gauss-Jordan
    // buffers of one target, the exact relations of the flags, for every thread the vectors and test states of a
    // target, and for a block of targets its float solve and coefficients. When they do not fit, the chunks and the blocks take fewer targets; a ValueError
    // when one target does not fit.
    int64_t host_targets = genes;
    const size_t threads_zero = size_t(std::max(1, at::get_num_threads()));
    auto zero_host_bytes = [&](int64_t chunk_targets, int64_t block_targets) -> size_t {
        if (!summaries) return 0;
        return (gram_size + 2 * size_t(chunk_targets) * q + 2 * size_t(genes)) * sizeof(hte::Wide) +
               (size_t(hte::zero::kFilterPrimes) * gram_size + 2 * size_t(p) * p) * d +
               // the exact relations of the flags on the calling thread: the design (q + k design flags and states,
               // the diagonal of the factor) and the relation of a target (its float coefficients, kept columns and
               // flags)
               hte::zero::relation_bytes(q) + 2 * (size_t(q) + k) + size_t(q) * (2 * d + sizeof(int)) +
               threads_zero * ((4 + size_t(hte::zero::kMostRemoved)) * size_t(q) * d + 11 * size_t(k) * p) +
               size_t(block_targets) * (size_t(p) * d + (size_t(p) + 2) * sizeof(int) + size_t(k) +
                                        size_t(k) * (sizeof(int) + hte::zero::kMostSupport * (sizeof(int) + d) +
                                                     sizeof(hte::zero::Decision) + sizeof(hte::zero::SourceSupport) +
                                                     2 * hte::zero::kMostListed * (sizeof(int) + d) +
                                                     4 * ((size_t(p) + 7) / 8) + 5 * 8 + 2 * sizeof(int) + 1));
    };
    if (summaries) {
        const size_t room_host = host_room, output_host = size_t(k) * genes * d;
        auto fits_host = [&]() { return output_host + zero_host_bytes(product_targets, host_targets) <= room_host; };
        while (!fits_host() && (product_targets > 1 || host_targets > 1)) {
            if (host_targets > 1) host_targets = (host_targets + 1) / 2;
            else product_targets = (product_targets + 1) / 2;
        }
        TORCH_CHECK_VALUE(fits_host(), "multivariate histogram TE needs ", output_host + zero_host_bytes(1, 1),
                          " bytes of host memory for the output and the exact sums of the zero test of the "
                          "coefficients (the Gram matrix of the design and one target), but ", room_host,
                          " bytes are available");
    }
    const int64_t target_granule = std::min<int64_t>({product_targets, target_limit, host_targets});
    attempts.planned = need(resident, group_cells, slots, 1, preferred_targets, preferred_sources) + local_bytes;
    // The bytes that the call holds outside its stages (the upload buffers of resident series only for the first
    // pass), and the room of a stage: the free memory once the cached blocks are released, at most what the plan
    // leaves it.
    size_t held = common_bytes() + products_bytes() + (resident ? resident_bytes : 0) +
                  launch_bytes(group_cells, slots, resident);
    // the local memory that the first launch of a kernel may still take (local_bytes, normally 0)
    const size_t launch_reserve = local_bytes;
    // tests: the hook multivariate_hte_taken=n makes the first stage of each of the first n attempts find no free
    // memory, as when another process took it
    bool taken_pending = false;
    if (const char* taken = tenex_hooks::get("multivariate_hte_taken"); taken != nullptr && taken[0] != '\0')
        taken_pending = restarts < std::strtoll(taken, nullptr, 10);
    auto stage_room = [&]() -> size_t {
        GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
        c10::cuda::CUDACachingAllocator::emptyCache();
        if (taken_pending) {
            taken_pending = false;
            return 0;
        }
        size_t free_bytes = 0, total_bytes = 0;
        GTE_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        const size_t real = free_bytes > launch_reserve ? free_bytes - launch_reserve : 0;
        return std::min(real, capacity > held ? capacity - held : size_t(0));
    };
    auto check_room = [&](size_t room, size_t smallest_stage, const char* stage) {
        TORCH_CHECK_VALUE(smallest_stage <= room, "multivariate histogram TE: the ", stage, " needs ", smallest_stage,
                          " bytes of device memory, but ", room, " bytes are free on cuda:", device_index,
                          " (other processes took memory during the call)");
    };
    int64_t column_block = 0, target_block = 0, source_block = 0, product_columns = 0;

    // ------------------------------------------------------------------ inputs and launches
    auto te = torch::empty({k, target_count}, options);
    // the pool of full accumulators for the wide exact sums (free locks)
    MultivariateBuffer<unsigned char> exact_pool_memory(stream, summaries ? hte_exact_pool_bytes(pool_slots) : 0);
    HteExactPool exact_pool{nullptr, nullptr, int(pool_slots)};
    if (summaries) {
        exact_pool.sums = reinterpret_cast<hte::ExactAcc*>(exact_pool_memory.data);
        exact_pool.locks = reinterpret_cast<unsigned int*>(exact_pool_memory.data +
                                                           size_t(pool_slots) * 2 * sizeof(hte::ExactAcc));
        GTE_CUDA_CHECK(cudaMemsetAsync(exact_pool.locks, 0, size_t(pool_slots) * sizeof(unsigned int), stream));
    }
    MultivariateBuffer<int> sources_d(stream, k), source_of_gene_d(stream, genes), invalid(stream, 1);
    GTE_CUDA_CHECK(cudaMemcpyAsync(sources_d.data, sources.data(), k * sizeof(int), cudaMemcpyHostToDevice, stream));
    GTE_CUDA_CHECK(cudaMemcpyAsync(source_of_gene_d.data, source_of_gene.data(), genes * sizeof(int),
                                  cudaMemcpyHostToDevice, stream));
    GTE_CUDA_CHECK(cudaMemsetAsync(invalid.data, 0, sizeof(int), stream));
    // the decay of the accumulation from the host-independent exp, as on the CPU path
    const double decay = half_life > 0.0 ? gaussian_te::fixed_math::exp(-0x1.62e42fefa39efp-1 / half_life) : 0.0;
    // the log1p of the integer counts (double-double) and the smallest prime factors of the canonical standardization
    const std::vector<hcan::Fix>& host_log_table = hcan::fixed_log_table();
    const std::vector<int>& host_spf = hcan::smallest_prime_factors();
    MultivariateBuffer<hcan::Fix> log_table(stream, hcan::kTableSize);
    MultivariateBuffer<int> spf_table(stream, hcan::kTableSize), undecided_count(stream, 2);
    GTE_CUDA_CHECK(cudaMemcpyAsync(log_table.data, host_log_table.data(), hcan::kTableSize * sizeof(hcan::Fix),
                                  cudaMemcpyHostToDevice, stream));
    GTE_CUDA_CHECK(cudaMemcpyAsync(spf_table.data, host_spf.data(), hcan::kTableSize * sizeof(int),
                                  cudaMemcpyHostToDevice, stream));
    MultivariateBuffer<int64_t> level_d(stream, level_count), change_d(stream, change_count), summary_d(stream, m),
        summary_lagged_d(stream, m);
    // copies from pageable memory: the stream is synchronized before the vectors go out of scope (at the first
    // synchronization below, before any of them is released)
    GTE_CUDA_CHECK(cudaMemcpyAsync(level_d.data, level_rows.data(), level_count * 8, cudaMemcpyHostToDevice, stream));
    if (change_count)
        GTE_CUDA_CHECK(cudaMemcpyAsync(change_d.data, change_rows.data(), change_count * 8, cudaMemcpyHostToDevice,
                                      stream));
    if (m) {
        GTE_CUDA_CHECK(cudaMemcpyAsync(summary_d.data, summary_rows.data(), m * 8, cudaMemcpyHostToDevice, stream));
        GTE_CUDA_CHECK(cudaMemcpyAsync(summary_lagged_d.data, summary_lagged.data(), m * 8, cudaMemcpyHostToDevice,
                                      stream));
    }
    MultivariateBuffer<double> source_cuts(stream, size_t(k) * (nb - 1)), own_cuts(stream, size_t(genes) * (nb - 1)),
        future_cuts(stream, size_t(genes) * (nb - 1));

    int least_priority = 0, greatest_priority = 0;
    GTE_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority));
    MultivariateStream copy_stream(least_priority);
    const cudaStream_t copier = copy_stream.stream;
    std::vector<cudaStream_t> others{copier};
    const int64_t cell_bytes = int64_t(cell_series) * counts.element_size();
    const unsigned char* const input_bytes = static_cast<const unsigned char*>(counts.data_ptr());
    std::optional<MultivariateUploader> uploader;
    if (!counts.is_cuda()) uploader.emplace(size_t(cells) * size_t(cell_bytes));
    // Standardize `length` cells (first cell `first`) from their counts: the canonical z of every gene, the change of
    // the targets (change form) and the z of the accumulated counts of the sources (with a half-life). The series with
    // an undecided value get their exact values on the host (standardize_exact) and are copied back.
    MultivariateBuffer<double> activity_scratch(stream, size_t(group_cells) * steps * (half_life > 0.0 ? k : 0));
    MultivariateBuffer<double> activity_low(stream, size_t(group_cells) * steps * (half_life > 0.0 ? k : 0));
    MultivariateBuffer<unsigned char> undecided(stream, size_t(group_cells) * (size_t(genes) + k));
    // The exact values of the undecided series of each launch, found in its first normalization: a later pass over the
    // same cells (a plan without resident series) copies them again without reading the flags back (no wait for the
    // device) and without recomputing them.
    struct HteCorrection {
        int cell, column;
        bool source;
        std::vector<double> z, f;
    };
    std::vector<int> launch_known(size_t((cells + group_cells - 1) / group_cells), 0);
    std::vector<std::vector<HteCorrection>> launch_corrections(launch_known.size());
    // Kept for the later passes only when they normalize again (no resident series and no host cache), and only
    // within the host memory that the plan leaves (corrections_room, set with the host cache below); else freed once
    // copied, and a launch whose values do not fit is computed again in every pass.
    bool corrections_kept = false;
    size_t corrections_room = 0, corrections_held = 0;
    // the host memory of the exact values of one series: its record and values (z, and the change of a gene)
    auto correction_bytes = [&](bool source) {
        return sizeof(HteCorrection) + size_t(steps) * d * (!source && change ? 2 : 1);
    };
    // the scratch of one host thread of the exact path: the counts and values of one series (x, z and the change)
    // and the working values of standardize_exact (its z and change, and balls of 256 bits for each value)
    const size_t exact_scratch = size_t(steps) * (size_t(counts.element_size()) + 5 * d + 64);
    const size_t threads_host = size_t(std::max(1, at::get_num_threads()));
    auto apply_corrections = [&](const std::vector<HteCorrection>& list, double* normalized, double* activity,
                                 double* change_out) {
        for (const HteCorrection& item : list) {
            if (!item.source) {
                GTE_CUDA_CHECK(cudaMemcpy2DAsync(normalized + int64_t(item.cell) * cell_series + item.column,
                                                 genes * sizeof(double), item.z.data(), sizeof(double), sizeof(double),
                                                 steps, cudaMemcpyHostToDevice, stream));
                if (change_out && !item.f.empty())
                    GTE_CUDA_CHECK(cudaMemcpy2DAsync(change_out + int64_t(item.cell) * cell_series + item.column,
                                                     genes * sizeof(double), item.f.data(), sizeof(double),
                                                     sizeof(double), steps, cudaMemcpyHostToDevice, stream));
            } else {
                GTE_CUDA_CHECK(cudaMemcpy2DAsync(activity + int64_t(item.cell) * steps * k + item.column,
                                                 k * sizeof(double), item.z.data(), sizeof(double), sizeof(double),
                                                 steps, cudaMemcpyHostToDevice, stream));
            }
        }
    };
    auto normalize = [&](const unsigned char* input_cells, int64_t first, int length, double* normalized,
                         double* activity, double* change_out) {
        const size_t launch = size_t(first / group_cells);
        if (launch_known[launch]) {
            // the standardization kernels below, then the exact values found before (no readback)
            AT_DISPATCH_ALL_TYPES_AND2(at::ScalarType::UInt16, at::ScalarType::UInt32, counts.scalar_type(),
                                      "multivariate histogram TE counts", [&] {
                const scalar_t* input = reinterpret_cast<const scalar_t*>(input_cells);
                hte_standardize_counts<scalar_t><<<multivariate_grid(int64_t(length) * genes), 128, 0, stream>>>(
                    input, length, steps, genes, log_table.data, spf_table.data, tau, burn, steps - tau, normalized,
                    change_out, invalid.data, undecided.data, undecided_count.data);
                if (activity) {
                    hte_activity<scalar_t><<<multivariate_grid(int64_t(length) * k), 128, 0, stream>>>(
                        input, length, steps, genes, k, sources_d.data, decay, activity_scratch.data, invalid.data);
                    hte_value_logs<<<multivariate_grid(int64_t(length) * steps * k), 128, 0, stream>>>(
                        activity_scratch.data, int64_t(length) * steps * k, log_table.data, activity,
                        activity_low.data);
                    hte_standardize_values<<<multivariate_grid(int64_t(length) * k), 128, 0, stream>>>(
                        activity_scratch.data, activity_low.data, length, steps, k, spf_table.data, activity,
                        undecided.data + size_t(length) * genes, undecided_count.data + 1);
                }
                GTE_CUDA_CHECK(cudaGetLastError());
            });
            apply_corrections(launch_corrections[launch], normalized, activity, change_out);
            return;
        }
        launch_known[launch] = 1;
        std::vector<HteCorrection>& found = launch_corrections[launch];
        GTE_CUDA_CHECK(cudaMemsetAsync(undecided_count.data, 0, 2 * sizeof(int), stream));
        AT_DISPATCH_ALL_TYPES_AND2(at::ScalarType::UInt16, at::ScalarType::UInt32, counts.scalar_type(),
                                  "multivariate histogram TE counts", [&] {
            const scalar_t* input = reinterpret_cast<const scalar_t*>(input_cells);
            hte_standardize_counts<scalar_t><<<multivariate_grid(int64_t(length) * genes), 128, 0, stream>>>(
                input, length, steps, genes, log_table.data, spf_table.data, tau, burn, steps - tau, normalized,
                change_out, invalid.data, undecided.data, undecided_count.data);
            if (activity) {
                hte_activity<scalar_t><<<multivariate_grid(int64_t(length) * k), 128, 0, stream>>>(
                    input, length, steps, genes, k, sources_d.data, decay, activity_scratch.data, invalid.data);
                hte_value_logs<<<multivariate_grid(int64_t(length) * steps * k), 128, 0, stream>>>(
                    activity_scratch.data, int64_t(length) * steps * k, log_table.data, activity, activity_low.data);
                hte_standardize_values<<<multivariate_grid(int64_t(length) * k), 128, 0, stream>>>(
                    activity_scratch.data, activity_low.data, length, steps, k, spf_table.data, activity,
                    undecided.data + size_t(length) * genes, undecided_count.data + 1);
            }
            GTE_CUDA_CHECK(cudaGetLastError());
        });
        int counts_undecided[2] = {0, 0};
        GTE_CUDA_CHECK(cudaMemcpyAsync(counts_undecided, undecided_count.data, 2 * sizeof(int), cudaMemcpyDeviceToHost,
                                      stream));
        GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (counts_undecided[0] == 0 && counts_undecided[1] == 0) return;
        std::vector<unsigned char> flags(size_t(length) * (size_t(genes) + k));
        GTE_CUDA_CHECK(cudaMemcpy(flags.data(), undecided.data, flags.size(), cudaMemcpyDeviceToHost));
        // The undecided series (cell, column) of the launch, each a unit of the host threads with the scratch of one
        // series (exact_scratch). Their exact values stay for the later passes when they fit the room that the plan
        // leaves (corrections_room); the threads then take only what the kept values leave (one thread at least,
        // planned with the other host memory).
        const int columns = genes + (activity ? k : 0);
        std::vector<int64_t> units;
        size_t bytes = 0;
        for (int c = 0; c < length; ++c)
            for (int col = 0; col < columns; ++col) {
                const bool source = col >= genes;
                if (!flags[source ? size_t(length) * genes + size_t(c) * k + (col - genes) : size_t(c) * genes + col])
                    continue;
                units.push_back(int64_t(c) * columns + col);
                bytes += correction_bytes(source);
            }
        const bool keep_launch = corrections_kept && corrections_held + bytes <= corrections_room;
        const size_t left = corrections_room - std::min(corrections_room, corrections_held + (keep_launch ? bytes : 0));
        const size_t per_thread = exact_scratch + (keep_launch ? 0 : kExactBlock * correction_bytes(false));
        const int64_t threads_used = std::max<int64_t>(1, std::min<int64_t>(
            threads_host, 1 + int64_t(left / per_thread)));
        // blocks of kExactBlock units for each thread (at most threads_used threads, each with its scratch); the
        // values of a block go to the device in the order of the units
        const int64_t block = threads_used * kExactBlock;
        for (int64_t u0 = 0; u0 < int64_t(units.size()); u0 += block) {
            const int64_t u1 = std::min<int64_t>(int64_t(units.size()), u0 + block);
            std::vector<HteCorrection> results(static_cast<size_t>(u1 - u0));
            hte::parallel_for(u0, u1, kExactBlock, [&](int64_t e0, int64_t e1) {
                // a worker thread has its own current device (0): the copies below read the device of the counts
                c10::cuda::OptionalCUDAGuard device_guard;
                if (counts.is_cuda()) device_guard.set_device(counts.device());
                const size_t element = size_t(counts.element_size());
                std::vector<unsigned char> raw(size_t(steps) * element);
                std::vector<double> x(steps), zs(steps), fs(steps, 0.0);
                for (int64_t e = e0; e < e1; ++e) {
                    const int c = int(units[size_t(e)] / columns), col = int(units[size_t(e)] % columns);
                    const bool source = col >= genes;
                    const int gene = source ? sources[col - genes] : col;
                    // the counts of the series (a column of the cell), as doubles (a negative or nonfinite count 0)
                    const unsigned char* from = input_bytes + (first + c) * cell_bytes + size_t(gene) * element;
                    if (counts.is_cuda())
                        GTE_CUDA_CHECK(cudaMemcpy2D(raw.data(), element, from, size_t(genes) * element, element, steps,
                                                    cudaMemcpyDeviceToHost));
                    else
                        for (int t = 0; t < steps; ++t)
                            std::memcpy(raw.data() + size_t(t) * element, from + size_t(t) * genes * element, element);
                    AT_DISPATCH_ALL_TYPES_AND2(at::ScalarType::UInt16, at::ScalarType::UInt32, counts.scalar_type(),
                                              "multivariate histogram TE counts", [&] {
                        const scalar_t* v = reinterpret_cast<const scalar_t*>(raw.data());
                        double a = 0.0;
                        for (int t = 0; t < steps; ++t) {
                            const double value = double(v[t]);
                            const double count = std::isfinite(value) && value >= 0.0 ? value : 0.0;
                            if (source) {
                                a = decay * a + count;
                                x[t] = std::isfinite(a) ? a : 0.0;
                                if (!std::isfinite(a)) a = 0.0;
                            } else {
                                x[t] = count;
                            }
                        }
                    });
                    HteCorrection& item = results[size_t(e - u0)];
                    item.cell = c;
                    item.source = source;
                    item.column = source ? col - genes : col;
                    if (!source) {
                        hcan::standardize_exact(x, zs.data(), 1, change_out ? fs.data() : nullptr, 1, tau, burn,
                                                steps - tau);
                        item.z = zs;
                        if (change_out) item.f = fs;
                    } else {
                        hcan::standardize_exact(x, zs.data(), 1, nullptr, 1, tau, 0, 0);
                        item.z = zs;
                    }
                }
            });
            apply_corrections(results, normalized, activity, change_out);
            if (keep_launch)
                for (auto& item : results) found.push_back(std::move(item));
            // (else freed once copied: pageable copies are staged)
        }
        if (keep_launch) corrections_held += bytes;
        else if (corrections_kept) launch_known[launch] = 0;        // the next pass computes them again
    };
    MultivariateBuffer<double> resident_series(stream), resident_activity(stream), resident_change(stream);
    if (resident) {
        resident_series.allocate(size_t(cells) * cell_series);
        if (half_life > 0.0) resident_activity.allocate(size_t(cells) * steps * k);
        if (change) resident_change.allocate(size_t(cells) * cell_series);
    }
    MultivariateBuffer<unsigned char> raw[2] = {MultivariateBuffer<unsigned char>(stream),
                                                MultivariateBuffer<unsigned char>(stream)};
    MultivariateBuffer<double> launch_series[2] = {MultivariateBuffer<double>(stream), MultivariateBuffer<double>(stream)};
    MultivariateBuffer<double> launch_activity[2] = {MultivariateBuffer<double>(stream),
                                                     MultivariateBuffer<double>(stream)};
    MultivariateBuffer<double> launch_change[2] = {MultivariateBuffer<double>(stream), MultivariateBuffer<double>(stream)};
    for (int s = 0; s < slots; ++s) {
        if (upload) raw[s].allocate(size_t(group_cells) * cell_bytes);
        if (!resident) {
            launch_series[s].allocate(size_t(group_cells) * cell_series);
            if (half_life > 0.0) launch_activity[s].allocate(size_t(group_cells) * steps * k);
            if (change) launch_change[s].allocate(size_t(group_cells) * cell_series);
        }
    }
    // Without resident series the standardized values of every cell stay in pinned host memory after the first pass
    // when the host has room for them (the hook multivariate_host_bytes lowers the room in tests): later passes copy
    // them back instead of uploading and standardizing the counts again (the same doubles; one copy for each launch in
    // place of the standardization kernels, whose time does not shrink with the cells of a launch). The layout: the
    // series of all cells, then their accumulated counts, then their changes.
    struct HostCache {
        double* data = nullptr;
        bool pinned = false;
        std::vector<double> pageable;
        ~HostCache() {
            if (pinned && data) (void)cudaFreeHost(data);
        }
    } host_cache;
    const size_t activity_values = half_life > 0.0 ? size_t(steps) * k : 0;
    const size_t change_values = change ? cell_series : 0;
    // The host memory of the call next to the cache: the output on the host, the CLR of the padded matrix on the CPU
    // (3 genes^2 floats, when the device has no room for it), the zero test as planned above, the exact path of the
    // undecided series (the flags and units of a launch, and one thread with the scratch of one series and the values
    // of a block) and the staging of the uploads.
    const size_t cache_bytes = resident ? 0 : size_t(cells) * (cell_series + activity_values + change_values) * d;
    const size_t zero_host = zero_host_bytes(product_targets, target_granule);
    const size_t host_others = 12 * size_t(genes) * genes + size_t(k) * genes * d + zero_host +
                               size_t(group_cells) * (size_t(genes) + k) * (1 + sizeof(int64_t)) + exact_scratch +
                               size_t(kExactBlock) * correction_bytes(false) +
                               2 * std::max<size_t>(std::min<size_t>(size_t(cells) * size_t(cell_bytes),
                                                                     size_t(1) << 20),
                                                    (size_t(cells) * size_t(cell_bytes) + 31) / 32);
    const size_t room_host = host_room;
    if (!resident && cache_bytes <= room_host && host_others <= room_host - cache_bytes) {
        // the cache when the host holds it next to that memory: pinned memory first, pageable memory when the pinning
        // fails
        bool pin = true;                              // tests: a limit of the pinned memory below the cache
        if (const char* emulated = tenex_hooks::get("multivariate_pinned_bytes");
            emulated != nullptr && emulated[0] != '\0')
            pin = cache_bytes <= size_t(std::strtoull(emulated, nullptr, 10));
        if (pin && cudaHostAlloc(reinterpret_cast<void**>(&host_cache.data), cache_bytes, cudaHostAllocDefault) ==
                       cudaSuccess) {
            host_cache.pinned = true;
        } else {
            (void)cudaGetLastError();
            host_cache.data = nullptr;
            try {
                host_cache.pageable.resize(cache_bytes / d);
                host_cache.data = host_cache.pageable.data();
            } catch (const std::bad_alloc&) {
                host_cache.data = nullptr;            // no cache: every pass standardizes its cells
            }
        }
    }
    // The room left: without the cache the exact values of the undecided series stay for the later passes within it,
    // and the exact path takes more host threads only within what the kept values leave of it.
    {
        const size_t taken = host_others + (host_cache.data ? cache_bytes : 0);
        corrections_room = room_host > taken ? room_host - taken : 0;
    }
    corrections_kept = !resident && host_cache.data == nullptr;
    double* const cache_series = host_cache.data;
    double* const cache_activity = host_cache.data ? cache_series + size_t(cells) * cell_series : nullptr;
    double* const cache_change = host_cache.data ? cache_activity + size_t(cells) * activity_values : nullptr;
    bool cache_ready = false;
    MultivariateEvent uploaded[2], consumed[2], used[2];
    bool normalized_all = false;
    int64_t uploads = 0;        // the launches that normalized cells, over all passes (slot uploads % slots)
    int64_t passes = 0;         // the passes over the cells
    MultivariateJoin join{stream, others};
    // One pass over the cells, launch by launch: body(first cell, cells, standardized series, standardized accumulated
    // counts or nullptr, change or nullptr). The first pass with resident series normalizes every cell into them;
    // without, the first pass uploads (on the copy stream, through the pinned buffers) and normalizes the cells of each
    // launch and keeps them in the host cache, and the later passes copy them back from it (on the copy stream). Without
    // the host cache every pass uploads and normalizes again (the exact values of the undecided series from the first
    // pass, without a readback).
    auto for_each_launch = [&](auto&& body) {
        ++passes;
        {
            MultivariateEvent allocated;
            allocated.record(stream);
            allocated.wait(copier);
        }
        for (int64_t first = 0; first < cells; first += group_cells) {
            const int length = int(std::min<int64_t>(group_cells, cells - first));
            const int s = int(uploads % slots);
            double* normalized;
            double* activity;
            double* change_series;
            if (resident) {
                normalized = resident_series.data + first * int64_t(cell_series);
                activity = resident_activity.data ? resident_activity.data + first * steps * int64_t(k) : nullptr;
                change_series = resident_change.data ? resident_change.data + first * int64_t(cell_series) : nullptr;
            } else {
                normalized = launch_series[s].data;
                activity = launch_activity[s].data;
                change_series = launch_change[s].data;
            }
            if (!resident && cache_ready) {
                // the standardized values of the first pass, back from the host cache
                if (uploads >= slots) used[s].wait(copier);
                auto back = [&](double* to, const double* cache, size_t per_cell) {
                    if (per_cell)
                        GTE_CUDA_CHECK(cudaMemcpyAsync(to, cache + size_t(first) * per_cell,
                                                      size_t(length) * per_cell * d, cudaMemcpyHostToDevice, copier));
                };
                back(normalized, cache_series, cell_series);
                back(activity, cache_activity, activity_values);
                back(change_series, cache_change, change_values);
                uploaded[s].record(copier);
                uploaded[s].wait(stream);
                ++uploads;
            } else if (!resident || !normalized_all) {
                const unsigned char* input = input_bytes + first * cell_bytes;
                if (uploader) {
                    if (uploads >= slots) consumed[s].wait(copier);
                    uploader->copy(raw[s].data, input, size_t(length) * cell_bytes, copier);
                    uploaded[s].record(copier);
                    uploaded[s].wait(stream);
                    input = raw[s].data;
                }
                normalize(input, first, length, normalized, activity, change_series);
                if (uploader) consumed[s].record(stream);
                if (!resident && host_cache.data) {
                    // into the host cache (in the order of the stream, before the launch buffers are reused)
                    auto keep = [&](double* cache, const double* from, size_t per_cell) {
                        if (per_cell)
                            GTE_CUDA_CHECK(cudaMemcpyAsync(cache + size_t(first) * per_cell, from,
                                                          size_t(length) * per_cell * d, cudaMemcpyDeviceToHost,
                                                          stream));
                    };
                    keep(cache_series, normalized, cell_series);
                    keep(cache_activity, activity, activity_values);
                    keep(cache_change, change_series, change_values);
                }
                ++uploads;
            }
            body(first, length, static_cast<const double*>(normalized), static_cast<const double*>(activity),
                 static_cast<const double*>(change_series));
            if (!resident) used[s].record(stream);
        }
        // the copies into the cache precede every later copy back: each pass first makes the copy stream wait for
        // the work of the stream (above)
        if (!resident && host_cache.data) cache_ready = true;
        if (resident && !normalized_all) {
            normalized_all = true;
            for (int s = 0; s < slots; ++s) raw[s].release();
            held -= size_t(slots) * seg(size_t(group_cells) * raw_cell);
        }
    };
    // the sampled rows [at, end) of a sorted vector of series rows that lie in the cells [first, first + length)
    auto sample_range = [&](const auto& rows, int64_t first, int length, int64_t& at, int64_t& end) {
        at = std::lower_bound(rows.begin(), rows.end(), first * steps) - rows.begin();
        end = std::lower_bound(rows.begin(), rows.end(), (first + length) * steps) - rows.begin();
    };

    // ------------------------------------------------------------------ PCA (the ring of mGTE)
    MultivariateBuffer<double> axes(stream), pc_offset(stream);
    const size_t pca_room = n_pc > 0 ? stage_room() : 0;
    const bool pca_on_host = n_pc > 0 && pca_host_possible && pca_bytes(16, 1) > pca_room;
    if (pca_on_host) {
        // the sampled rows gathered on the device block by block, the covariance and the eigensolver on the host
        check_room(pca_room, pca_device_bytes(), "PCA (covariance on the host)");
        MultivariateBuffer<int64_t> selected(stream, pca_count);
        MultivariateBuffer<double> block(stream, size_t(pca_block) * genes);
        GTE_CUDA_CHECK(cudaMemcpyAsync(selected.data, pca_rows.data(), size_t(pca_count) * sizeof(int64_t),
                                      cudaMemcpyHostToDevice, stream));
        hte::HostPca pca(genes, pca_block, multivariate_scale_exponent(std::sqrt(double(steps - 1))));
        std::vector<double> rows_host(size_t(pca_block) * genes);
        int64_t at = 0, block_first = 0;
        auto flush = [&](int64_t end) {             // the rows [block_first, end) of the block to the host PCA
            const int64_t count = end - block_first;
            if (count <= 0) return;
            GTE_CUDA_CHECK(cudaMemcpyAsync(rows_host.data(), block.data, size_t(count) * genes * d,
                                          cudaMemcpyDeviceToHost, stream));
            GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
            for (int64_t r = 0; r < count; ++r) pca.add_row(rows_host.data() + r * genes);
            block_first = end;
        };
        for_each_launch([&](int64_t first, int length, const double* normalized, const double*, const double*) {
            const int64_t end = std::lower_bound(pca_rows.begin() + at, pca_rows.end(),
                                                 (first + length) * steps) - pca_rows.begin();
            while (at < end) {
                const int64_t block_end = std::min<int64_t>(block_first + pca_block, pca_count);
                const int64_t piece_end = std::min(block_end, end);
                multivariate_pca_gather<<<multivariate_grid((piece_end - at) * genes), kThreads, 0, stream>>>(
                    normalized, selected.data + at, block.data + (at - block_first) * genes, int(piece_end - at),
                    genes, first * steps);
                GTE_CUDA_CHECK(cudaGetLastError());
                at = piece_end;
                if (at == block_end) flush(at);
            }
        });
        flush(at);
        std::vector<double> axes_host(size_t(n_pc) * genes), offset_host(n_pc);
        pca.finish(pca_count, n_pc, axes_host.data(), offset_host.data());
        axes.allocate(int64_t(n_pc) * genes);
        pc_offset.allocate(n_pc);
        GTE_CUDA_CHECK(cudaMemcpyAsync(axes.data, axes_host.data(), axes_host.size() * d, cudaMemcpyHostToDevice,
                                      stream));
        GTE_CUDA_CHECK(cudaMemcpyAsync(pc_offset.data, offset_host.data(), offset_host.size() * d,
                                      cudaMemcpyHostToDevice, stream));
        GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
    } else if (n_pc > 0) {
        const size_t room = pca_room;
        check_room(room, pca_bytes(16, 1), "PCA");
        const int64_t ring_slots = pca_blocks > 1 && pca_bytes(16, 2) <= room ? 2 : 1;
        const int64_t covariance_tile = 16 * most(genes_pad16 / 16, [&](int64_t t) {
            return pca_bytes(16 * t, ring_slots) <= room; });
        MultivariateBuffer<double> covariance(stream, int64_t(genes) * genes), sum(stream, genes), values(stream, genes);
        MultivariateBuffer<int64_t> selected(stream, pca_count);
        MultivariateBuffer<double> block(stream, ring_slots * pca_block * genes);
        MultivariateBuffer<double> ring_sums(stream, ring_slots * int64_t(genes));
        const int e_covariance = multivariate_scale_exponent(std::sqrt(double(steps - 1)));
        const int64_t block_pad = multivariate_round16(pca_block);
        MultivariateBuffer<int8_t> block_digits(stream, size_t(kMultivariateSlices) * genes_pad16 * block_pad);
        MultivariateBuffer<int32_t> covariance_sums(stream, size_t(covariance_tile) * kMultivariateSlices *
                                                            kMultivariateSlices * genes_pad16);
        GTE_CUDA_CHECK(cudaMemsetAsync(covariance.data, 0, size_t(genes) * genes * sizeof(double), stream));
        GTE_CUDA_CHECK(cudaMemsetAsync(sum.data, 0, size_t(genes) * sizeof(double), stream));
        GTE_CUDA_CHECK(cudaMemcpyAsync(selected.data, pca_rows.data(), size_t(pca_count) * sizeof(int64_t),
                                      cudaMemcpyHostToDevice, stream));
        int64_t unflushed = 0;
        auto flush = [&](int64_t last) {
            for (int64_t b = unflushed; b < last; ++b) {
                const int64_t count = std::min<int64_t>(pca_block, pca_count - b * pca_block);
                const int64_t rows_pad = multivariate_round16(count);
                multivariate_int8_block_digits<<<dim3(unsigned((genes_pad16 + 31) / 32), unsigned((rows_pad + 31) / 32)),
                                                 dim3(32, 8), 0, stream>>>(
                    block.data + (b % ring_slots) * pca_block * genes, count, rows_pad, genes, genes_pad16,
                    e_covariance, block_digits.data);
                GTE_CUDA_CHECK(cudaGetLastError());
                for (int64_t b0 = 0; b0 < genes; b0 += covariance_tile) {
                    const int64_t width = std::min<int64_t>(covariance_tile, genes - b0);
                    const int64_t width_pad = multivariate_round16(width);
                    multivariate_int8_covariance(blas->handle, block_digits.data, genes_pad16, rows_pad, b0,
                                                 width_pad, covariance_sums.data);
                    hte_covariance_exact<<<multivariate_grid(int64_t(genes) * width), kThreads, 0, stream>>>(
                        covariance_sums.data, genes, genes_pad16, int(b0), int(width), int(width_pad), e_covariance,
                        covariance.data);
                }
                GTE_CUDA_CHECK(cudaGetLastError());
            }
            for (int64_t first_block = unflushed; first_block < last; first_block += 65535) {
                const int count = int(std::min<int64_t>(65535, last - first_block));
                multivariate_sum_blocks<<<dim3(unsigned((genes + 127) / 128), unsigned(count)), 128, 0, stream>>>(
                    block.data, ring_sums.data, pca_count, pca_block, first_block, int(ring_slots), genes);
                multivariate_add_ring<<<multivariate_grid(genes), kThreads, 0, stream>>>(
                    ring_sums.data, sum.data, first_block, count, int(ring_slots), genes);
                GTE_CUDA_CHECK(cudaGetLastError());
            }
            unflushed = last;
        };
        int64_t at = 0;
        for_each_launch([&](int64_t first, int length, const double* normalized, const double*, const double*) {
            const int64_t end = std::lower_bound(pca_rows.begin() + at, pca_rows.end(),
                                                 (first + length) * steps) - pca_rows.begin();
            while (at < end) {
                const int64_t index = at / pca_block;
                if (index - unflushed >= ring_slots) flush(index);
                const int64_t block_first = index * pca_block;
                const int64_t block_end = std::min<int64_t>(block_first + pca_block, pca_count);
                const int64_t piece_end = std::min(block_end, end);
                multivariate_pca_gather<<<multivariate_grid((piece_end - at) * genes), kThreads, 0, stream>>>(
                    normalized, selected.data + at,
                    block.data + ((index % ring_slots) * pca_block + (at - block_first)) * genes,
                    int(piece_end - at), genes, first * steps);
                GTE_CUDA_CHECK(cudaGetLastError());
                at = piece_end;
            }
            flush(at == pca_count ? pca_blocks : at / pca_block);
        });
        multivariate_pca_center<<<multivariate_grid(int64_t(genes) * genes), kThreads, 0, stream>>>(
            covariance.data, sum.data, pca_count, genes);
        GTE_CUDA_CHECK(cudaGetLastError());
        axes.allocate(int64_t(n_pc) * genes);
        pc_offset.allocate(n_pc);
        // A covariance of exactly zero (sampled rows of constant series only) has no axes: the PC columns are zero
        // (dropped by every factorization), as on the CPU path; the eigensolver needs a nonzero matrix.
        MultivariateBuffer<int> nonzero(stream, 1);
        GTE_CUDA_CHECK(cudaMemsetAsync(nonzero.data, 0, sizeof(int), stream));
        hte_any_nonzero<<<multivariate_grid(int64_t(genes) * genes), kThreads, 0, stream>>>(
            covariance.data, int64_t(genes) * genes, nonzero.data);
        GTE_CUDA_CHECK(cudaGetLastError());
        int covariance_nonzero = 0;
        GTE_CUDA_CHECK(cudaMemcpyAsync(&covariance_nonzero, nonzero.data, sizeof(int), cudaMemcpyDeviceToHost, stream));
        GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (covariance_nonzero) {
            multivariate_symmetric_eigen(covariance.data, genes, n_pc, values.data, axes.data, stream);
            multivariate_pca_offset<<<n_pc, kThreads, 0, stream>>>(axes.data, sum.data, pc_offset.data, pca_count,
                                                                   genes);
        } else {
            GTE_CUDA_CHECK(cudaMemsetAsync(axes.data, 0, size_t(n_pc) * genes * sizeof(double), stream));
            GTE_CUDA_CHECK(cudaMemsetAsync(pc_offset.data, 0, size_t(n_pc) * sizeof(double), stream));
        }
        GTE_CUDA_CHECK(cudaGetLastError());
    }
    // The PC columns of the design as mGTE: exact integer products of the digits of the standardized values and of the
    // axes on int8 tensor cores (multivariate_int8_design_pcs), the orders added in float64 from the smallest up.
    MultivariateBuffer<int8_t> axis_digits(stream, n_pc > 0 ? size_t(kMultivariateSlices) * p_pad * projection_genes : 0);
    if (n_pc > 0) {
        multivariate_axis_digits<<<multivariate_grid(int64_t(p_pad) * projection_genes), kThreads, 0, stream>>>(
            axes.data, n_pc, p_pad, genes, projection_genes, e_projection_axes, axis_digits.data);
        GTE_CUDA_CHECK(cudaGetLastError());
    }
    // the design of `rows` lagged rows of a launch (sources, PCs and the constant)
    auto build_design = [&](const double* normalized, const double* activity, int64_t rows, double* design) {
        multivariate_design_sources<<<multivariate_grid(rows * k), kThreads, 0, stream>>>(
            normalized, activity, sources_d.data, design, rows, steps, usable, burn, genes, k, q);
        if (n_pc > 0) {
            multivariate_int8_design_pcs<<<dim3(unsigned((rows + projection_rows_block - 1) / projection_rows_block),
                                                unsigned((p_pad + projection_axes_block - 1) / projection_axes_block)),
                                           kProjectionThreads, projection_smem, stream>>>(
                normalized, axis_digits.data, pc_offset.data, design, rows, steps, usable, burn, genes,
                projection_genes, k, q, n_pc, p_pad, projection_rows_block, projection_axes_block, e_projection_rows,
                e_projection_axes);
        }
        hte_design_constant<<<multivariate_grid(rows), kThreads, 0, stream>>>(design, rows, q);
        GTE_CUDA_CHECK(cudaGetLastError());
    };

    // ------------------------------------------------------------------ bin cuts of the sources and targets
    // The quantile cuts of the pairwise histogram TE: the sources and the current targets over the level sample (rows
    // of the series), the change of the targets over the change sample (lagged rows). The columns of the three kinds
    // form one sequence; a selection of `column_block` columns at a time, each one pass that gathers the sampled values
    // of its columns (one pass for all columns when they fit).
    {
        const size_t room = stage_room();
        check_room(room, cut_bytes(1), "selection of the cuts");
        const int64_t kind_begin[4] = {0, k, k + (own_cuts_needed ? genes : 0),
                                       k + (own_cuts_needed ? genes : 0) + (change ? genes : 0)};
        const int64_t all_columns = kind_begin[3];
        column_block = most(all_columns, [&](int64_t w) { return cut_bytes(w) <= room; });
        MultivariateBuffer<double> sampled(stream, size_t(cut_rows) * column_block);
        double* const kind_cuts[3] = {source_cuts.data, own_cuts.data, future_cuts.data};
        for (int64_t c0 = 0; c0 < all_columns; c0 += column_block) {
            const int64_t c1 = std::min(all_columns, c0 + column_block);
            // kind 0: sources, 1: current targets, 2: change of the targets; the columns [lo, hi) of a kind in the block
            auto piece = [&](int kind, int64_t& lo, int64_t& hi) {
                lo = std::max(c0, kind_begin[kind]);
                hi = std::min(c1, kind_begin[kind + 1]);
                return lo < hi;
            };
            for_each_launch([&](int64_t first, int length, const double* normalized, const double* activity,
                                const double* change_series) {
                for (int kind = 0; kind < 3; ++kind) {
                    int64_t lo, hi, at, end;
                    if (!piece(kind, lo, hi)) continue;
                    if (kind == 2) sample_range(change_rows, first, length, at, end);
                    else sample_range(level_rows, first, length, at, end);
                    if (end == at) continue;
                    const bool filtered = kind == 0 && activity != nullptr;
                    hte_gather<<<multivariate_grid((end - at) * (hi - lo)), kThreads, 0, stream>>>(
                        filtered ? activity : kind == 2 ? change_series : normalized, first * steps,
                        (kind == 2 ? change_d.data : level_d.data) + at, end - at, at, cut_rows,
                        filtered ? k : genes, int(lo - kind_begin[kind]), int(hi - lo),
                        kind == 0 && !filtered ? sources_d.data : nullptr, 0, false,
                        sampled.data + (lo - c0) * cut_rows);
                    GTE_CUDA_CHECK(cudaGetLastError());
                }
            });
            for (int kind = 0; kind < 3; ++kind) {
                int64_t lo, hi;
                if (!piece(kind, lo, hi)) continue;
                hte_select_cuts<<<unsigned(hi - lo), kThreads, 0, stream>>>(
                    sampled.data + (lo - c0) * cut_rows, cut_rows, kind == 2 ? change_count : level_count, nb, nullptr,
                    1, kind_cuts[kind] + (lo - kind_begin[kind]) * (nb - 1));
                GTE_CUDA_CHECK(cudaGetLastError());
            }
        }
        if (!change)
            GTE_CUDA_CHECK(cudaMemcpyAsync(future_cuts.data, own_cuts.data, size_t(genes) * (nb - 1) * d,
                                          cudaMemcpyDeviceToDevice, stream));
    }

    // ------------------------------------------------------------------ regression products, targets by chunks
    // The products [design, current targets, future targets] x design are exact integer sums, so the blocks, tiles and
    // segments change no value. For each chunk of product_targets targets, one regression pass for each block of
    // product columns (the Gram matrix of the design with the first chunk), then the target blocks of the chunk. The
    // first pass also adds the target moments and gathers the design rows of the summary sample.
    MultivariateBuffer<double> products(stream), moment_sums(stream), summary_design(stream), design_work(stream);
    MultivariateBuffer<int> design_keep(stream);
    MultivariateBuffer<unsigned char> design_flags(stream);
    std::vector<int> design_keep_host;
    std::vector<unsigned char> design_flags_host;
    std::vector<double> design_original;        // the diagonal of the design factor
    // the exact integer sums of the products and of the target moments on the host (the zero test of the coefficients)
    std::vector<hte::Wide> products_exact, moments_exact;
    std::unique_ptr<hte::zero::ZeroTest> zero_test;
    if (summaries) {
        products_exact.resize(gram_size + 2 * size_t(product_targets) * q);
        moments_exact.resize(2 * size_t(genes));
        products.allocate(gram_size + 2 * size_t(product_targets) * q);
        design_work.allocate(size_t(hte::design_doubles(q)));
        design_keep.allocate(size_t(q));
        design_flags.allocate(size_t(k));
        moment_sums.allocate(3 * int64_t(genes));
        summary_design.allocate(size_t(m) * q);
        GTE_CUDA_CHECK(cudaMemsetAsync(moment_sums.data, 0, 3 * size_t(genes) * sizeof(double), stream));
    }
    const double z_bound = std::sqrt(double(steps - 1));
    // the bounds of the design columns (the scale exponents of the regression products), for the summary filter: the
    // standardized values (|z| <= sqrt(steps - 1)) and the PCs (a unit axis and its offset: 2 sqrt(genes) z_bound)
    const int e_z = hte::scale_exponent(z_bound), e_pc = hte::scale_exponent(2.0 * std::sqrt(double(genes)) * z_bound);
    // tests: the hook multivariate_hte_exact_all=1 takes the exact sums for every row (no filter)
    const char* exact_flag = tenex_hooks::get("multivariate_hte_exact_all");
    const bool exact_all = exact_flag != nullptr && exact_flag[0] == '1';
    // tests: the hook multivariate_hte_nonfinite=i treats the coefficients of source i as not finite in every target
    const char* nonfinite_flag = tenex_hooks::get("multivariate_hte_nonfinite");
    const int nonfinite_source = nonfinite_flag != nullptr && nonfinite_flag[0] != '\0' ? std::atoi(nonfinite_flag) : -1;
    // the first pass of a launch reads the filter values of the summary sample when the sample holds every lagged row
    // in order (tests: the hook multivariate_hte_sample_reuse=0 forms the chains in every pass)
    const char* reuse_flag = tenex_hooks::get("multivariate_hte_sample_reuse");
    bool reuse_sample = summaries && m == total_rows && !(reuse_flag != nullptr && reuse_flag[0] == '0');
    for (int64_t j = 0; reuse_sample && j < m; ++j) reuse_sample = summary_lagged[size_t(j)] == j;
    // the products of the chunk of targets [h0, h0 + chunk): columns [q, q + 2 chunk), with the Gram matrix [0, q)
    // when gram is set
    auto chunk_products = [&](int64_t h0, int chunk, bool gram) {
        const size_t room = stage_room();
        check_room(room, regression_bytes(group_cells, 16, 16, smallest_tile), "regression");
        const int64_t c_begin = gram ? 0 : q, c_end = int64_t(q) + 2 * chunk, columns = c_end - c_begin;
        // the segment rows of a whole launch first (the GEMMs), then the widest block of columns (the fewest passes),
        // then the design columns of a tile, then the rows again when the smallest block needs it
        const int64_t full_rows = std::min<int64_t>(kMultivariateSegmentRows, multivariate_round16(group_cells * usable));
        const int64_t smallest_width = std::min<int64_t>(16, columns);
        auto fits = [&](int64_t rows, int64_t width, int64_t tile) {
            return regression_bytes(group_cells, rows, width, tile) <= room; };
        int64_t segment_rows = full_rows, tile = q;
        if (!fits(segment_rows, smallest_width, tile)) {
            if (fits(16, smallest_width, tile)) {
                segment_rows = 16 * most(full_rows / 16, [&](int64_t r) { return fits(16 * r, smallest_width, tile); });
            } else {
                segment_rows = 16;
                tile = std::min<int64_t>(q, 16 * most((q + 15) / 16, [&](int64_t t) {
                    return fits(16, smallest_width, std::min<int64_t>(q, 16 * t)); }));
            }
        }
        int64_t width = most(columns, [&](int64_t w) { return fits(segment_rows, w, tile); });
        if (width < columns && width >= 16) width = width / 16 * 16;      // whole digit planes of 16
        product_columns = std::max(product_columns, width);
        MultivariateBuffer<double> design(stream, size_t(group_cells) * usable * q);
        MultivariateBuffer<double> moment_parts(stream, gram ? size_t(launch_chunks_of(group_cells)) * 3 * genes : 0);
        MultivariateBuffer<double> open_moments(stream, gram ? 6 * size_t(genes) : 0);
        MultivariateBuffer<int> int8_exponents(stream, size_t(c_end));
        const int64_t width_pad = multivariate_round16(width), tile_pad = multivariate_round16(tile);
        MultivariateBuffer<int8_t> design_digits(stream, size_t(kMultivariateSlices) * tile_pad * segment_rows);
        MultivariateBuffer<int8_t> column_digits(stream, size_t(kMultivariateSlices) * width_pad * segment_rows);
        MultivariateBuffer<int32_t> int8_sums(stream, size_t(kMultivariateSlices) * kMultivariateSlices * tile_pad *
                                                      width_pad);
        MultivariateBuffer<long long> int8_orders(stream, size_t(kMultivariateOrders) * q * width);
        MultivariateBuffer<hte::Wide> block_exact(stream, size_t(q) * width);
        MultivariateBuffer<hte::Wide> moment_exact_parts(stream, gram ? size_t(kHteMomentParts) * 2 * genes : 0);
        MultivariateBuffer<hte::Wide> moment_exact_totals(stream, gram ? 2 * size_t(genes) : 0);
        if (gram)
            GTE_CUDA_CHECK(cudaMemsetAsync(moment_exact_totals.data, 0, 2 * size_t(genes) * sizeof(hte::Wide), stream));
        std::vector<int> exponents(c_end, multivariate_scale_exponent(z_bound));
        for (int pc = 0; pc < n_pc; ++pc)
            exponents[k + pc] = multivariate_scale_exponent(2.0 * std::sqrt(double(genes)) * z_bound);
        exponents[q - 1] = multivariate_scale_exponent(1.0);
        GTE_CUDA_CHECK(cudaMemcpyAsync(int8_exponents.data, exponents.data(), c_end * sizeof(int),
                                      cudaMemcpyHostToDevice, stream));
        for (int64_t c0 = c_begin; c0 < c_end; c0 += width) {
            const int block = int(std::min<int64_t>(width, c_end - c0));
            const int64_t block_pad = multivariate_round16(block);
            const bool first_pass = gram && c0 == c_begin;
            GTE_CUDA_CHECK(cudaMemsetAsync(int8_orders.data, 0, size_t(kMultivariateOrders) * q * block *
                                           sizeof(long long), stream));
            int64_t summary_at = 0;
            int64_t launch = 0;
            for_each_launch([&](int64_t first, int length, const double* normalized, const double* activity,
                                const double*) {
                const int64_t rows = int64_t(length) * usable;
                const int64_t first_row = first * usable;
                const int in = launch % 2, out = 1 - in;
                ++launch;
                build_design(normalized, activity, rows, design.data);
                for (int64_t s0 = 0; s0 < rows; s0 += segment_rows) {
                    const int64_t count = std::min(segment_rows, rows - s0), rows_pad = multivariate_round16(count);
                    hte_int8_digits<<<dim3(unsigned((block_pad + 31) / 32), unsigned((rows_pad + 31) / 32)),
                                      dim3(32, 8), 0, stream>>>(
                        design.data, normalized, int8_exponents.data, column_digits.data, s0, count, int(c0), block,
                        int(block_pad), rows_pad, q, int(h0), chunk, genes, steps, usable, burn, tau);
                    for (int i0 = 0; i0 < q; i0 += int(tile)) {
                        const int cols = int(std::min<int64_t>(tile, q - i0));
                        const int64_t cols_pad = multivariate_round16(cols);
                        hte_int8_digits<<<dim3(unsigned((cols_pad + 31) / 32), unsigned((rows_pad + 31) / 32)),
                                          dim3(32, 8), 0, stream>>>(
                            design.data, normalized, int8_exponents.data, design_digits.data, s0, count, i0, cols,
                            int(cols_pad), rows_pad, q, int(h0), chunk, genes, steps, usable, burn, tau);
                        GTE_CUDA_CHECK(cudaGetLastError());
                        const int32_t alpha = 1, beta = 0;
                        const int64_t mm = int64_t(kMultivariateSlices) * cols_pad;
                        const int64_t nn = int64_t(kMultivariateSlices) * block_pad;
                        blas_check(cublasGemmEx(blas->handle, CUBLAS_OP_T, CUBLAS_OP_N, int(mm), int(nn), int(rows_pad),
                            &alpha, design_digits.data, CUDA_R_8I, int(rows_pad), column_digits.data, CUDA_R_8I,
                            int(rows_pad), &beta, int8_sums.data, CUDA_R_32I, int(mm), CUBLAS_COMPUTE_32I,
                            CUBLAS_GEMM_DEFAULT), "cublasGemmEx (int8)");
                        hte_int8_accumulate<<<multivariate_grid(int64_t(kMultivariateOrders) * cols * block), kThreads,
                                              0, stream>>>(int8_sums.data, int8_orders.data, q, i0, cols, int(cols_pad),
                                                           block, int(block_pad));
                        GTE_CUDA_CHECK(cudaGetLastError());
                    }
                }
                if (!first_pass) return;
                const int64_t first_chunk = first_row / chunk_rows, last_chunk = (first_row + rows - 1) / chunk_rows;
                const int64_t launch_chunks = last_chunk - first_chunk + 1;
                const bool last_open = std::min((last_chunk + 1) * chunk_rows, total_rows) > first_row + rows;
                const dim3 moment_grid(unsigned((genes + 127) / 128), unsigned(launch_chunks));
                multivariate_moments<double><<<moment_grid, 128, 0, stream>>>(
                    normalized, moment_parts.data, open_moments.data + in * 3 * int64_t(genes),
                    open_moments.data + out * 3 * int64_t(genes), first_row, rows, total_rows, first_chunk,
                    chunk_rows, genes, steps, usable, burn, tau);
                multivariate_add_chunks<<<multivariate_grid(3 * int64_t(genes)), kThreads, 0, stream>>>(
                    moment_parts.data, moment_sums.data, int(launch_chunks - (last_open ? 1 : 0)), 3 * int64_t(genes));
                {
                    const int64_t parts = std::max<int64_t>(1, std::min<int64_t>(kHteMomentParts, (rows + 255) / 256));
                    const int64_t part_rows = (rows + parts - 1) / parts;
                    hte_moments_exact<<<dim3(unsigned((genes + 127) / 128), unsigned(parts)), 128, 0, stream>>>(
                        normalized, rows, genes, steps, usable, burn, tau, exponents[q], part_rows,
                        moment_exact_parts.data);
                    hte_add_wides<<<multivariate_grid(2 * int64_t(genes)), kThreads, 0, stream>>>(
                        moment_exact_parts.data, int(parts), 2 * int64_t(genes), moment_exact_totals.data);
                }
                // the design rows of the summary sample in this launch
                const int64_t end = std::lower_bound(summary_lagged.begin() + summary_at, summary_lagged.end(),
                                                     first_row + rows) - summary_lagged.begin();
                if (end > summary_at)
                    hte_gather_design<<<multivariate_grid((end - summary_at) * q), kThreads, 0, stream>>>(
                        design.data, summary_lagged_d.data + summary_at, end - summary_at, first_row, summary_at, q,
                        summary_design.data);
                summary_at = end;
                GTE_CUDA_CHECK(cudaGetLastError());
            });
            hte_products_exact<<<multivariate_grid(int64_t(q) * block), kThreads, 0, stream>>>(
                int8_orders.data, int8_exponents.data, products.data, q, int(c0), block, block_exact.data);
            GTE_CUDA_CHECK(cudaGetLastError());
            GTE_CUDA_CHECK(cudaMemcpyAsync(products_exact.data() + c0 * q, block_exact.data,
                                          size_t(q) * block * sizeof(hte::Wide), cudaMemcpyDeviceToHost, stream));
        }
        if (gram)
            GTE_CUDA_CHECK(cudaMemcpyAsync(moments_exact.data(), moment_exact_totals.data,
                                          2 * size_t(genes) * sizeof(hte::Wide), cudaMemcpyDeviceToHost, stream));
        GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
    };

    // ------------------------------------------------------------------ the targets, chunk by chunk, block by block
    for (int64_t h0 = target_begin; h0 < target_end; h0 += product_targets) {
        const int chunk = int(std::min<int64_t>(product_targets, target_end - h0));
        if (summaries) chunk_products(h0, chunk, h0 == target_begin);
        if (summaries && h0 == target_begin) {
            // the design factored once for the call
            MultivariateBuffer<double> scratch(stream, 3 * size_t(q));
            hte_design_factor<<<1, kSolveThreads, 0, stream>>>(products.data, q, 1.0 / double(total_rows),
                                                               design_work.data, design_keep.data);
            GTE_CUDA_CHECK(cudaGetLastError());
            design_keep_host.resize(size_t(q));
            design_original.resize(size_t(q));
            GTE_CUDA_CHECK(cudaMemcpyAsync(design_keep_host.data(), design_keep.data, size_t(q) * sizeof(int),
                                          cudaMemcpyDeviceToHost, stream));
            GTE_CUDA_CHECK(cudaMemcpyAsync(design_original.data(), design_work.data + size_t(q) * q, size_t(q) * d,
                                          cudaMemcpyDeviceToHost, stream));
            GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
            zero_test.reset(new hte::zero::ZeroTest(q, k, products_exact.data(), design_keep_host.data()));
            // the relations of the dropped columns that the exact Gram matrix shows exact, then the flags
            std::vector<unsigned char> exact(size_t(q) + k);
            zero_test->design_exact(design_keep_host.data(), design_original.data(), exact.data());
            MultivariateBuffer<unsigned char> exact_d(stream, exact.size());
            GTE_CUDA_CHECK(cudaMemcpyAsync(exact_d.data, exact.data(), exact.size(), cudaMemcpyHostToDevice, stream));
            hte_design_flags<<<1, 1, 0, stream>>>(products.data, design_work.data, design_keep.data, q, k,
                                                  1.0 / double(total_rows), design_flags.data, scratch.data,
                                                  exact_d.data);
            GTE_CUDA_CHECK(cudaGetLastError());
            design_flags_host.resize(size_t(k));
            GTE_CUDA_CHECK(cudaMemcpyAsync(design_flags_host.data(), design_flags.data, size_t(k),
                                          cudaMemcpyDeviceToHost, stream));
            GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        const size_t room = stage_room();
        check_room(room, target_bytes(1, 1, group_cells), "count pass");
        // all sources and the most targets when one target with all sources fits, else one target and the most sources
        // (whole tiles of 32 sources when more than one tile fits)
        int64_t tb_max = 1, tile_max = k;
        if (target_bytes(1, k, group_cells) <= room) {
            tb_max = most(std::min<int64_t>(target_granule, chunk), [&](int64_t t) {
                return target_bytes(t, k, group_cells) <= room; });
        } else {
            tile_max = most(k, [&](int64_t s) { return target_bytes(1, s, group_cells) <= room; });
            if (tile_max >= kHteTileSources) tile_max = tile_max / kHteTileSources * kHteTileSources;
        }
        target_block = std::max(target_block, tb_max);
        source_block = std::max(source_block, tile_max);
        MultivariateBuffer<double> work(stream), beta(stream), coefficients(stream), summary_v(stream),
            sample_values(stream), summary_cuts(stream), now_sample(stream), bounds(stream);
        MultivariateBuffer<uint64_t> thresholds(stream), exact_thresholds(stream);
        MultivariateBuffer<unsigned char> cut_state(stream), cut_needs(stream), cut_only(stream);
        std::vector<unsigned char> state_host, needs_host, only_host;
        MultivariateBuffer<int> keep(stream), slot_of(stream), own_of(stream), keep_t(stream);
        MultivariateBuffer<double> own_factors(stream), own_x(stream);
        MultivariateBuffer<unsigned char> slot_flags(stream);
        std::vector<int> slot_host, own_host;
        MultivariateBuffer<unsigned char> flags(stream), tile_flags(stream);
        std::vector<int> keep_host;
        std::vector<unsigned char> flags_host;
        std::vector<double> beta_host, vals_host;          // the float solve, the supports of a tile
        std::vector<int> count_host, cols_host;
        MultivariateBuffer<int> support_count(stream), support_cols(stream);
        MultivariateBuffer<double> support_vals(stream);
        if (summaries) {
            work.allocate(size_t(tb_max) * hte::target_doubles(q));
            slot_of.allocate(size_t(tb_max));
            own_of.allocate(size_t(tb_max));
            keep_t.allocate(size_t(tb_max) * q);
            own_factors.allocate(size_t(std::min<int64_t>(tb_max, k)) * hte::design_doubles(q));
            own_x.allocate(size_t(std::min<int64_t>(tb_max, k)) * 3 * q);
            slot_flags.allocate(size_t(std::min<int64_t>(tb_max, k)) * k);
            slot_host.resize(size_t(tb_max));
            own_host.resize(size_t(tb_max));
            keep.allocate(size_t(tb_max) * p);
            beta.allocate(size_t(tb_max) * p);
            flags.allocate(size_t(tb_max) * k);
            coefficients.allocate(size_t(tb_max) * p * tile_max);
            summary_v.allocate(size_t(tb_max) * p * tile_max);
            bounds.allocate(size_t(tb_max) * tile_max * 2);
            thresholds.allocate(size_t(tb_max) * tile_max * 4 * (nb - 1));
            exact_thresholds.allocate(size_t(tb_max) * tile_max * 4 * (nb - 1));
            cut_state.allocate(size_t(tb_max) * tile_max);
            cut_needs.allocate(size_t(tb_max) * tile_max);
            cut_only.allocate(size_t(tb_max) * tile_max);
            state_host.resize(size_t(tb_max) * tile_max);
            needs_host.resize(size_t(tb_max) * tile_max);
            only_host.resize(size_t(tb_max) * tile_max);
            tile_flags.allocate(size_t(tb_max) * tile_max);
            sample_values.allocate(size_t(tb_max) * tile_max * 2 * m);
            summary_cuts.allocate(size_t(tb_max) * tile_max * 2 * (nb - 1));
            now_sample.allocate(size_t(tb_max) * m);
            keep_host.resize(size_t(tb_max) * p);
            flags_host.resize(size_t(tb_max) * k);
            beta_host.resize(size_t(tb_max) * p);
            support_count.allocate(size_t(tb_max) * tile_max);
            support_cols.allocate(size_t(tb_max) * tile_max * hte::zero::kMostSupport);
            support_vals.allocate(size_t(tb_max) * tile_max * hte::zero::kMostSupport);
            count_host.resize(size_t(tb_max) * tile_max);
            cols_host.resize(size_t(tb_max) * tile_max * hte::zero::kMostSupport);
            vals_host.resize(size_t(tb_max) * tile_max * hte::zero::kMostSupport);
        }
        MultivariateBuffer<unsigned long long> pair_counts(stream, size_t(tb_max) * tile_max * states);
        MultivariateBuffer<double> design(stream, size_t(group_cells) * usable * q);
        // the count table of a block in dynamic shared memory (above 48 KB with the static tiles: the opt-in size)
        const size_t table_bytes = size_t(kHteTileSources) * states * sizeof(unsigned int);
        const size_t static_bytes = sizeof(double) * (8 * kHteRowGroups * (kHteChunk + 2) +
                                                      kHteChunk * (kHteTileSources + 2)) + 6 * 3 * sizeof(uint64_t);
        if (table_bytes + static_bytes > (size_t(48) << 10)) {
            GTE_CUDA_CHECK(cudaFuncSetAttribute(hte_count_exact<false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                int(table_bytes)));
            GTE_CUDA_CHECK(cudaFuncSetAttribute(hte_count_exact<true>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, int(table_bytes)));
            GTE_CUDA_CHECK(cudaFuncSetAttribute(hte_count<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                int(table_bytes)));
        }
        for (int64_t g0 = h0; g0 < h0 + chunk; g0 += tb_max) {
            const int tb = int(std::min<int64_t>(tb_max, h0 + chunk - g0));
            if (summaries) {
                // the current target values of the summary sample (column-major: target, sampled row), the first
                // column of the conditioning rows
                for_each_launch([&](int64_t first, int length, const double* normalized, const double*,
                                    const double*) {
                    int64_t at, end;
                    sample_range(summary_rows, first, length, at, end);
                    if (end == at) return;
                    hte_gather<<<multivariate_grid((end - at) * tb), kThreads, 0, stream>>>(
                        normalized, first * steps, summary_d.data + at, end - at, at, m, genes, int(g0), tb, nullptr,
                        0, false, now_sample.data);
                    GTE_CUDA_CHECK(cudaGetLastError());
                });
                // the targets that are TFs take a factor without their own column (slots in order): their own factor
                // when a relation runs through the own column under a half-life, else the removal of a kept column
                int slots = 0;
                for (int b = 0; b < tb; ++b) {
                    const int self = source_of_gene[g0 + b];
                    own_host[b] = self >= 0 && hte::own_factor_needed(half_life > 0.0, design_flags_host[self],
                                                                     design_keep_host[self], design_original[self])
                                      ? 1 : 0;
                    slot_host[b] = self >= 0 && (design_keep_host[self] || own_host[b]) ? slots++ : -1;
                }
                GTE_CUDA_CHECK(cudaMemcpyAsync(slot_of.data, slot_host.data(), size_t(tb) * sizeof(int),
                                              cudaMemcpyHostToDevice, stream));
                GTE_CUDA_CHECK(cudaMemcpyAsync(own_of.data, own_host.data(), size_t(tb) * sizeof(int),
                                              cudaMemcpyHostToDevice, stream));
                hte_solve<<<unsigned(tb), kSolveThreads, 0, stream>>>(
                    products.data + gram_size, moment_sums.data, source_of_gene_d.data, int(h0), chunk, k, q,
                    1.0 / double(total_rows), int(g0), design_work.data, design_keep.data, design_flags.data,
                    slot_of.data, own_of.data, products.data, own_factors.data, own_x.data, slot_flags.data,
                    keep_t.data, work.data, keep.data, beta.data,
                    flags.data);
                GTE_CUDA_CHECK(cudaGetLastError());
                // the exact zeros of the coefficients of every scored pair of the block, on the host
                GTE_CUDA_CHECK(cudaMemcpyAsync(keep_host.data(), keep.data, size_t(tb) * p * sizeof(int),
                                              cudaMemcpyDeviceToHost, stream));
                GTE_CUDA_CHECK(cudaMemcpyAsync(flags_host.data(), flags.data, size_t(tb) * k, cudaMemcpyDeviceToHost,
                                              stream));
                GTE_CUDA_CHECK(cudaMemcpyAsync(beta_host.data(), beta.data, size_t(tb) * p * d, cudaMemcpyDeviceToHost,
                                              stream));
                GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
                // a y_g(t) that the design determines: the exact flags when its relation is exact (the float
                // coefficients of the relation and the flags it starts from to the host, the flags back)
                std::vector<double> theta(static_cast<size_t>(q));
                std::vector<unsigned char> base(static_cast<size_t>(k));
                std::vector<int> keep_row(static_cast<size_t>(q));
                for (int b = 0; b < tb; ++b) {
                    const int64_t g = g0 + b;
                    const hte::Wide& yy = moments_exact[2 * size_t(g)];
                    if (keep_host[size_t(b) * p] || !(yy.w[0] | yy.w[1] | yy.w[2])) continue;
                    GTE_CUDA_CHECK(cudaMemcpyAsync(theta.data(), work.data + int64_t(b) * hte::target_doubles(q) + q,
                                                  size_t(q) * d, cudaMemcpyDeviceToHost, stream));
                    if (slot_host[b] >= 0 && own_host[b])
                        GTE_CUDA_CHECK(cudaMemcpyAsync(base.data(), slot_flags.data + int64_t(slot_host[b]) * k,
                                                      size_t(k), cudaMemcpyDeviceToHost, stream));
                    else
                        std::copy(design_flags_host.begin(), design_flags_host.end(), base.begin());
                    GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
                    for (int c = 0; c < q; ++c) keep_row[c] = keep_host[size_t(b) * p + 1 + c];
                    const hte::zero::Target target{products_exact.data(),
                                                   products_exact.data() + gram_size + (g - h0) * q,
                                                   products_exact.data() + gram_size + (chunk + g - h0) * q,
                                                   moments_exact.data() + 2 * g};
                    if (zero_test->target_exact(target, keep_row.data(), theta.data(), base.data(),
                                                source_of_gene[g], flags_host.data() + size_t(b) * k))
                        GTE_CUDA_CHECK(cudaMemcpyAsync(flags.data + int64_t(b) * k, flags_host.data() + size_t(b) * k,
                                                      size_t(k), cudaMemcpyHostToDevice, stream));
                }
            }
            // the sources tile by tile: the coefficients and the cuts of the summaries of the tile, then one count pass
            for (int64_t s0 = 0; s0 < k; s0 += tile_max) {
                const int count = int(std::min<int64_t>(tile_max, k - s0));
                const HteTileShape shape = hte_tile_shape(count, summaries ? 1 : 0);
                const unsigned source_tiles = unsigned(shape.tiles);
                if (summaries) {
                    hte_columns<<<unsigned(tb), kSolveThreads, 0, stream>>>(
                        design_work.data, slot_of.data, own_factors.data, work.data, keep.data, beta.data, flags.data,
                        k, q, int(s0), count, change, coefficients.data, summary_v.data, tile_flags.data);
                    GTE_CUDA_CHECK(cudaGetLastError());
                    // the exact zeros and exact short dyadic values of the coefficients (histogram_te::zero): the
                    // supports of the xhat coefficients on the device, the decisions on the host, applied on the device
                    const int64_t pairs = int64_t(tb) * count;
                    hte_supports<<<multivariate_grid(pairs), kThreads, 0, stream>>>(
                        coefficients.data, keep.data, tile_flags.data, q, int(s0), count, tb, support_count.data,
                        support_cols.data, support_vals.data);
                    GTE_CUDA_CHECK(cudaGetLastError());
                    GTE_CUDA_CHECK(cudaMemcpyAsync(count_host.data(), support_count.data, size_t(pairs) * sizeof(int),
                                                  cudaMemcpyDeviceToHost, stream));
                    GTE_CUDA_CHECK(cudaMemcpyAsync(cols_host.data(), support_cols.data,
                                                  size_t(pairs) * hte::zero::kMostSupport * sizeof(int),
                                                  cudaMemcpyDeviceToHost, stream));
                    GTE_CUDA_CHECK(cudaMemcpyAsync(vals_host.data(), support_vals.data,
                                                  size_t(pairs) * hte::zero::kMostSupport * d, cudaMemcpyDeviceToHost,
                                                  stream));
                    GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
                    std::vector<hte::zero::Decision> decisions(static_cast<size_t>(pairs));
                    hte::parallel_for(0, tb, 1, [&](int64_t b0, int64_t b1) {
                        std::vector<hte::zero::SourceSupport> supports(count);
                        for (int64_t b = b0; b < b1; ++b) {
                            for (int l = 0; l < count; ++l) {
                                const int64_t e = b * count + l;
                                hte::zero::SourceSupport& one = supports[l];
                                one.large = count_host[e] < 0;
                                one.cols.assign(cols_host.begin() + e * hte::zero::kMostSupport,
                                                cols_host.begin() + e * hte::zero::kMostSupport +
                                                    std::max(0, count_host[e]));
                                one.vals.assign(vals_host.begin() + e * hte::zero::kMostSupport,
                                                vals_host.begin() + e * hte::zero::kMostSupport +
                                                    std::max(0, count_host[e]));
                            }
                            const int64_t g = g0 + b;
                            const hte::zero::Target target{products_exact.data(),
                                                           products_exact.data() + gram_size + (g - h0) * q,
                                                           products_exact.data() + gram_size + (chunk + g - h0) * q,
                                                           moments_exact.data() + 2 * g};
                            zero_test->decide(target, keep_host.data() + b * p, flags_host.data() + b * k, change,
                                              int(s0), count, beta_host.data() + b * p, supports.data(),
                                              decisions.data() + b * count);
                        }
                    });
                    // the pairs with a decision, their columns, values and masks, to the device (at most
                    // kMostListed columns and two masks of p bits for each pair: planned with the count pass)
                    std::vector<int64_t> pair_list, offset_u, offset_v, mask_u, mask_v;
                    std::vector<int> count_u, count_v, cols_list;
                    std::vector<unsigned char> exact_list;
                    std::vector<double> vals_list;
                    std::vector<uint8_t> mask_list;
                    for (int64_t e = 0; e < pairs; ++e) {
                        const hte::zero::Decision& one = decisions[size_t(e)];
                        if (!one.u_exact && !one.v_exact && one.u_cols.empty() && one.v_cols.empty() &&
                            one.u_zero.empty() && one.v_zero.empty())
                            continue;
                        pair_list.push_back(e);
                        exact_list.push_back(static_cast<unsigned char>((one.u_exact ? 1 : 0) | (one.v_exact ? 2 : 0)));
                        offset_u.push_back(int64_t(cols_list.size()));
                        count_u.push_back(int(one.u_cols.size()));
                        cols_list.insert(cols_list.end(), one.u_cols.begin(), one.u_cols.end());
                        vals_list.insert(vals_list.end(), one.u_vals.begin(), one.u_vals.end());
                        offset_v.push_back(int64_t(cols_list.size()));
                        count_v.push_back(int(one.v_cols.size()));
                        cols_list.insert(cols_list.end(), one.v_cols.begin(), one.v_cols.end());
                        vals_list.insert(vals_list.end(), one.v_vals.begin(), one.v_vals.end());
                        for (int side = 0; side < 2; ++side) {
                            const std::vector<uint8_t>& mask = side == 0 ? one.u_zero : one.v_zero;
                            (side == 0 ? mask_u : mask_v).push_back(mask.empty() ? -1 : int64_t(mask_list.size()));
                            mask_list.insert(mask_list.end(), mask.begin(), mask.end());
                        }
                    }
                    if (!pair_list.empty()) {
                        const size_t records = pair_list.size();
                        MultivariateBuffer<int64_t> pair_d(stream, records), offset_u_d(stream, records),
                            offset_v_d(stream, records), mask_u_d(stream, records), mask_v_d(stream, records);
                        MultivariateBuffer<int> count_u_d(stream, records), count_v_d(stream, records),
                            cols_d(stream, std::max<size_t>(1, cols_list.size()));
                        MultivariateBuffer<unsigned char> exact_d(stream, records);
                        MultivariateBuffer<double> vals_d(stream, std::max<size_t>(1, vals_list.size()));
                        MultivariateBuffer<uint8_t> masks_d(stream, std::max<size_t>(1, mask_list.size()));
                        auto up = [&](void* to, const void* from, size_t bytes) {
                            if (bytes) GTE_CUDA_CHECK(cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, stream));
                        };
                        up(pair_d.data, pair_list.data(), records * 8);
                        up(offset_u_d.data, offset_u.data(), records * 8);
                        up(offset_v_d.data, offset_v.data(), records * 8);
                        up(mask_u_d.data, mask_u.data(), records * 8);
                        up(mask_v_d.data, mask_v.data(), records * 8);
                        up(count_u_d.data, count_u.data(), records * sizeof(int));
                        up(count_v_d.data, count_v.data(), records * sizeof(int));
                        up(exact_d.data, exact_list.data(), records);
                        up(cols_d.data, cols_list.data(), cols_list.size() * sizeof(int));
                        up(vals_d.data, vals_list.data(), vals_list.size() * d);
                        up(masks_d.data, mask_list.data(), mask_list.size());
                        hte_apply_decisions<<<unsigned(records), 128, 0, stream>>>(
                            pair_d.data, exact_d.data, offset_u_d.data, count_u_d.data, offset_v_d.data, count_v_d.data,
                            mask_u_d.data, mask_v_d.data, cols_d.data, vals_d.data, masks_d.data, keep.data, q,
                            int(s0), count, coefficients.data, summary_v.data);
                        GTE_CUDA_CHECK(cudaGetLastError());
                        GTE_CUDA_CHECK(cudaStreamSynchronize(stream));     // (the host vectors leave scope)
                    }
                    // the error bounds of the filter (with the decided coefficients), the filter values of the sample
                    // rows, then the exact cuts and the thresholds of the filter
                    hte_bounds<<<multivariate_grid(int64_t(tb) * count), kThreads, 0, stream>>>(
                        coefficients.data, summary_v.data, beta.data, tile_flags.data, q, k, n_pc,
                        e_z, e_pc, int(s0), count, tb, change, nonfinite_source, bounds.data);
                    GTE_CUDA_CHECK(cudaGetLastError());
                    const HteRows sample{summary_design.data, now_sample.data, nullptr, nullptr, m, 1, 1, 1, m,
                                         int(g0)};
                    hte_count<true, true><<<dim3(unsigned((m + shape.block_rows - 1) / shape.block_rows),
                                                 unsigned(tb), source_tiles), 256, 0, stream>>>(
                        sample, q, coefficients.data, beta.data, nullptr, tile_flags.data, source_of_gene_d.data,
                        nullptr, source_cuts.data, future_cuts.data, own_cuts.data, int(g0), int(s0), count, nb,
                        change, false, nullptr, HteCutState{}, nullptr, sample_values.data);
                    GTE_CUDA_CHECK(cudaGetLastError());
                    // the intervals of the cuts from the filter values; the exact cuts of a pair only when a row of a
                    // count pass needs one (after that pass, then the rows that waited)
                    hte_cut_intervals<<<unsigned(int64_t(tb) * count * 2), 256, 0, stream>>>(
                        sample_values.data, m, nb, tile_flags.data, bounds.data, thresholds.data);
                    GTE_CUDA_CHECK(cudaGetLastError());
                    GTE_CUDA_CHECK(cudaMemsetAsync(cut_state.data, 0, size_t(tb) * count, stream));
                    GTE_CUDA_CHECK(cudaMemsetAsync(cut_needs.data, 0, size_t(tb) * count, stream));
                    std::fill(state_host.begin(), state_host.begin() + int64_t(tb) * count, 0);
                }
                GTE_CUDA_CHECK(cudaMemsetAsync(pair_counts.data, 0,
                                              size_t(tb) * count * states * sizeof(unsigned long long), stream));
                for_each_launch([&](int64_t first, int length, const double* normalized, const double* activity,
                                    const double* change_series) {
                    const int64_t rows = int64_t(length) * usable;
                    build_design(normalized, activity, rows, design.data);
                    const HteRows launch_rows{design.data, normalized + int64_t(burn) * genes,
                                              normalized + int64_t(burn + tau) * genes,
                                              change_series ? change_series + int64_t(burn) * genes : nullptr, rows,
                                              steps, usable, genes, 1, 0};
                    const dim3 grid(unsigned((rows + shape.block_rows - 1) / shape.block_rows), unsigned(tb),
                                    source_tiles);
                    if (summaries) {
                        auto count_pass = [&](const unsigned char* recount) {
                            const HteCutState cut_state_of_pass{exact_thresholds.data, cut_state.data,
                                                                cut_needs.data, recount, sample_values.data,
                                                                first * usable, m, exact_pool};
                            // the first pass reads the values of the sample when it holds every row; the recount
                            // forms the chains
                            auto kernel = reuse_sample && !recount ? hte_count_exact<true>
                                                                   : hte_count_exact<false>;
                            kernel<<<grid, 256, table_bytes, stream>>>(
                                launch_rows, q, coefficients.data, beta.data, thresholds.data, tile_flags.data,
                                source_of_gene_d.data, summary_cuts.data, source_cuts.data, future_cuts.data,
                                own_cuts.data, int(g0), int(s0), count, nb, change, exact_all, summary_v.data,
                                cut_state_of_pass, pair_counts.data, nullptr);
                            GTE_CUDA_CHECK(cudaGetLastError());
                        };
                        count_pass(nullptr);
                        // the pairs with rows that wait: their exact cuts, then those rows
                        const int64_t pairs = int64_t(tb) * count;
                        GTE_CUDA_CHECK(cudaMemcpyAsync(needs_host.data(), cut_needs.data, size_t(pairs),
                                                      cudaMemcpyDeviceToHost, stream));
                        GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
                        bool any = false;
                        for (int64_t e = 0; e < pairs; ++e) {
                            only_host[size_t(e)] = needs_host[size_t(e)] && !state_host[size_t(e)] ? 1 : 0;
                            any = any || only_host[size_t(e)];
                        }
                        if (any) {
                            GTE_CUDA_CHECK(cudaMemcpyAsync(cut_only.data, only_host.data(), size_t(pairs),
                                                          cudaMemcpyHostToDevice, stream));
                            hte_summary_cuts<<<unsigned(pairs * 2), 256, 0, stream>>>(
                                sample_values.data, m, nb, tile_flags.data, bounds.data, now_sample.data,
                                summary_design.data, coefficients.data, beta.data, q, int(s0), count, change,
                                summary_v.data, cut_only.data, summary_cuts.data, exact_thresholds.data, exact_pool);
                            GTE_CUDA_CHECK(cudaGetLastError());
                            count_pass(cut_only.data);
                            for (int64_t e = 0; e < pairs; ++e)
                                if (only_host[size_t(e)]) state_host[size_t(e)] = 1;
                            GTE_CUDA_CHECK(cudaMemcpyAsync(cut_state.data, state_host.data(), size_t(pairs),
                                                          cudaMemcpyHostToDevice, stream));
                            GTE_CUDA_CHECK(cudaMemsetAsync(cut_needs.data, 0, size_t(pairs), stream));
                            GTE_CUDA_CHECK(cudaStreamSynchronize(stream));     // (the host vectors are reused)
                        }
                    } else {
                        hte_count<false, false><<<grid, 256, table_bytes, stream>>>(
                            launch_rows, q, nullptr, nullptr, nullptr, nullptr, source_of_gene_d.data, nullptr,
                            source_cuts.data, future_cuts.data, own_cuts.data, int(g0), int(s0), count, nb, change,
                            false, nullptr, HteCutState{}, pair_counts.data, nullptr);
                        GTE_CUDA_CHECK(cudaGetLastError());
                    }
                });
                AT_DISPATCH_FLOATING_TYPES(te.scalar_type(), "multivariate histogram TE outputs", [&] {
                    hte_finish<<<multivariate_grid(int64_t(tb) * count), kThreads, 0, stream>>>(
                        pair_counts.data, summaries ? tile_flags.data : nullptr, source_of_gene_d.data + target_begin,
                        target_count, int(g0) - target_begin,
                        tb, int(s0), count, summaries ? nb * nb : nb, nb, te.data_ptr<scalar_t>());
                });
                GTE_CUDA_CHECK(cudaGetLastError());
            }
        }
    }
    int bad_counts = 0;
    GTE_CUDA_CHECK(cudaMemcpyAsync(&bad_counts, invalid.data, sizeof(bad_counts), cudaMemcpyDeviceToHost, stream));
    GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
    GTE_CUDA_CHECK(cudaStreamSynchronize(copier));
    // the series and launch buffers go back to the device, so that later work of the process (the kernels it loads
    // and its allocations) finds the memory free
    resident_series.release();
    resident_activity.release();
    resident_change.release();
    activity_scratch.release();
    activity_low.release();
    for (int s = 0; s < 2; ++s) {
        raw[s].release();
        launch_series[s].release();
        launch_activity[s].release();
        launch_change[s].release();
    }
    // the call returns once its result is complete, as the pairwise entries do
    GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
    c10::cuda::CUDACachingAllocator::emptyCache();
    TORCH_CHECK_VALUE(!(bad_counts & 1), "counts must be finite and nonnegative");
    TORCH_CHECK_VALUE(!(bad_counts & 2), "exponentially accumulated counts exceed float64 range");
    std::vector<int64_t> plan{group_cells, column_block, target_block, int64_t(smallest + local_bytes + setup_bytes),
                              int64_t(std::min<size_t>(device_room + setup_bytes, INT64_MAX)), int64_t(resident),
                              int64_t(slots),
                              restarts, product_columns, summaries ? product_targets : 0, source_block, passes,
                              int64_t(host_cache.data == nullptr ? 0 : host_cache.pinned ? 1 : 2), 0,
                              int64_t(pca_on_host), int64_t(local_bytes)};
    if (blas.has_value()) blas->keep();
    return {te, plan};
}

// Whether an attempt failed because the device memory it planned with was taken (by other processes): an allocation
// of the PyTorch cache, of CUDA or of cuBLAS that failed, or a stage whose smallest batch no longer fits.
inline bool hte_memory_taken(const c10::Error& error) {
    if (dynamic_cast<const c10::OutOfMemoryError*>(&error) != nullptr) return true;
    const std::string text = error.what_without_backtrace();
    return text.find("other processes took memory during the call") != std::string::npos ||
           text.find("out of memory") != std::string::npos || text.find("cuBLAS error 3 in") != std::string::npos;
}

// The multivariate histogram TE (see multivariate_histogram_attempt). When other processes take the device memory of
// an attempt while it runs, the call starts again with a smaller plan: at most the free memory then and less than the
// memory that the failed plan counted on, so every attempt has a smaller plan than the one before and the attempts end.
// The scores do not depend on the plan. Only a call whose smallest plan no longer fits raises a ValueError. The plan
// counts these restarts.
std::tuple<torch::Tensor, std::vector<int64_t>> multivariate_histogram(
        const torch::Tensor& counts, const std::vector<int>& sources, int tau, int burn, double half_life, int n_pc,
        const torch::Tensor& pca_rows_tensor, const torch::Tensor& level_rows_tensor,
        const torch::Tensor& change_rows_tensor, const torch::Tensor& summary_rows_tensor, int nb, bool change,
        bool summaries, bool output_float64, int device_index, int batch_cells, int batch_targets, int64_t host_pool,
        int target_begin, int target_end) {
    hte::use_shared_host_pool(host_pool);
    HteAttempts attempts;
    size_t limit = (std::numeric_limits<size_t>::max)();
    for (int64_t restarts = 0;; ++restarts) {
        attempts.planned = 0;
        try {
            return multivariate_histogram_attempt(counts, sources, tau, burn, half_life, n_pc, pca_rows_tensor,
                                                  level_rows_tensor, change_rows_tensor, summary_rows_tensor, nb, change,
                                                  summaries, output_float64, device_index, batch_cells, batch_targets,
                                                  limit, restarts, attempts, target_begin, target_end);
        } catch (const c10::Error& error) {
            if (!hte_memory_taken(error)) throw;
            (void)cudaGetLastError();             // an allocation error does not stay on the device
            c10::cuda::CUDACachingAllocator::emptyCache();
            // the device cannot take even the parts before the plan (the kernels, the cuBLAS handle, the local memory
            // of the kernels), or its smallest plan failed: the caller runs the call on the host (plan -1, the smallest
            // need with the setup, the free memory when the attempt started, the state of the need: bit 0 when a new
            // cuBLAS handle of a size not known yet comes on top of it, bit 1 when the parts fitted but cublasCreate
            // did not, bit 2 when the need holds the bound of the rest of the setup (at most), and the new handle
            // within the need when its size is known; multivariate_need_known stands in for
            // the setup the attempt could not measure). The handle that the attempt made is given back.
            if (attempts.planned == 0 || attempts.planned <= attempts.smallest) {
                const size_t local = attempts.setup_measured ? attempts.smallest - attempts.needed : 0;
                MultivariateNeed need;
                if (attempts.setup_measured) {
                    need.bytes = attempts.needed + local + attempts.setup;
                    need.image = attempts.setup_image;   // (named on its own, as before the handle)
                } else need = multivariate_need_known(device_index, attempts.kind, attempts.needed, attempts.cached,
                                                    attempts.warm, attempts.kind == 1, attempts.handle_failed,
                                                    attempts.untouched, attempts.image);
                return {torch::empty({0}, torch::TensorOptions().dtype(torch::kFloat64)),
                        std::vector<int64_t>{-1, int64_t(std::min<size_t>(need.bytes, INT64_MAX)),
                                             int64_t(std::min<size_t>(attempts.available, INT64_MAX)),
                                             int64_t(need.exact ? 0 : 1) | int64_t(need.handle_failed ? 2 : 0) |
                                                 int64_t(need.bound ? 4 : 0),
                                             int64_t(std::min<size_t>(need.handle, INT64_MAX)),
                                             int64_t(std::min<size_t>(need.image, INT64_MAX))}};
            }
            // the next plan takes half of the memory above the smallest plan that the failed plan counted on, so a
            // call restarts at most about log2 of that span in pages before it reaches the smallest plan
            limit = attempts.smallest + (attempts.planned - attempts.smallest) / 2;
        }
    }
}

// tests: the stack of each thread of the context of a device (cudaLimitStackSize), set to `value` first when it is
// positive (setting it gives back the local memory of a larger stack)
int64_t multivariate_histogram_stack(int64_t device_index, int64_t value) {
    const c10::cuda::CUDAGuard guard(c10::Device(c10::kCUDA, c10::DeviceIndex(device_index)));
    if (value > 0) GTE_CUDA_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, size_t(value)));
    size_t stack = 0;
    GTE_CUDA_CHECK(cudaDeviceGetLimit(&stack, cudaLimitStackSize));
    return int64_t(stack);
}

// tests: the exact summaries of rows on the device (own: n, rows: n x q; u, v, decided (uint8) and beta: p = q + 1), as
// (xhat, yhat) for each row
torch::Tensor multivariate_histogram_exact_summaries(const torch::Tensor& own, const torch::Tensor& rows,
                                                     const torch::Tensor& u, const torch::Tensor& v,
                                                     const torch::Tensor& decided, const torch::Tensor& beta,
                                                     int64_t at, bool change, int64_t pool_slots) {
    TORCH_CHECK(own.is_cuda() && rows.is_cuda() && u.is_cuda() && v.is_cuda() && decided.is_cuda() && beta.is_cuda(),
                "CUDA tensors expected");
    const c10::cuda::CUDAGuard guard(own.device());
    auto own_c = own.contiguous().to(torch::kFloat64), rows_c = rows.contiguous().to(torch::kFloat64);
    auto u_c = u.contiguous().to(torch::kFloat64), beta_c = beta.contiguous().to(torch::kFloat64);
    // the coefficients of v that are not decided as NaN
    auto v_c = torch::where(decided.to(torch::kBool), v.to(torch::kFloat64),
                            torch::full_like(v, NAN, v.options().dtype(torch::kFloat64))).contiguous();
    const int64_t n = own_c.numel();
    const int q = int(rows_c.size(1)), p = q + 1;
    TORCH_CHECK(u_c.numel() == p && v_c.numel() == p && decided.numel() == p && beta_c.numel() == p && at > 0 &&
                at < p, "invalid sizes");
    auto flags = torch::zeros({1}, own_c.options().dtype(torch::kUInt8));
    // one target and one source (s0 = at - 1, count 1): yhat at [j], xhat at [n + j]
    auto values = torch::empty({2 * n}, own_c.options());
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(own.get_device()).stream();
    // the pool of the wide sums, with slots as in a call (pool_slots > 0: that many, to test their sharing)
    const int64_t slots = pool_slots > 0 ? pool_slots : hte_exact_pool_slots(own.get_device());
    auto pool_memory = torch::zeros({int64_t(hte_exact_pool_bytes(slots))}, own_c.options().dtype(torch::kUInt8));
    auto* pool_base = pool_memory.data_ptr<unsigned char>();
    const HteExactPool pool{reinterpret_cast<unsigned int*>(pool_base + slots * 2 * sizeof(hte::ExactAcc)),
                            reinterpret_cast<hte::ExactAcc*>(pool_base), int(slots)};
    hte_sample_exact<<<multivariate_grid(n), 128, 0, stream>>>(
        own_c.data_ptr<double>(), rows_c.data_ptr<double>(), u_c.data_ptr<double>(), v_c.data_ptr<double>(),
        beta_c.data_ptr<double>(), flags.data_ptr<unsigned char>(), n, q, int(at) - 1, 1, 1, change,
        values.data_ptr<double>(), pool);
    GTE_CUDA_CHECK(cudaGetLastError());
    auto out = torch::empty({n, 2}, own_c.options());
    out.select(1, 0).copy_(values.narrow(0, n, n));
    out.select(1, 1).copy_(values.narrow(0, 0, n));
    return out;
}
