/* Device-resident CUDA replay of SciPy 1.18.1 Arnaud eigsh (mode 1, 'LM')
 * and of the Scanpy 1.12.4 DPT post-processing.
 *
 * Every floating-point intermediate (Krylov basis, residual, tridiagonal H,
 * Ritz values and estimates, shifts, Q, Householder reflectors, norms and
 * coefficients) lives in device memory. The host only launches kernels and
 * reads integer control words (action, status, column, kept count).
 *
 * The reduction orders are those of the reference CPU kernels (OpenBLAS
 * SkylakeX dgemv/dger/daxpy/drot, x87 binary80 dnrm2, SciPy csr_matvec).
 * cuBLAS/cuSPARSE do not expose a fixed reduction order, so the bit-exact
 * replay implements these as algorithm-specific kernels; the binary80 dnrm2
 * is an exact integer emulation (f80.h) with a parallel exact windowed
 * accumulation that has no size limit.
 *
 * k_standard_normal draws the normal stream of the NumPy legacy RandomState
 * (the 53-bit uniform and the polar normal of NumPy, BSD-3-Clause,
 * THIRD_PARTY_NOTICES entry 5) on the MT19937 generator of ../mt19937.h.
 *
 * Build: nvcc -O3 --fmad=false -Xcompiler -ffp-contract=off (no fast math).
 */
#include "arnaud_driver.h"
#include "dpt_arnaud.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "kernel_code.h"
#include "../mt19937.h"
#include "../test_hooks.h"

namespace tnx_dpt {
namespace {

constexpr int kNormThreads = 512;
constexpr int kNormPer = 8;
constexpr long long kNormTile = static_cast<long long>(kNormThreads) * kNormPer;
constexpr int kThreads = 256;

inline unsigned grid_for(long long count, int threads = kThreads) {
    long long blocks = (count + threads - 1) / threads;
    if (blocks < 1) blocks = 1;
    if (blocks > 2147483647LL) blocks = 2147483647LL;
    return static_cast<unsigned>(blocks);
}

// Device-side predicate: an operation runs only without a recorded error and
// while S.action equals the predicate (-1: always).
__device__ __forceinline__ bool skip_op(const ArnaudState *S, int predicate) {
    return S->status != kStatusOk || (predicate >= 0 && S->action != predicate);
}

// ---------------------------------------------------------------- small steps

__global__ void k_small(ArnaudState *S, int step, Control *control, int predicate) {
    if (predicate < 0 || S->action == predicate) ar_run_small(*S, static_cast<SmallStep>(step));
    *control = ar_control(*S);
}

// Heavy ncv-sized steps on a shared-memory copy of workl: a single thread
// computes (the operation order is unchanged), the block only copies.
__global__ void k_small_shared(ArnaudState *S, int step, Control *control, int predicate, int words) {
    extern __shared__ double shared_workl[];
    const bool run = predicate < 0 || S->action == predicate;  // uniform
    if (!run) {
        if (threadIdx.x == 0) *control = ar_control(*S);
        return;
    }
    for (int i = threadIdx.x; i < words; i += blockDim.x) shared_workl[i] = S->workl[i];
    __syncthreads();
    if (static_cast<SmallStep>(step) == SmallStep::ExtractPart1) {
        // Thread 0: selection; warp 0: dsteqr with lane-parallel Z updates;
        // thread 0: reordering, dsesrt and dgeqr2.
        ZOp *ops = reinterpret_cast<ZOp *>(shared_workl + words);
        volatile int *ctrl = reinterpret_cast<volatile int *>(ops + 2 * S->ncv);
        if (threadIdx.x == 0) {
            S->wl = shared_workl;
            ar_extract_part1(*S);
        }
        __syncthreads();
        if (threadIdx.x < 32) ar_extract_dsteqr(*S, ops, ctrl, static_cast<int>(threadIdx.x), 32);
        __syncthreads();
        if (threadIdx.x == 0) {
            ar_extract_part1b(*S);
            S->wl = S->workl;
            *control = ar_control(*S);
        }
    } else if (static_cast<SmallStep>(step) == SmallStep::Dsapps) {
        // Warp 0: lane 0 chases the bulge on H, all lanes rotate rows of Q.
        QOp *ops = reinterpret_cast<QOp *>(shared_workl + words);
        if (threadIdx.x < 32) {
            if (threadIdx.x == 0) S->wl = shared_workl;
            __syncwarp();
            ar_dsapps_rotations(*S, ops, static_cast<int>(threadIdx.x), 32);
            __syncwarp();
            if (threadIdx.x == 0) {
                S->wl = S->workl;
                *control = ar_control(*S);
            }
        }
    } else if (threadIdx.x == 0) {
        S->wl = shared_workl;
        ar_run_small(*S, static_cast<SmallStep>(step));
        S->wl = S->workl;
        *control = ar_control(*S);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < words; i += blockDim.x) S->workl[i] = shared_workl[i];
}

__global__ void k_init(ArnaudState *S, void *arrays, long long n, int nev, int ncv,
                       long long maxiter, double tol, Control *control) {
    ar_bind_storage(*S, arrays, ncv);
    ar_init(*S, n, nev, ncv, maxiter, tol);
    *control = ar_control(*S);
}

__global__ void k_set_reflector(ArnaudState *S, int index) { S->refl_index = index; }

__global__ void k_trace(const ArnaudState *S, long long capacity, long long *t_iter, int *t_col,
                        int *t_refine, double *t_rnorm, double *t_wnorm) {
    const long long slot = S->columns - 1;
    if (slot < 0 || slot >= capacity) return;
    t_iter[slot] = S->iter;
    t_col[slot] = S->j - 1;
    t_refine[slot] = S->aitr_iter;
    t_rnorm[slot] = S->rnorm;
    t_wnorm[slot] = S->wnorm;
}

// ---------------------------------------------------------------- dnrm2

__device__ __forceinline__ F80 chain_square(const double *x, long long n, int lane, long long k) {
    return f80_square_double(x[f80_nrm2_chain_index(n, lane, k)]);
}

// Exclusive block scan with saturation (associative for non-negative values).
__device__ __forceinline__ unsigned long long block_exclusive_scan_sat(unsigned long long v,
                                                                     unsigned long long *warp_sums) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    constexpr int warps = kNormThreads / 32;
    unsigned long long x = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const unsigned long long y = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) x = f80_saturating_add(x, y);
    }
    unsigned long long exclusive = __shfl_up_sync(0xffffffffu, x, 1);
    if (lane == 0) exclusive = 0;
    if (lane == 31) warp_sums[warp] = x;
    __syncthreads();
    if (warp == 0) {
        unsigned long long w = lane < warps ? warp_sums[lane] : 0ULL;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const unsigned long long y = __shfl_up_sync(0xffffffffu, w, off);
            if (lane >= off) w = f80_saturating_add(w, y);
        }
        if (lane < warps) warp_sums[lane] = w;
    }
    __syncthreads();
    const unsigned long long prefix = warp > 0 ? warp_sums[warp - 1] : 0ULL;
    return f80_saturating_add(prefix, exclusive);
}

// Block-shared state of one exact binary80 lane accumulation.
struct NormShared {
    unsigned long long M;
    int e;
    long long pos;
    long long event;
    unsigned long long event_prefix;
    unsigned long long tile_total;
    unsigned long long warp_sums[kNormThreads / 32];
};

// Exact sequential binary80 accumulation of chain elements [begin, end)
// into the accumulator (sh.M, sh.e), executed in bulk while the accumulator
// stays in one binade and no halfway case occurs (f80_window_increment), and
// step by step otherwise. All threads of the block call it.
__device__ void nrm2_window_range(const double *__restrict__ x, long long n, int lane, long long begin,
                                  long long end, NormShared &sh) {
    const int tid = threadIdx.x;
    if (tid == 0) sh.pos = begin;
    __syncthreads();
    for (;;) {
        const long long pos = sh.pos;
        if (pos >= end) break;
        const unsigned long long M = sh.M;
        const int e = sh.e;
        // Tile length grows with the processed chain prefix: the accumulator
        // binade changes about once per doubling of the prefix, and every
        // change rescans one tile, so early tiles are kept short.
        const long long tile = pos < kNormThreads ? kNormThreads : (pos < kNormTile ? pos : kNormTile);
        const int per = static_cast<int>((tile + kNormThreads - 1) / kNormThreads);
        const long long tile_end = (pos + tile < end) ? pos + tile : end;
        const long long base = pos + static_cast<long long>(tid) * per;
        F80 t[kNormPer];
#pragma unroll
        for (int i = 0; i < kNormPer; ++i)
            t[i] = (i < per && base + i < tile_end) ? chain_square(x, n, lane, base + i) : F80{0, 0};
        if (tid == 0) sh.event = LLONG_MAX;
        __syncthreads();
        if (M == 0) {
            long long first = LLONG_MAX;
            for (int i = 0; i < kNormPer; ++i)
                if (i < per && base + i < tile_end && t[i].m != 0) { first = base + i; break; }
            if (first != LLONG_MAX) atomicMin(&sh.event, first);
            __syncthreads();
            if (tid == 0) {
                const long long ev = sh.event;
                if (ev == LLONG_MAX) {
                    sh.pos = tile_end;
                } else {
                    const F80 v = chain_square(x, n, lane, ev);
                    sh.M = v.m; sh.e = v.e; sh.pos = ev + 1;
                }
            }
            __syncthreads();
            continue;
        }
        std::uint64_t q[kNormPer];
        bool stop[kNormPer];
        std::uint64_t local = 0;
#pragma unroll
        for (int i = 0; i < kNormPer; ++i) {
            if (i < per && base + i < tile_end) f80_window_increment(t[i], e, q[i], stop[i]);
            else { q[i] = 0; stop[i] = false; }
            local = f80_saturating_add(local, q[i]);
        }
        const unsigned long long excl = block_exclusive_scan_sat(local, sh.warp_sums);
        const unsigned long long limit = (~M) + 1ULL;  // 2^64 - M
        unsigned long long run = excl;
        long long my_event = LLONG_MAX;
        unsigned long long my_prefix = 0;
        for (int i = 0; i < kNormPer; ++i) {
            if (i >= per || base + i >= tile_end) break;
            if (stop[i]) { my_event = base + i; my_prefix = run; break; }
            const unsigned long long next = f80_saturating_add(run, q[i]);
            if (next >= limit) { my_event = base + i; my_prefix = run; break; }
            run = next;
        }
        if (my_event != LLONG_MAX) atomicMin(&sh.event, my_event);
        if (tid == kNormThreads - 1) sh.tile_total = f80_saturating_add(excl, local);
        __syncthreads();
        const long long ev = sh.event;
        if (ev != LLONG_MAX && my_event == ev) sh.event_prefix = my_prefix;
        __syncthreads();
        if (tid == 0) {
            if (ev == LLONG_MAX) {
                sh.M = M + sh.tile_total;
                sh.pos = tile_end;
            } else {
                F80 a{M + sh.event_prefix, e};
                a = f80_add_nonnegative(a, chain_square(x, n, lane, ev));
                sh.M = a.m; sh.e = a.e; sh.pos = ev + 1;
            }
        }
        __syncthreads();
    }
}

// Lane result and, in the last of the four lane blocks, the nrm2.S combine.
__device__ void nrm2_finish_lane(int lane, const NormShared &sh, F80 *__restrict__ lanes_out,
                                 ArnaudState *__restrict__ S, int target, unsigned int *__restrict__ done) {
    if (threadIdx.x != 0) return;
    lanes_out[lane] = F80{sh.M, sh.e};
    if (!done) return;
    __threadfence();
    const unsigned int finished = atomicAdd(done, 1u);
    if (finished == 3u) {
        __threadfence();
        F80 all[4];
        for (int l = 0; l < 4; ++l) {
            const volatile F80 *src = lanes_out + l;
            all[l] = F80{src->m, src->e};
        }
        const double value = f80_nrm2_combine(all);
        if (target == static_cast<int>(NormTarget::Rnorm)) S->rnorm = value;
        else if (target == static_cast<int>(NormTarget::Wnorm)) S->wnorm = value;
        else S->rnorm1 = value;
        *done = 0u;
    }
}

// One block per x87 lane chain (vectors of moderate size).
__global__ void __launch_bounds__(kNormThreads)
k_nrm2_lanes(const double *__restrict__ x, long long n, F80 *__restrict__ lanes_out,
             ArnaudState *__restrict__ S, int predicate, int target, unsigned int *__restrict__ done) {
    if (S && skip_op(S, predicate)) return;  // uniform across the block
    const int lane = blockIdx.x;
    __shared__ NormShared sh;
    if (threadIdx.x == 0) { sh.M = 0; sh.e = 0; }
    __syncthreads();
    nrm2_window_range(x, n, lane, 0, f80_nrm2_chain_length(n, lane), sh);
    nrm2_finish_lane(lane, sh, lanes_out, S, target, done);
}

// ---- Segmented exact accumulation for long chains.
// Within one binade of the accumulator and without halfway cases, the sum of
// a segment's exactly rounded increments does not depend on the exact
// starting value. Segments are therefore summed in parallel under a binade
// hypothesis taken from approximate prefix sums; the sequential pass adds a
// segment in bulk only after verifying exactly that the accumulator is in
// that binade, that the segment had no halfway case or binade exit, and that
// the bulk sum stays inside the binade. Any segment that fails a check is
// accumulated exactly element by element (nrm2_window_range). The result is
// exact independently of the approximation, which only selects the path.
constexpr long long kNormSegment = 4096;

struct NormSegments {
    double *approx;          // [4][segments] approximate segment sums
    int *exponent;           // [4][segments] binade hypothesis
    int *certain;            // [4][segments]
    unsigned long long *bulk;  // [4][segments] sum of increments
    int *clean;              // [4][segments] no halfway case and no binade exit
    long long segments;      // per lane (maximum)
};

__global__ void __launch_bounds__(256)
k_nrm2_seg_approx(const double *__restrict__ x, long long n, NormSegments seg, const ArnaudState *__restrict__ S,
                  int predicate) {
    if (S && skip_op(S, predicate)) return;
    const int lane = blockIdx.y;
    const long long s = blockIdx.x;
    const long long m = f80_nrm2_chain_length(n, lane);
    const long long begin = s * kNormSegment;
    if (begin >= m) return;
    const long long end = (begin + kNormSegment < m) ? begin + kNormSegment : m;
    __shared__ double partial[256];
    double acc = 0.0;
    for (long long k = begin + threadIdx.x; k < end; k += 256) {
        const double v = x[f80_nrm2_chain_index(n, lane, k)];
        acc = __dadd_rn(acc, __dmul_rn(v, v));
    }
    partial[threadIdx.x] = acc;
    __syncthreads();
    for (int w = 128; w > 0; w >>= 1) {
        if (threadIdx.x < w) partial[threadIdx.x] = __dadd_rn(partial[threadIdx.x], partial[threadIdx.x + w]);
        __syncthreads();
    }
    if (threadIdx.x == 0) seg.approx[lane * seg.segments + s] = partial[0];
}

__global__ void k_nrm2_seg_plan(long long n, NormSegments seg, const ArnaudState *__restrict__ S, int predicate) {
    if (S && skip_op(S, predicate)) return;
    const int lane = threadIdx.x;
    if (lane >= 4) return;
    const long long m = f80_nrm2_chain_length(n, lane);
    const long long count = (m + kNormSegment - 1) / kNormSegment;
    double prefix = 0.0;
    for (long long s = 0; s < count; ++s) {
        const double start = prefix;
        prefix = __dadd_rn(prefix, seg.approx[lane * seg.segments + s]);
        // Relative errors of the approximation and of the binary80 rounding
        // are below 1e-11 here; a 1e-9 margin keeps the hypothesis safe.
        const double lo = __dmul_rn(start, 1.0 - 1e-9), hi = __dmul_rn(prefix, 1.0 + 1e-9);
        int ok = start > 0.0 && isfinite(hi) && ilogb(lo) == ilogb(hi);
        seg.certain[lane * seg.segments + s] = ok;
        seg.exponent[lane * seg.segments + s] = ok ? ilogb(start) : 0;
    }
}

__global__ void __launch_bounds__(kNormThreads)
k_nrm2_seg_sum(const double *__restrict__ x, long long n, NormSegments seg, const ArnaudState *__restrict__ S,
               int predicate) {
    if (S && skip_op(S, predicate)) return;
    const int lane = blockIdx.y;
    const long long s = blockIdx.x;
    const long long m = f80_nrm2_chain_length(n, lane);
    const long long begin = s * kNormSegment;
    if (begin >= m) return;
    const long long index = lane * seg.segments + s;
    if (!seg.certain[index]) return;  // uniform
    const long long end = (begin + kNormSegment < m) ? begin + kNormSegment : m;
    const int e = seg.exponent[index];
    __shared__ unsigned long long sums[kNormThreads];
    __shared__ int any_stop;
    if (threadIdx.x == 0) any_stop = 0;
    __syncthreads();
    std::uint64_t local = 0;
    int stopped = 0;
    for (long long k = begin + threadIdx.x; k < end; k += kNormThreads) {
        std::uint64_t q;
        bool stop;
        f80_window_increment(chain_square(x, n, lane, k), e, q, stop);
        local = f80_saturating_add(local, q);
        stopped |= stop ? 1 : 0;
    }
    if (stopped) atomicOr(&any_stop, 1);
    sums[threadIdx.x] = local;
    __syncthreads();
    for (int w = kNormThreads / 2; w > 0; w >>= 1) {
        if (threadIdx.x < w) sums[threadIdx.x] = f80_saturating_add(sums[threadIdx.x], sums[threadIdx.x + w]);
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        seg.bulk[index] = sums[0];
        seg.clean[index] = any_stop ? 0 : 1;
    }
}

__global__ void __launch_bounds__(kNormThreads)
k_nrm2_seg_combine(const double *__restrict__ x, long long n, NormSegments seg, F80 *__restrict__ lanes_out,
                   ArnaudState *__restrict__ S, int predicate, int target, unsigned int *__restrict__ done) {
    if (S && skip_op(S, predicate)) return;
    const int lane = blockIdx.x;
    const long long m = f80_nrm2_chain_length(n, lane);
    const long long count = (m + kNormSegment - 1) / kNormSegment;
    __shared__ NormShared sh;
    __shared__ int bulk_ok;
    if (threadIdx.x == 0) { sh.M = 0; sh.e = 0; }
    __syncthreads();
    for (long long s = 0; s < count; ++s) {
        const long long index = lane * seg.segments + s;
        if (threadIdx.x == 0) {
            // Exact admission test: accumulator binade == hypothesis, no
            // halfway case or binade exit in the segment, bulk stays inside.
            bulk_ok = sh.M != 0 && seg.certain[index] && seg.clean[index] && sh.e == seg.exponent[index] &&
                      seg.bulk[index] < (~sh.M) + 1ULL;
            if (bulk_ok) sh.M += seg.bulk[index];
        }
        __syncthreads();
        if (!bulk_ok) {
            const long long begin = s * kNormSegment;
            const long long end = (begin + kNormSegment < m) ? begin + kNormSegment : m;
            nrm2_window_range(x, n, lane, begin, end, sh);
        }
        __syncthreads();
    }
    nrm2_finish_lane(lane, sh, lanes_out, S, target, done);
}

// Segment count per lane for vectors of length n (lane 0 holds the tail).
inline long long nrm2_segments(long long n) {
    const long long m = f80_nrm2_chain_length(n, 0);
    return (m + kNormSegment - 1) / kNormSegment;
}
// Chains of at least this length use the segmented accumulation (measured
// crossover on the reference GPU: lane chains of about 40,000 elements; the
// segmented path is 2.1x faster at 284,000 and 16% slower at 25,000).
constexpr long long kNormSegmentedChain = 16 * kNormSegment;

// Exact binary80 dnrm2 of x into (target of S) or lanes; seg buffers must be
// sized by nrm2_segments(n) when the segmented path can be taken.
inline void launch_nrm2(cudaStream_t stream, const double *x, long long n, F80 *lanes, ArnaudState *S,
                        int predicate, int target, unsigned int *done, const NormSegments &seg) {
    if (f80_nrm2_chain_length(n, 0) >= kNormSegmentedChain && seg.segments > 0) {
        const dim3 grid(static_cast<unsigned>(seg.segments), 4);
        k_nrm2_seg_approx<<<grid, 256, 0, stream>>>(x, n, seg, S, predicate);
        k_nrm2_seg_plan<<<1, 4, 0, stream>>>(n, seg, S, predicate);
        k_nrm2_seg_sum<<<grid, kNormThreads, 0, stream>>>(x, n, seg, S, predicate);
        k_nrm2_seg_combine<<<4, kNormThreads, 0, stream>>>(x, n, seg, lanes, S, predicate, target, done);
    } else {
        k_nrm2_lanes<<<4, kNormThreads, 0, stream>>>(x, n, lanes, S, predicate, target, done);
    }
}

__global__ void k_nrm2_to(const F80 *lanes, double *out) { *out = f80_nrm2_combine(lanes); }

// ---------------------------------------------------------------- n-length ops

__global__ void k_spmv(const long long *__restrict__ indptr, const int *__restrict__ indices,
                       const double *__restrict__ values, const double *__restrict__ x,
                       double *__restrict__ y, long long n, const ArnaudState *__restrict__ S,
                       int predicate) {
    const long long row = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
    if (row >= n || skip_op(S, predicate)) return;
    double sum = 0.0;
    const long long end = indptr[row + 1];
    for (long long e = indptr[row]; e < end; ++e) sum = __dadd_rn(sum, __dmul_rn(values[e], x[indices[e]]));
    y[row] = sum;
}

__global__ void k_scale_column(double *__restrict__ column, const double *__restrict__ resid,
                               const ArnaudState *__restrict__ S, long long n, int predicate) {
    const long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
    if (i >= n || skip_op(S, predicate)) return;
    if (S->scale_mode == 0) {
        column[i] = __dmul_rn(resid[i], S->scale_value);
    } else {
        double v = resid[i];
        for (int f = 0; f < S->scale_count; ++f) v = __dmul_rn(v, S->scale_factors[f]);
        column[i] = v;
    }
}

__global__ void k_gemv_t_lanes(const double *__restrict__ V, long long n, int cols,
                               const double *__restrict__ x, double *__restrict__ partial,
                               long long blocks, const ArnaudState *__restrict__ S, int predicate) {
    const long long idx = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
    const long long total = static_cast<long long>(cols) * blocks * 4;
    if (idx >= total || skip_op(S, predicate)) return;
    const int lane = static_cast<int>(idx & 3);
    const long long rest = idx >> 2;
    const long long b = rest % blocks;
    const int c = static_cast<int>(rest / blocks);
    const int group = ob_gemv_t_group(cols, c);
    const long long main_rows = n & ~3LL;
    const long long begin = b * 2048;
    const long long size = (main_rows - begin) < 2048 ? (main_rows - begin) : 2048;
    const double *col = V + n * c + begin;
    const double *xb = x + begin;
    double acc = 0.0;
    if (group == 4) {
        for (long long off = lane; off < size; off += 4) acc = fma(col[off], xb[off], acc);
    } else if (group == 2) {
        if (lane < 2)
            for (long long off = lane; off < size; off += 2) acc = __dadd_rn(acc, __dmul_rn(col[off], xb[off]));
    } else {
        for (long long off = lane; off < size; off += 4) acc = __dadd_rn(acc, __dmul_rn(col[off], xb[off]));
    }
    partial[idx] = acc;
}

__global__ void k_gemv_t_finish(const double *__restrict__ V, long long n, int cols,
                                const double *__restrict__ x, const double *__restrict__ partial,
                                long long blocks, ArnaudState *S, int predicate) {
    if (skip_op(S, predicate)) return;
    // One thread for each column (a block of kMaxNcv threads strides over more columns).
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        const int group = ob_gemv_t_group(cols, c);
        double value = 0.0;
        for (long long b = 0; b < blocks; ++b) {
            const double *p = partial + ((static_cast<long long>(c) * blocks) + b) * 4;
            const double red = group == 2 ? __dadd_rn(p[0], p[1]) : ob_reduce_four_lanes(p);
            value = __dadd_rn(value, red);
        }
        S->coef[c] = ob_gemv_t_tail(V, n, n, x, c, value);
    }
}

__global__ void k_gemv_n_subtract(const double *__restrict__ V, long long n, int cols,
                                  const ArnaudState *__restrict__ S, double *__restrict__ resid,
                                  int predicate) {
    if (skip_op(S, predicate)) return;  // uniform across the block
    // The coefficients in shared memory when they fit, otherwise read in place (the same
    // values and order).
    __shared__ double coef[kMaxNcv];
    const bool staged = cols <= kMaxNcv;
    if (staged)
        for (int c = threadIdx.x; c < cols; c += blockDim.x) coef[c] = S->coef[c];
    __syncthreads();
    const long long row = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
    if (row >= n) return;
    resid[row] = ob_gemv_n_subtract_row(V, n, n, cols, staged ? coef : S->coef, row, resid[row]);
}

__global__ void k_restart_update(double *__restrict__ V, double *__restrict__ resid,
                                 const ArnaudState *__restrict__ S, long long n, int kev, int kplusp) {
    // Q is read through the cache: every thread of a warp reads the same word.
    const int ldq = S->ncv;
    const double *__restrict__ q = S->workl + 4 * ldq;
    const double hk = S->workl[kev];
    const double sigma = q[(kplusp - 1) + (kev - 1) * ldq];
    const long long row = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
    if (row >= n || S->status != kStatusOk) return;
    const int np = kplusp - kev;
    const bool beta = hk > 0.0;
    double extra = 0.0;
    if (beta) extra = ob_gemv_n_row(V, n, n, kplusp, q + ldq * kev, row);
    for (int i = 0; i < kev; ++i) {
        const double w = ob_gemv_n_row(V, n, n, kplusp - i, q + ldq * (kev - i - 1), row);
        V[row + n * (kplusp - i - 1)] = w;
    }
    for (int i = 0; i < kev; ++i) V[row + n * i] = V[row + n * (np + i)];
    if (beta) V[row + n * kev] = extra;
    double r = __dmul_rn(resid[row], sigma);
    if (beta) r = fma(hk, V[row + n * kev], r);
    resid[row] = r;
}

__global__ void k_zero_residual(double *__restrict__ resid, long long n, const ArnaudState *__restrict__ S,
                                int predicate) {
    const long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
    if (i >= n || skip_op(S, predicate)) return;
    resid[i] = 0.0;
}

// ILADLR(n, lastv, V(:, i:), n): number of rows up to the last nonzero row.
__global__ void k_iladlr(const double *__restrict__ V, long long n, ArnaudState *S) {
    __shared__ long long best;
    const int i = S->refl_index, lastv = S->refl_lastv;
    const double *c = V + n * i;
    if (threadIdx.x == 0) best = 0;
    __syncthreads();
    if (lastv == 0 || S->status != kStatusOk) { if (threadIdx.x == 0) S->refl_lastc = 0; return; }
    if (c[n - 1] != 0.0 || c[n - 1 + n * (lastv - 1)] != 0.0) {
        if (threadIdx.x == 0) S->refl_lastc = n;
        return;
    }
    long long local = 0;
    for (int col = 0; col < lastv; ++col)
        for (long long r = threadIdx.x; r < n; r += blockDim.x)
            if (c[r + n * col] != 0.0 && r + 1 > local) local = r + 1;
    atomicMax(reinterpret_cast<unsigned long long *>(&best), static_cast<unsigned long long>(local));
    __syncthreads();
    if (threadIdx.x == 0) S->refl_lastc = best;
}

__global__ void k_reflector_apply(double *__restrict__ V, long long n, const ArnaudState *__restrict__ S) {
    // The reflector in shared memory when it fits, otherwise read in place.
    __shared__ double staged_v[kMaxNcv], staged_factor[kMaxNcv];
    const int lastv = S->refl_lastv;
    const bool staged = lastv <= kMaxNcv;
    if (staged)
        for (int c = threadIdx.x; c < lastv; c += blockDim.x) {
            staged_v[c] = S->refl_v[c];
            staged_factor[c] = S->refl_factor[c];
        }
    __syncthreads();
    const double *v = staged ? staged_v : S->refl_v;
    const double *factor = staged ? staged_factor : S->refl_factor;
    const long long lastc = S->refl_lastc;
    const long long row = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
    if (row >= lastc || lastv == 0 || S->status != kStatusOk) return;
    double *c = V + n * S->refl_index;
    const double w = ob_gemv_n_row(c, n, lastc, lastv, v, row);
    for (int col = 0; col < lastv; ++col) c[row + n * col] = fma(factor[col], w, c[row + n * col]);
}

// ---------------------------------------------------------------- RNG

// NumPy 2.5.3 RandomState(seed).standard_normal(n): MT19937 batches of 624
// words hold 156 polar candidates; accepted candidates keep stream order via
// a block exclusive scan (verified bit exact for 1,000,001 values and 5
// seeds). Arm Optimized Routines log, FMA variant, whose results equal those
// of the log of the GNU C library 2.39 on x86-64 with FMA.
__global__ void __launch_bounds__(256) k_standard_normal(std::uint32_t seed, long long n, double *out) {
    __shared__ std::uint32_t state[624];
    __shared__ std::uint32_t combined[624];
    __shared__ int warp_tot[8];
    __shared__ long long written;
    const int tid = threadIdx.x;
    if (tid == 0) {
        tenex_mt19937::seed_words(seed, state);
        written = 0;
    }
    __syncthreads();
    while (written < n) {
        // The regeneration of tenex_mt19937::regenerate in three parallel steps: words 0 to 226 read words 397 to 623
        // of the old block, words 227 to 453 and 454 to 622 the replaced words 0 to 226 and 227 to 395, and word 623
        // the replaced words 0 and 396 (every joined word but the last is that of the old words).
        for (int i = tid; i < 624; i += 256)
            combined[i] = tenex_mt19937::join(state[i], state[(i + 1) % 624]);
        __syncthreads();
        if (tid < 227) state[tid] = tenex_mt19937::twist(combined[tid], state[tid + 397]);
        __syncthreads();
        if (tid < 227) state[tid + 227] = tenex_mt19937::twist(combined[tid + 227], state[tid]);
        __syncthreads();
        if (tid < 169) state[tid + 454] = tenex_mt19937::twist(combined[tid + 454], state[tid + 227]);
        if (tid == 169) state[623] = tenex_mt19937::twist(tenex_mt19937::join(state[623], state[0]), state[396]);
        __syncthreads();
        int accepted = 0;
        double x1 = 0.0, x2 = 0.0, radius = 0.0;
        if (tid < 156) {
            const double first = __ddiv_rn(
                __dadd_rn(__dmul_rn(static_cast<double>(tenex_mt19937::temper(state[4 * tid]) >> 5), 67108864.0),
                          static_cast<double>(tenex_mt19937::temper(state[4 * tid + 1]) >> 6)),
                9007199254740992.0);
            const double second = __ddiv_rn(
                __dadd_rn(__dmul_rn(static_cast<double>(tenex_mt19937::temper(state[4 * tid + 2]) >> 5), 67108864.0),
                          static_cast<double>(tenex_mt19937::temper(state[4 * tid + 3]) >> 6)),
                9007199254740992.0);
            x1 = __dsub_rn(__dmul_rn(2.0, first), 1.0);
            x2 = __dsub_rn(__dmul_rn(2.0, second), 1.0);
            radius = __dadd_rn(__dmul_rn(x1, x1), __dmul_rn(x2, x2));
            accepted = radius < 1.0 && radius != 0.0;
        }
        // Block exclusive scan of acceptance flags (stream order).
        const int lane = tid & 31, warp = tid >> 5;
        int inc = accepted;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, inc, off);
            if (lane >= off) inc += y;
        }
        if (lane == 31) warp_tot[warp] = inc;
        __syncthreads();
        int warp_prefix = 0, total = 0;
        for (int w = 0; w < 8; ++w) { if (w < warp) warp_prefix += warp_tot[w]; total += warp_tot[w]; }
        const int prefix = warp_prefix + inc - accepted;
        if (accepted) {
            const double logarithm = tenex_dpt_rng::arm_log(radius, true);
            const double factor = sqrt(__ddiv_rn(__dmul_rn(-2.0, logarithm), radius));
            const long long index = written + 2LL * prefix;
            if (index < n) out[index] = __dmul_rn(factor, x2);
            if (index + 1 < n) out[index + 1] = __dmul_rn(factor, x1);
        }
        __syncthreads();
        if (tid == 0) written += 2LL * total;
        __syncthreads();
    }
}

// ---------------------------------------------------------------- DPT post

__global__ void k_components_init(int *parent, long long n) {
    const long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
    if (i < n) parent[i] = static_cast<int>(i);
}

__device__ __forceinline__ int uf_root(const int *parent, int x) {
    int p = parent[x];
    while (p != x) { x = p; p = parent[x]; }
    return x;
}

__global__ void k_components_hook(const long long *indptr, const int *indices, int *parent, long long n,
                                  int *changed) {
    const long long row = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
    if (row >= n) return;
    for (long long e = indptr[row]; e < indptr[row + 1]; ++e) {
        const int a = uf_root(parent, static_cast<int>(row));
        const int b = uf_root(parent, indices[e]);
        if (a != b) {
            const int hi = a > b ? a : b, lo = a > b ? b : a;
            atomicMin(&parent[hi], lo);
            *changed = 1;
        }
    }
}

__global__ void k_components_compress(int *parent, long long n) {
    const long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
    if (i < n) parent[i] = uf_root(parent, static_cast<int>(i));
}

__global__ void k_dpt_cast(const double *evals64, const double *evecs64, long long n, int k,
                           float *evals32, float *evecs32) {
    const long long idx = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
    if (idx < k) evals32[idx] = __double2float_rn(evals64[k - 1 - idx]);
    if (idx >= n * k) return;
    const long long c = idx / n, i = idx % n;
    evecs32[i + n * c] = __double2float_rn(evecs64[i + n * (k - 1 - c)]);
}

__global__ void k_dpt_distance(const float *evals32, const float *evecs32, const int *parent, long long n,
                               int n_dcs, long long root, int single_component, float *distance,
                               int *same_component) {
    const long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    float dynamic = 0.0f, stationary = 0.0f;
    for (int j = 0; j < n_dcs; ++j) {
        const float value = evals32[j];
        if (value < 0.9994f) {
            const float coefficient = __fdiv_rn(value, __fsub_rn(1.0f, value));
            const float difference = __fsub_rn(evecs32[root + n * j], evecs32[i + n * j]);
            const float weighted = __fmul_rn(coefficient, difference);
            dynamic = __fadd_rn(dynamic, __fmul_rn(weighted, weighted));
        }
    }
    for (int j = 0; j < n_dcs; ++j) {
        const float value = evals32[j];
        if (value >= 0.9994f) {
            const float difference = __fsub_rn(evecs32[root + n * j], evecs32[i + n * j]);
            stationary = __fadd_rn(stationary, __fmul_rn(difference, difference));
        }
    }
    const bool same = single_component || parent[i] == parent[root];
    same_component[i] = same ? 1 : 0;
    distance[i] = same ? __fsqrt_rn(__fadd_rn(dynamic, stationary)) : __int_as_float(0x7f800000);
}

__global__ void k_dpt_max(const float *distance, long long n, unsigned int *max_bits) {
    // Non-negative finite floats order like their bit patterns.
    unsigned int local = 0;
    for (long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x; i < n;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const float v = distance[i];
        if (v < __int_as_float(0x7f800000)) {
            const unsigned int b = __float_as_uint(v);
            if (b > local) local = b;
        }
    }
    atomicMax(max_bits, local);
}

__global__ void k_dpt_normalize(const float *distance, long long n, const unsigned int *max_bits, float *pseudotime) {
    const long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
    if (i < n) pseudotime[i] = __fdiv_rn(distance[i], __uint_as_float(*max_bits));
}

__global__ void k_count_roots(const int *parent, long long n, int *count) {
    const long long i = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
    if (i < n && parent[i] == static_cast<int>(i)) atomicAdd(count, 1);
}

// ---------------------------------------------------------------- backend

// The device memory that DeviceBuffer carves its buffers from in this thread while arnaud_use_device_arena holds
// one (each buffer at the next multiple of 512 bytes, as arnaud_eigsh_device_bytes counts them); without one the
// buffers come from the stream-ordered pool of the runtime.
struct DeviceArena {
    char *base = nullptr;
    std::size_t size = 0;
    std::size_t used = 0;
};
thread_local DeviceArena device_arena;

// Stream-ordered device allocation (no device-wide synchronization), or a part of the arena of the thread.
struct DeviceBuffer {
    void *p = nullptr;
    cudaStream_t stream = nullptr;
    bool carved = false;
    explicit DeviceBuffer(cudaStream_t s = nullptr) : stream(s) {}
    cudaError_t alloc(std::size_t bytes) {
        if (device_arena.base != nullptr) {
            const std::size_t size = ((bytes ? bytes : 1) + 511) / 512 * 512;
            if (size > device_arena.size - device_arena.used) return cudaErrorMemoryAllocation;
            p = device_arena.base + device_arena.used;
            device_arena.used += size;
            carved = true;
            return cudaSuccess;
        }
        return cudaMallocAsync(&p, bytes ? bytes : 1, stream);
    }
    ~DeviceBuffer() { if (p && !carved) cudaFreeAsync(p, stream); }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    template <class T> T *as() const { return static_cast<T *>(p); }
};

struct CudaBackend {
    cudaStream_t stream = nullptr;
    ArnaudState *S = nullptr;
    Control *d_control = nullptr;
    Control *h_control = nullptr;
    long long n = 0;
    int nev = 0;
    const long long *indptr = nullptr;
    const int *indices = nullptr;
    const double *values = nullptr;
    double *V = nullptr, *resid = nullptr, *scratch = nullptr, *z = nullptr, *partial = nullptr;
    F80 *lanes = nullptr;
    unsigned int *norm_done = nullptr;
    NormSegments seg{};
    long long blocks = 1;
    cudaError_t error = cudaSuccess;
    long long trace_capacity = 0;
    long long *t_iter = nullptr;
    int *t_col = nullptr, *t_refine = nullptr;
    double *t_rnorm = nullptr, *t_wnorm = nullptr;

    int predicate = -1;
    void note() { if (error == cudaSuccess) error = cudaGetLastError(); }
    void set_predicate(int action) { predicate = action; }
    int ncv = 0;
    void small(SmallStep step) {
        const int words = ncv * (ncv + 8);
        static_assert(sizeof(ZOp) == sizeof(QOp), "shared op buffer layout");
        const std::size_t bytes = sizeof(double) * static_cast<std::size_t>(words) +
                                  sizeof(QOp) * 2 * static_cast<std::size_t>(ncv) + sizeof(int) * 4;
        const bool heavy = step == SmallStep::Bookkeeping || step == SmallStep::Dsapps ||
                           step == SmallStep::ExtractPart1 || step == SmallStep::ExtractPart2;
        if (heavy && bytes <= 48 * 1024) {
            k_small_shared<<<1, 128, bytes, stream>>>(S, static_cast<int>(step), d_control, predicate, words);
        } else {
            k_small<<<1, 1, 0, stream>>>(S, static_cast<int>(step), d_control, predicate);
        }
        note();
    }
    Control control() {
        Control c{};
        if (error == cudaSuccess) error = cudaMemcpyAsync(h_control, d_control, sizeof(Control), cudaMemcpyDeviceToHost, stream);
        if (error == cudaSuccess) error = cudaStreamSynchronize(stream);
        if (error != cudaSuccess) { c.action = kActError; c.status = -1000 - static_cast<int>(error); return c; }
        return *h_control;
    }
    int wanted() const { return nev; }
    void set_reflector_index(int i) { k_set_reflector<<<1, 1, 0, stream>>>(S, i); note(); }
    void initial_operator() {
        k_spmv<<<grid_for(n), kThreads, 0, stream>>>(indptr, indices, values, resid, scratch, n, S, -1);
        note();
        if (error == cudaSuccess) error = cudaMemcpyAsync(resid, scratch, sizeof(double) * n, cudaMemcpyDeviceToDevice, stream);
    }
    void norm(NormTarget target) {
        launch_nrm2(stream, resid, n, lanes, S, predicate, static_cast<int>(target), norm_done, seg);
        note();
    }
    void scale_column(int j) {
        k_scale_column<<<grid_for(n), kThreads, 0, stream>>>(V + n * j, resid, S, n, predicate);
        note();
    }
    void column_operator(int j) {
        k_spmv<<<grid_for(n), kThreads, 0, stream>>>(indptr, indices, values, V + n * j, resid, n, S, predicate);
        note();
    }
    void gemv_t(int cols) {
        const long long total = static_cast<long long>(cols) * blocks * 4;
        k_gemv_t_lanes<<<grid_for(total), kThreads, 0, stream>>>(V, n, cols, resid, partial, blocks, S, predicate);
        k_gemv_t_finish<<<1, kMaxNcv, 0, stream>>>(V, n, cols, resid, partial, blocks, S, predicate);
        note();
    }
    void gemv_n_subtract(int cols) {
        k_gemv_n_subtract<<<grid_for(n), kThreads, 0, stream>>>(V, n, cols, S, resid, predicate);
        note();
    }
    void zero_residual() {
        k_zero_residual<<<grid_for(n), kThreads, 0, stream>>>(resid, n, S, predicate);
        note();
    }
    void restart_update(int kev, int kplusp) {
        k_restart_update<<<grid_for(n), kThreads, 0, stream>>>(V, resid, S, n, kev, kplusp);
        note();
    }
    void reflector_apply() {
        k_iladlr<<<1, 1024, 0, stream>>>(V, n, S);
        k_reflector_apply<<<grid_for(n), kThreads, 0, stream>>>(V, n, S);
        note();
    }
    void copy_eigenvectors(int nconv) {
        if (error == cudaSuccess)
            error = cudaMemcpyAsync(z, V, sizeof(double) * n * nconv, cudaMemcpyDeviceToDevice, stream);
    }
    void trace_column() {
        if (trace_capacity <= 0) return;
        k_trace<<<1, 1, 0, stream>>>(S, trace_capacity, t_iter, t_col, t_refine, t_rnorm, t_wnorm);
        note();
    }
};

TENEX_KERNEL_CODE_MODULE(k_small);   // (the module of this file, for the preload of its code, kernel_code.h)
}  // namespace

// Device-pointer entry point (used by dpt_arnaud_torch_cuda.cu): all arrays
// are device memory.
// v0 == nullptr draws RandomState(seed).standard_normal(n) on the device.
// evals[nev] (device, ascending), evecs[n*nev] (device, column-major),
// ritz_estimates[nev] (device, may be null).
// The device bytes of the buffers of arnaud_eigsh_device for a matrix of n rows, nev eigenpairs and ncv Lanczos vectors
// (ncv <= 0: as there): its state and the arrays of the state, the Krylov basis, the residual and a scratch vector, the
// dgemv partial sums and the buffers of the binary80 norms, each at the next multiple of 512 bytes: the size of the
// arena that arnaud_use_device_arena gives it (the pinned control block is host memory).
unsigned long long arnaud_eigsh_device_bytes(long long n, int nev, int ncv) {
    if (n < 2 || nev < 1) return 0;
    if (ncv <= 0) {
        long long d = 2LL * nev + 1;
        if (d < 20) d = 20;
        if (d > n) d = n;
        ncv = static_cast<int>(d);
    }
    const long long partial_columns = ncv > kMaxNcv ? ncv : kMaxNcv;
    long long blocks = ob_gemv_t_blocks(n);
    if (blocks < 1) blocks = 1;
    const long long segments = nrm2_segments(n);
    const unsigned long long sizes[] = {
        sizeof(ArnaudState), ar_storage_bytes(ncv), sizeof(Control),
        sizeof(double) * static_cast<unsigned long long>(n) * static_cast<unsigned long long>(ncv),
        sizeof(double) * static_cast<unsigned long long>(n), sizeof(double) * static_cast<unsigned long long>(n),
        sizeof(double) * static_cast<unsigned long long>(blocks * partial_columns * 4), sizeof(F80) * 4,
        sizeof(unsigned int), sizeof(double) * 4 * static_cast<unsigned long long>(segments),
        sizeof(int) * 4 * static_cast<unsigned long long>(segments), sizeof(int) * 4 * static_cast<unsigned long long>(segments),
        sizeof(unsigned long long) * 4 * static_cast<unsigned long long>(segments),
        sizeof(int) * 4 * static_cast<unsigned long long>(segments)};
    unsigned long long total = 0;
    for (unsigned long long size : sizes) total += (std::max<unsigned long long>(size, 1) + 511) / 512 * 512;
    return total;
}

void arnaud_use_device_arena(void *base, unsigned long long bytes) {
    device_arena = DeviceArena{static_cast<char *>(base), base != nullptr ? static_cast<std::size_t>(bytes) : 0, 0};
}

int arnaud_eigsh_device(cudaStream_t stream, long long n, int nev, int ncv, long long maxiter,
                        double tol, const long long *indptr, const int *indices, const double *values,
                        const double *v0, long long seed, double *evals, double *evecs,
                        double *ritz_estimates, long long *diagnostics_host, long long trace_capacity,
                        long long *t_iter, int *t_col, int *t_refine, double *t_rnorm, double *t_wnorm) {
    if (n < 2 || nev < 1 || nev >= n) return kStatusInvalidArgument;
    if (ncv <= 0) {
        long long d = 2LL * nev + 1;
        if (d < 20) d = 20;
        if (d > n) d = n;
        ncv = static_cast<int>(d);
    }
    if (maxiter <= 0) maxiter = n * 10;
    // Columns of the dgemv 'T' partial sums: kMaxNcv, or ncv when it is larger.
    const long long partial_columns = ncv > kMaxNcv ? ncv : kMaxNcv;
    if (!v0 && (seed < 0 || seed > 4294967295LL)) return kStatusInvalidArgument;
    CudaBackend b;
    b.stream = stream;
    b.n = n;
    b.nev = nev;
    b.ncv = ncv;
    b.indptr = indptr; b.indices = indices; b.values = values;
    b.z = evecs;
    b.blocks = ob_gemv_t_blocks(n);
    if (b.blocks < 1) b.blocks = 1;
    DeviceBuffer state(stream), arrays(stream), control(stream), V(stream), resid(stream), scratch(stream),
        partial(stream),
        lanes(stream), done(stream), seg_approx(stream), seg_exponent(stream), seg_certain(stream),
        seg_bulk(stream), seg_clean(stream);
    const long long segments = nrm2_segments(n);
    cudaError_t e = cudaSuccess;
    if ((e = state.alloc(sizeof(ArnaudState))) || (e = arrays.alloc(ar_storage_bytes(ncv))) ||
        (e = control.alloc(sizeof(Control))) ||
        (e = V.alloc(sizeof(double) * n * ncv)) || (e = resid.alloc(sizeof(double) * n)) ||
        (e = scratch.alloc(sizeof(double) * n)) ||
        (e = partial.alloc(sizeof(double) * b.blocks * partial_columns * 4)) || (e = lanes.alloc(sizeof(F80) * 4)) ||
        (e = done.alloc(sizeof(unsigned int))) || (e = seg_approx.alloc(sizeof(double) * 4 * segments)) ||
        (e = seg_exponent.alloc(sizeof(int) * 4 * segments)) || (e = seg_certain.alloc(sizeof(int) * 4 * segments)) ||
        (e = seg_bulk.alloc(sizeof(unsigned long long) * 4 * segments)) ||
        (e = seg_clean.alloc(sizeof(int) * 4 * segments)))
        return -1000 - static_cast<int>(e);
    Control *pinned = nullptr;
    // (the control block is page-locked host memory: a failure is a shortage of host memory, kStatusHostPinned; the
    // test hook fail_dpt_pinned_host="1" makes it fail)
    const char* fail_pinned = tenex_hooks::get("fail_dpt_pinned_host");
    if ((fail_pinned != nullptr && fail_pinned[0] == '1') || (e = cudaMallocHost(&pinned, sizeof(Control)))) {
        (void)cudaGetLastError();
        return kStatusHostPinned;
    }
    b.S = state.as<ArnaudState>();
    b.d_control = control.as<Control>();
    b.h_control = pinned;
    b.V = V.as<double>(); b.resid = resid.as<double>(); b.scratch = scratch.as<double>();
    b.partial = partial.as<double>(); b.lanes = lanes.as<F80>(); b.norm_done = done.as<unsigned int>();
    b.seg = NormSegments{seg_approx.as<double>(), seg_exponent.as<int>(), seg_certain.as<int>(),
                         seg_bulk.as<unsigned long long>(), seg_clean.as<int>(), segments};
    cudaMemsetAsync(b.seg.approx, 0, sizeof(double) * 4 * segments, stream);
    cudaMemsetAsync(b.seg.exponent, 0, sizeof(int) * 4 * segments, stream);
    cudaMemsetAsync(b.seg.certain, 0, sizeof(int) * 4 * segments, stream);
    cudaMemsetAsync(b.seg.bulk, 0, sizeof(unsigned long long) * 4 * segments, stream);
    cudaMemsetAsync(b.seg.clean, 0, sizeof(int) * 4 * segments, stream);
    b.trace_capacity = trace_capacity;
    b.t_iter = t_iter; b.t_col = t_col; b.t_refine = t_refine; b.t_rnorm = t_rnorm; b.t_wnorm = t_wnorm;
    // Zero the whole state so that no field is ever read uninitialized
    // (compute-sanitizer initcheck), then the Krylov basis (SciPy np.zeros).
    cudaMemsetAsync(b.S, 0, sizeof(ArnaudState), stream);
    cudaMemsetAsync(arrays.as<double>(), 0, ar_storage_bytes(ncv), stream);
    cudaMemsetAsync(b.d_control, 0, sizeof(Control), stream);
    cudaMemsetAsync(b.partial, 0, sizeof(double) * b.blocks * partial_columns * 4, stream);
    cudaMemsetAsync(b.V, 0, sizeof(double) * n * ncv, stream);
    cudaMemsetAsync(b.norm_done, 0, sizeof(unsigned int), stream);
    cudaMemsetAsync(b.lanes, 0, sizeof(F80) * 4, stream);
    if (v0) cudaMemcpyAsync(b.resid, v0, sizeof(double) * n, cudaMemcpyDeviceToDevice, stream);
    else k_standard_normal<<<1, 256, 0, stream>>>(static_cast<std::uint32_t>(seed), n, b.resid);
    k_init<<<1, 1, 0, stream>>>(b.S, arrays.as<double>(), n, nev, ncv, maxiter, tol, b.d_control);
    b.note();
    int status = ar_run(b);
    if (b.error != cudaSuccess && status == 0) status = -1000 - static_cast<int>(b.error);
    if (status == 0) {
        // The arrays of the state live in its storage (ar_bind_storage): workl first, then
        // coef and d.
        const double *storage = arrays.as<double>();
        const long long workl_values = static_cast<long long>(ncv) * (ncv + 8);
        e = cudaMemcpyAsync(evals, storage + workl_values + ncv, sizeof(double) * nev,
                            cudaMemcpyDeviceToDevice, stream);
        if (!e && ritz_estimates)
            e = cudaMemcpyAsync(ritz_estimates, storage + 5 * static_cast<long long>(ncv),
                                sizeof(double) * nev, cudaMemcpyDeviceToDevice, stream);
        if (e) status = -1000 - static_cast<int>(e);
    }
    if (diagnostics_host) {
        ArnaudState *host = static_cast<ArnaudState *>(std::malloc(sizeof(ArnaudState)));
        if (host && cudaMemcpyAsync(host, b.S, sizeof(ArnaudState), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
            cudaStreamSynchronize(stream) == cudaSuccess) {
            diagnostics_host[0] = host->iter; diagnostics_host[1] = host->nconv; diagnostics_host[2] = host->info;
            diagnostics_host[3] = host->operator_calls + 1; diagnostics_host[4] = host->refinements;
            diagnostics_host[5] = host->columns; diagnostics_host[6] = ncv; diagnostics_host[7] = maxiter;
#if defined(TNX_DPT_PROFILE)
            std::fprintf(stderr, "tnx_dpt_profile dsteqr_cycles=%lld dgeqr2_cycles=%lld between=%lld\n",
                         host->prof[1] - host->prof[0], host->prof[3] - host->prof[2], host->prof[2] - host->prof[1]);
#endif
        }
        std::free(host);
    }
    cudaStreamSynchronize(stream);
    cudaFreeHost(pinned);
    return status;
}

}  // namespace tnx_dpt

using namespace tnx_dpt;

namespace {
template <class T>
cudaError_t upload(DeviceBuffer &buffer, const T *host, std::size_t count) {
    cudaError_t e = buffer.alloc(sizeof(T) * count);
    if (e) return e;
    return cudaMemcpy(buffer.p, host, sizeof(T) * count, cudaMemcpyHostToDevice);
}
}  // namespace

// Host-array wrapper with the same contract as tnx_dpt_arnaud_eigsh_cpu.
extern "C" int tnx_dpt_arnaud_eigsh_cuda(
    int device, long long n, int nev, int ncv, long long maxiter, double tol,
    const long long *indptr, const int *indices, const double *values, const double *v0, long long seed,
    double *evals, double *evecs, long long *diagnostics, long long trace_capacity, long long *trace_iter,
    int *trace_col, int *trace_refine, double *trace_rnorm, double *trace_wnorm, float *elapsed_ms) {
    cudaError_t e = cudaSetDevice(device);
    if (e) return -1000 - static_cast<int>(e);
    if (n < 2 || !indptr || !indices || !values || !evals || !evecs) return kStatusInvalidArgument;
    for (long long row = 0; row < n; ++row)
        if (indptr[row + 1] < indptr[row]) return kStatusInvalidArgument;
    const long long nnz = indptr[n];
    for (long long i = 0; i < nnz; ++i) if (indices[i] < 0 || indices[i] >= n) return kStatusInvalidArgument;
    DeviceBuffer d_indptr, d_indices, d_values, d_v0, d_evals, d_evecs, t_iter, t_col, t_ref, t_rn, t_wn;
    if ((e = upload(d_indptr, indptr, n + 1)) || (e = upload(d_indices, indices, nnz)) ||
        (e = upload(d_values, values, nnz)))
        return -1000 - static_cast<int>(e);
    if (v0 && (e = upload(d_v0, v0, n))) return -1000 - static_cast<int>(e);
    if ((e = d_evals.alloc(sizeof(double) * nev)) || (e = d_evecs.alloc(sizeof(double) * n * nev)))
        return -1000 - static_cast<int>(e);
    if (trace_capacity > 0) {
        if ((e = t_iter.alloc(8 * trace_capacity)) || (e = t_col.alloc(4 * trace_capacity)) ||
            (e = t_ref.alloc(4 * trace_capacity)) || (e = t_rn.alloc(8 * trace_capacity)) ||
            (e = t_wn.alloc(8 * trace_capacity)))
            return -1000 - static_cast<int>(e);
    }
    // Validation wrapper: allocations above are ordered on the legacy stream;
    // complete them before the non-blocking stream uses the memory.
    if ((e = cudaDeviceSynchronize())) return -1000 - static_cast<int>(e);
    cudaStream_t stream;
    if ((e = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking))) return -1000 - static_cast<int>(e);
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, stream);
    int status = arnaud_eigsh_device(stream, n, nev, ncv, maxiter, tol, d_indptr.as<long long>(),
                                     d_indices.as<int>(), d_values.as<double>(),
                                     v0 ? d_v0.as<double>() : nullptr, seed, d_evals.as<double>(),
                                     d_evecs.as<double>(), nullptr, diagnostics, trace_capacity, t_iter.as<long long>(),
                                     t_col.as<int>(), t_ref.as<int>(), t_rn.as<double>(), t_wn.as<double>());
    cudaEventRecord(stop, stream);
    cudaEventSynchronize(stop);
    if (elapsed_ms) cudaEventElapsedTime(elapsed_ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    if (status == 0) {
        if ((e = cudaMemcpy(evals, d_evals.p, sizeof(double) * nev, cudaMemcpyDeviceToHost)) ||
            (e = cudaMemcpy(evecs, d_evecs.p, sizeof(double) * n * nev, cudaMemcpyDeviceToHost)))
            status = -1000 - static_cast<int>(e);
    }
    if (trace_capacity > 0) {
        cudaMemcpy(trace_iter, t_iter.p, 8 * trace_capacity, cudaMemcpyDeviceToHost);
        cudaMemcpy(trace_col, t_col.p, 4 * trace_capacity, cudaMemcpyDeviceToHost);
        cudaMemcpy(trace_refine, t_ref.p, 4 * trace_capacity, cudaMemcpyDeviceToHost);
        cudaMemcpy(trace_rnorm, t_rn.p, 8 * trace_capacity, cudaMemcpyDeviceToHost);
        cudaMemcpy(trace_wnorm, t_wn.p, 8 * trace_capacity, cudaMemcpyDeviceToHost);
    }
    cudaStreamDestroy(stream);
    return status;
}

// Exact binary80 dnrm2 of a host vector (validation entry point).
extern "C" int tnx_dpt_nrm2_cuda(int device, long long n, const double *x, double *out) {
    cudaError_t e = cudaSetDevice(device);
    if (e) return -1000 - static_cast<int>(e);
    DeviceBuffer d_x, d_lanes, d_out, a, ex, ce, bu, cl;
    const long long segments = nrm2_segments(n);
    if ((e = upload(d_x, x, n > 0 ? n : 1)) || (e = d_lanes.alloc(sizeof(F80) * 4)) || (e = d_out.alloc(8)) ||
        (e = a.alloc(sizeof(double) * 4 * segments)) || (e = ex.alloc(sizeof(int) * 4 * segments)) ||
        (e = ce.alloc(sizeof(int) * 4 * segments)) || (e = bu.alloc(sizeof(unsigned long long) * 4 * segments)) ||
        (e = cl.alloc(sizeof(int) * 4 * segments)))
        return -1000 - static_cast<int>(e);
    if ((e = cudaDeviceSynchronize())) return -1000 - static_cast<int>(e);
    const NormSegments seg{a.as<double>(), ex.as<int>(), ce.as<int>(), bu.as<unsigned long long>(), cl.as<int>(),
                           segments};
    launch_nrm2(nullptr, d_x.as<double>(), n, d_lanes.as<F80>(), nullptr, -1, 0, nullptr, seg);
    k_nrm2_to<<<1, 1, 0, nullptr>>>(d_lanes.as<F80>(), d_out.as<double>());   // the legacy stream, as above
    if ((e = cudaGetLastError())) return -1000 - static_cast<int>(e);
    if ((e = cudaMemcpy(out, d_out.p, 8, cudaMemcpyDeviceToHost))) return -1000 - static_cast<int>(e);
    return 0;
}

// Native RandomState(seed).standard_normal(n) on the device (validation).
extern "C" int tnx_dpt_standard_normal_cuda(int device, unsigned int seed, long long n, double *out) {
    cudaError_t e = cudaSetDevice(device);
    if (e) return -1000 - static_cast<int>(e);
    DeviceBuffer d_out;
    if ((e = d_out.alloc(sizeof(double) * n))) return -1000 - static_cast<int>(e);
    // the legacy stream of the allocation and of the synchronous copy below
    k_standard_normal<<<1, 256, 0, nullptr>>>(seed, n, d_out.as<double>());
    if ((e = cudaGetLastError())) return -1000 - static_cast<int>(e);
    if ((e = cudaMemcpy(out, d_out.p, sizeof(double) * n, cudaMemcpyDeviceToHost))) return -1000 - static_cast<int>(e);
    return 0;
}

// Full device DPT from a host transitions_sym CSR (validation entry point):
// eigsh replay, float32 cast and reversal, components, distance, pseudotime.
extern "C" int tnx_dpt_from_transition_cuda(
    int device, long long n, int n_comps, int n_dcs, long long root, const long long *indptr,
    const int *indices, const double *values, long long seed, double *evals64, double *evecs64,
    float *evals_desc32, float *evecs_desc32, float *distance, float *pseudotime, int *same_component,
    long long *diagnostics, float *elapsed_ms) {
    cudaError_t e = cudaSetDevice(device);
    if (e) return -1000 - static_cast<int>(e);
    if (n < 2 || n_comps < 1 || n_dcs < 1 || root < 0 || root >= n) return kStatusInvalidArgument;
    const int k = static_cast<int>(n_comps < n - 1 ? n_comps : n - 1);
    if (n_dcs > k) return kStatusInvalidArgument;
    for (long long row = 0; row < n; ++row)
        if (indptr[row + 1] < indptr[row]) return kStatusInvalidArgument;
    const long long nnz = indptr[n];
    for (long long i = 0; i < nnz; ++i) if (indices[i] < 0 || indices[i] >= n) return kStatusInvalidArgument;
    DeviceBuffer d_indptr, d_indices, d_values, d_evals, d_evecs, d_ev32, d_vec32, d_dist, d_pt, d_parent,
        d_same, d_flag, d_max;
    if ((e = upload(d_indptr, indptr, n + 1)) || (e = upload(d_indices, indices, nnz)) ||
        (e = upload(d_values, values, nnz)) || (e = d_evals.alloc(8 * k)) || (e = d_evecs.alloc(8 * n * k)) ||
        (e = d_ev32.alloc(4 * k)) || (e = d_vec32.alloc(4 * n * k)) || (e = d_dist.alloc(4 * n)) ||
        (e = d_pt.alloc(4 * n)) || (e = d_parent.alloc(4 * n)) || (e = d_same.alloc(4 * n)) ||
        (e = d_flag.alloc(4)) || (e = d_max.alloc(4)))
        return -1000 - static_cast<int>(e);
    // Validation wrapper: allocations above are ordered on the legacy stream;
    // complete them before the non-blocking stream uses the memory.
    if ((e = cudaDeviceSynchronize())) return -1000 - static_cast<int>(e);
    cudaStream_t stream;
    if ((e = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking))) return -1000 - static_cast<int>(e);
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, stream);
    int status = arnaud_eigsh_device(stream, n, k, 0, 0, 0.0, d_indptr.as<long long>(), d_indices.as<int>(),
                                     d_values.as<double>(), nullptr, seed, d_evals.as<double>(),
                                     d_evecs.as<double>(), nullptr, diagnostics, 0, nullptr, nullptr, nullptr,
                                     nullptr, nullptr);
    int roots = 0;
    if (status == 0) {
        k_dpt_cast<<<grid_for(n * k), kThreads, 0, stream>>>(d_evals.as<double>(), d_evecs.as<double>(), n, k,
                                                              d_ev32.as<float>(), d_vec32.as<float>());
        k_components_init<<<grid_for(n), kThreads, 0, stream>>>(d_parent.as<int>(), n);
        for (int round = 0; round < 1000000; ++round) {
            int changed = 0;
            cudaMemsetAsync(d_flag.p, 0, 4, stream);
            k_components_hook<<<grid_for(n), kThreads, 0, stream>>>(d_indptr.as<long long>(), d_indices.as<int>(),
                                                                     d_parent.as<int>(), n, d_flag.as<int>());
            k_components_compress<<<grid_for(n), kThreads, 0, stream>>>(d_parent.as<int>(), n);
            cudaMemcpyAsync(&changed, d_flag.p, 4, cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            if (!changed) break;
        }
        cudaMemsetAsync(d_flag.p, 0, 4, stream);
        k_count_roots<<<grid_for(n), kThreads, 0, stream>>>(d_parent.as<int>(), n, d_flag.as<int>());
        cudaMemcpyAsync(&roots, d_flag.p, 4, cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        k_dpt_distance<<<grid_for(n), kThreads, 0, stream>>>(d_ev32.as<float>(), d_vec32.as<float>(),
                                                              d_parent.as<int>(), n, n_dcs, root, roots == 1,
                                                              d_dist.as<float>(), d_same.as<int>());
        cudaMemsetAsync(d_max.p, 0, 4, stream);
        k_dpt_max<<<256, kThreads, 0, stream>>>(d_dist.as<float>(), n, d_max.as<unsigned int>());
        k_dpt_normalize<<<grid_for(n), kThreads, 0, stream>>>(d_dist.as<float>(), n, d_max.as<unsigned int>(),
                                                               d_pt.as<float>());
        if ((e = cudaGetLastError())) status = -1000 - static_cast<int>(e);
    }
    cudaEventRecord(stop, stream);
    cudaEventSynchronize(stop);
    if (elapsed_ms) cudaEventElapsedTime(elapsed_ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    if (status == 0) {
        if ((e = cudaMemcpy(evals64, d_evals.p, 8 * k, cudaMemcpyDeviceToHost)) ||
            (e = cudaMemcpy(evecs64, d_evecs.p, 8 * n * k, cudaMemcpyDeviceToHost)) ||
            (e = cudaMemcpy(evals_desc32, d_ev32.p, 4 * k, cudaMemcpyDeviceToHost)) ||
            (e = cudaMemcpy(evecs_desc32, d_vec32.p, 4 * n * k, cudaMemcpyDeviceToHost)) ||
            (e = cudaMemcpy(distance, d_dist.p, 4 * n, cudaMemcpyDeviceToHost)) ||
            (e = cudaMemcpy(pseudotime, d_pt.p, 4 * n, cudaMemcpyDeviceToHost)) ||
            (same_component && (e = cudaMemcpy(same_component, d_same.p, 4 * n, cudaMemcpyDeviceToHost))))
            status = -1000 - static_cast<int>(e);
    }
    cudaStreamDestroy(stream);
    return status;
}
