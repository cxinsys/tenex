// Slingshot smoothing spline (df = 5), CUDA implementation.
//
// smoothing_spline_cuda, including generalized cross-validation (GCV). Bit-identical to
// smoothing_spline_host: the arithmetic is the shared header code (spline_*.h), with explicitly
// rounded intrinsics on the device and the same functions on the host, and every
// order-dependent accumulation is evaluated in the same order as on the host.
//
// Work that is parallel over the points, the pooled groups, the band entries or the
// coefficients runs in grid kernels. The long ordered chains (the extended-precision weight
// sum and mean of x, the binary64 df sum of every trial, the extended-precision df and the
// GCV sums) and the O(nk) band factorizations of the smoothing-parameter search run on one
// CPU core with the host code of the CPU path: one GPU thread runs such a chain far slower
// than a CPU core. Steps, all on the caller's stream:
//   1. check_kernel: input checks (flags and the count of positive weights, order-free).
//      x and w go to the host for the weight sum and the mean of x.
//   2. normalize_kernel: normalized weights, pooling codes and sort keys.
//   3. cub::DeviceRadixSort::SortPairs on (code key, index): a stable sort, so the result
//      is ordered by code and then by original index. Codes are monotone in x, hence the
//      groups of equal codes are contiguous and appear in increasing x, exactly as in the
//      stable sort by x of the host code, and the members of each group come out in
//      increasing original index (the summation order of the group sums).
//   4. boundary_kernel, cub::DeviceScan::ExclusiveSum and start_kernel: the group starts;
//      the group count nx goes to the host.
//   5. group_kernel and group_mean_kernel: representatives and group sums.
//   6. scale_kernel, knot_kernel, basis_kernel, penalty_kernel, first_point_kernel,
//      band_kernel and rhs_kernel: scaled points, knots, basis values, penalty, Gram and
//      penalty bands and right-hand sides (every entry adds its contributions in increasing
//      order, as on the host). The bands and right-hand sides go to the host.
//   7. The smoothing-parameter search on the host: per trial the band system, its Cholesky
//      factor and selected inverse on the host, the leverages on the device
//      (leverage_kernel), their ordered binary64 sum on the host.
//   8. The coefficients on the host; predict_kernel (grid over n x d).
// Host memory: 16 n bytes plus O(nk d) (host_staging.h).
//
// Build: nvcc -std=c++17 --fmad=false -DTNX_TRAJ_WITH_CUDA.
#include "smoothing_spline.h"

#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#include "../common/host_staging.h"
#include "spline_band.h"
#include "spline_bspline.h"
#include "spline_ext80.h"
#include "spline_internal.h"
#include "spline_pipeline.h"
#include "spline_parameter_search.h"
#include "kernel_code.h"

namespace tnx_traj::spline {
namespace {

using namespace detail;

constexpr int kThreads = 256;
// Up to this many pooled points the leverages (and GCV residuals) of the search trials are
// computed on the host: the host loop then costs less than a round trip to the device.
constexpr int64_t kHostTrialLimit = 16384;

// Device flags and counters (one small region, copied to the host).
struct DeviceFlags {
    int bad_x;          // a non-finite x or y
    int negative;       // a negative weight
    int has_nan;        // a NaN weight
    int weights_bad;    // normalized weights not all finite
    int interval_bad;   // prediction outside the evaluation intervals
    int pad;
    unsigned long long positive;  // number of positive weights
};

unsigned grid_for(int64_t count, int threads = kThreads) {
    const int64_t blocks = (count + threads - 1) / threads;
    return static_cast<unsigned>(blocks < 65535 ? blocks : 65535);
}

// Order-preserving key of a binary64 code value; -0 and +0 map to the same key (they
// are equal codes).
__device__ uint64_t sort_key_of(double v) {
    uint64_t b = to_bits(v == 0.0 ? 0.0 : v);
    return (b >> 63) ? ~b : (b | 0x8000000000000000ULL);
}

#define TNX_GRID_LOOP(index, count)                                                         \
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;     \
         index < (count); index += static_cast<int64_t>(gridDim.x) * blockDim.x)

// 1. Input checks (order of the reference, see smoothing_spline_host.cpp).
__global__ void check_kernel(const double* __restrict__ x, const double* __restrict__ y,
                             const double* __restrict__ w, int64_t n, int64_t d, DeviceFlags* flags) {
    int bad_x = 0, negative = 0, has_nan = 0;
    unsigned long long positive = 0;
    TNX_GRID_LOOP(i, n) {
        if (!is_finite(x[i])) bad_x = 1;
        const double wi = w[i];
        if (wi < 0.0) negative = 1;
        if (wi != wi) has_nan = 1;
        if (wi > 0.0) ++positive;
    }
    TNX_GRID_LOOP(k, n * d) {
        if (!is_finite(y[k])) bad_x = 1;
    }
    if (bad_x) atomicOr(&flags->bad_x, 1);
    if (negative) atomicOr(&flags->negative, 1);
    if (has_nan) atomicOr(&flags->has_nan, 1);
    if (positive) atomicAdd(&flags->positive, positive);  // integer count, order independent
}

// 2. Normalized weights, pooling codes and sort keys.
__global__ void normalize_kernel(const double* __restrict__ x, const double* __restrict__ w, int64_t n,
                                 double p_count, double total, double mean, double tolerance,
                                 double* __restrict__ wn, uint64_t* __restrict__ keys, int64_t* __restrict__ values,
                                 DeviceFlags* flags) {
    int bad = 0;
    TNX_GRID_LOOP(i, n) {
        const double v = div_rn(mul_rn(w[i], p_count), total);
        wn[i] = v;
        if (!is_finite(v)) bad = 1;
        keys[i] = sort_key_of(round_ties_even(div_rn(sub_rn(x[i], mean), tolerance)));
        values[i] = i;
    }
    if (bad) atomicOr(&flags->weights_bad, 1);
}

// 4. Group boundaries where the sorted code changes, and the group starts.
__global__ void boundary_kernel(const uint64_t* __restrict__ key, int64_t n, int* __restrict__ is_start) {
    TNX_GRID_LOOP(k, n) is_start[k] = (k == 0 || key[k] != key[k - 1]) ? 1 : 0;
}

__global__ void start_kernel(const int* __restrict__ is_start, const int* __restrict__ position, int64_t n,
                             int64_t* __restrict__ gstart, int64_t* __restrict__ nx_out) {
    TNX_GRID_LOOP(k, n) {
        if (is_start[k]) gstart[position[k]] = k;
        if (k == n - 1) {
            const int64_t nx = static_cast<int64_t>(position[k]) + is_start[k];
            gstart[nx] = n;
            *nx_out = nx;
        }
    }
}

// 5. Representatives (smallest x, earliest index among equal values) and group sums over
// the members in increasing original index.
__global__ void group_kernel(const double* __restrict__ x, const double* __restrict__ wn,
                             const int64_t* __restrict__ members, const int64_t* __restrict__ gstart, int64_t nx,
                             bool no_ties, double* __restrict__ unique_x, double* __restrict__ unique_w) {
    TNX_GRID_LOOP(g, nx) {
        const int64_t b0 = gstart[g], b1 = gstart[g + 1];
        double u = x[members[b0]];
        for (int64_t k = b0 + 1; k < b1; ++k) {
            const double v = x[members[k]];
            if (v < u) u = v;
        }
        unique_x[g] = u;
        double wg;
        if (no_ties) {
            wg = wn[members[b0]];
        } else if (b1 - b0 == 1) {
            wg = ext_sum_single(wn[members[b0]]);
        } else {
            ExtAccumulator acc;
            for (int64_t k = b0; k < b1; ++k) acc.add(wn[members[k]]);
            wg = acc.result_sum();
        }
        unique_w[g] = wg;
    }
}

__global__ void group_mean_kernel(const double* __restrict__ y, const double* __restrict__ wn,
                                  const int64_t* __restrict__ members, const int64_t* __restrict__ gstart,
                                  int64_t nx, int64_t d, bool no_ties, const double* __restrict__ unique_w,
                                  double* __restrict__ unique_mean_y) {
    TNX_GRID_LOOP(q, nx * d) {
        const int64_t g = q / d, c = q - g * d;
        const int64_t b0 = gstart[g], b1 = gstart[g + 1];
        double zg;
        if (no_ties) {
            const int64_t i = members[b0];
            zg = mul_rn(wn[i], y[i * d + c]);
        } else if (b1 - b0 == 1) {
            const int64_t i = members[b0];
            zg = ext_sum_single(mul_rn(wn[i], y[i * d + c]));
        } else {
            ExtAccumulator acc;
            for (int64_t k = b0; k < b1; ++k) {
                const int64_t i = members[k];
                acc.add(mul_rn(wn[i], y[i * d + c]));
            }
            zg = acc.result_sum();
        }
        const double wg = unique_w[g];
        unique_mean_y[g * d + c] = (wg > 0.0) ? div_rn(zg, wg) : div_rn(zg, 1.0);
    }
}

// 6. Scaled points, knots, basis values, penalty, bands and right-hand sides.
__global__ void scale_kernel(const double* __restrict__ unique_x, int64_t nx, double* __restrict__ xbar) {
    const double u0 = unique_x[0];
    const double rho = sub_rn(unique_x[nx - 1], u0);
    TNX_GRID_LOOP(g, nx) xbar[g] = div_rn(sub_rn(unique_x[g], u0), rho);
}

__global__ void knot_kernel(const double* __restrict__ xbar, int64_t nx, int64_t kinner, int64_t nk,
                            double* __restrict__ t) {
    TNX_GRID_LOOP(i, kinner + 6) {
        if (i < kinner) {
            t[3 + i] = xbar[knot_subscript(i, kinner, nx) - 1];
        } else {
            const int64_t e = i - kinner;  // 0..5: t[0..2] and t[nk+1..nk+3]
            if (e < 3) t[e] = xbar[0];
            else t[nk + 1 + (e - 3)] = xbar[nx - 1];
        }
    }
}

__global__ void basis_kernel(const double* __restrict__ t, int64_t nk, const double* __restrict__ xbar,
                             const double* __restrict__ unique_w, int64_t nx, double* __restrict__ omega,
                             double* __restrict__ sqrt_w, double* __restrict__ gram_basis,
                             int64_t* __restrict__ gram_beta, double* __restrict__ lev_basis,
                             int64_t* __restrict__ lev_beta) {
    TNX_GRID_LOOP(g, nx) {
        const double sq = sqrt_rn(unique_w[g]);
        omega[g] = mul_rn(sq, sq);
        sqrt_w[g] = sq;
        const int64_t l = span_index(t, nk, xbar[g]);
        bspline_values(t, l, xbar[g], &gram_basis[4 * g]);
        gram_beta[g] = l - 3;
        double coord;
        int64_t ll;
        leverage_point(t, nk, xbar[g], &coord, &ll);
        bspline_values(t, ll, coord, &lev_basis[4 * g]);
        lev_beta[g] = ll - 3;
    }
}

// Second derivatives at both ends of every knot interval.
__global__ void penalty_kernel(const double* __restrict__ t, int64_t nk, double* __restrict__ pen_h,
                               double* __restrict__ pen_left, double* __restrict__ pen_right) {
    TNX_GRID_LOOP(index, nk - 3) {
        const int64_t sigma = 3 + index;
        double left[4], right[4];
        const double h = penalty_interval_derivs(t, sigma, left, right);
        pen_h[sigma] = h;
        for (int a = 0; a < 4; ++a) {
            pen_left[4 * sigma + a] = left[a];
            pen_right[4 * sigma + a] = right[a];
        }
    }
}

// first_point[j] = first pooled point whose basis starts at or after j.
__global__ void first_point_kernel(const int64_t* __restrict__ gram_beta, int64_t nx, int64_t nk,
                                   int64_t* __restrict__ first_point) {
    TNX_GRID_LOOP(j, nk + 1) {
        int64_t lo = 0, hi = nx;
        while (lo < hi) {
            const int64_t mid = lo + (hi - lo) / 2;
            if (gram_beta[mid] < j) lo = mid + 1;
            else hi = mid;
        }
        first_point[j] = lo;
    }
}

// Gram and penalty bands: one thread per band entry (j, j + k), contributions in increasing
// point order (Gram) and increasing interval order (penalty), as on the host.
__global__ void band_kernel(const int64_t* __restrict__ first_point, const int64_t* __restrict__ gram_beta,
                            const double* __restrict__ gram_basis, const double* __restrict__ omega,
                            const double* __restrict__ pen_h, const double* __restrict__ pen_left,
                            const double* __restrict__ pen_right, int64_t nk, double* __restrict__ gram,
                            double* __restrict__ pen) {
    TNX_GRID_LOOP(q, 4 * nk) {
        const int64_t k = q / nk, j = q - k * nk;
        double gsum = 0.0, psum = 0.0;
        if (j + k < nk) {
            const int64_t lo_beta = (j + k - 3 > 0) ? j + k - 3 : 0;
            for (int64_t g = first_point[lo_beta]; g < first_point[j + 1]; ++g) {
                const int64_t beta = gram_beta[g];
                const int a = static_cast<int>(j - beta), e = static_cast<int>(j + k - beta);
                const double* b = &gram_basis[4 * g];
                const double v = (k == 0) ? mul_rn(omega[g], mul_rn(b[a], b[a])) : mul_rn(mul_rn(omega[g], b[a]), b[e]);
                gsum = add_rn(gsum, v);
            }
            const int64_t s_lo = (j + k > 3) ? j + k : 3;
            const int64_t s_hi = (j + 3 < nk - 1) ? j + 3 : nk - 1;
            for (int64_t sigma = s_lo; sigma <= s_hi; ++sigma) {
                const double h = pen_h[sigma];
                if (!(h > 0.0)) continue;
                const int a = static_cast<int>(j - (sigma - 3)), e = a + static_cast<int>(k);
                psum = add_rn(psum, penalty_pair(h, &pen_left[4 * sigma], &pen_right[4 * sigma], a, e));
            }
        }
        gram[q] = gsum;
        pen[q] = psum;
    }
}

// Right-hand sides, one thread per (coefficient, column).
__global__ void rhs_kernel(const int64_t* __restrict__ first_point, const int64_t* __restrict__ gram_beta,
                           const double* __restrict__ gram_basis, const double* __restrict__ omega,
                           const double* __restrict__ unique_mean_y, int64_t nk, int64_t d,
                           double* __restrict__ rhs) {
    TNX_GRID_LOOP(q, nk * d) {
        const int64_t j = q / d, c = q - j * d;
        const int64_t lo_beta = (j - 3 > 0) ? j - 3 : 0;
        double acc = 0.0;
        for (int64_t g = first_point[lo_beta]; g < first_point[j + 1]; ++g) {
            const int a = static_cast<int>(j - gram_beta[g]);
            const double wy = mul_rn(omega[g], unique_mean_y[g * d + c]);
            acc = add_rn(acc, mul_rn(wy, gram_basis[4 * g + a]));
        }
        rhs[q] = acc;
    }
}

// 7. Leverages of one trial, before their ordered sum; with GCV also the fitted values at the
// pooled points of the trial coefficients z and the squared weighted residuals of column c.
__global__ void leverage_kernel(const double* __restrict__ sel, int64_t nk, const int64_t* __restrict__ lev_beta,
                                const double* __restrict__ lev_basis, const double* __restrict__ omega,
                                int64_t nx, double* __restrict__ lev) {
    TNX_GRID_LOOP(g, nx)
        lev[g] = mul_rn(leverage_quadratic_form(sel, nk, lev_beta[g], &lev_basis[4 * g]), omega[g]);
}

__global__ void residual_kernel(const double* __restrict__ t, int64_t nk, const double* __restrict__ z,
                                const double* __restrict__ xbar, const double* __restrict__ unique_mean_y,
                                const double* __restrict__ sqrt_w, int64_t nx, int64_t d, int64_t c,
                                double* __restrict__ squared) {
    TNX_GRID_LOOP(g, nx) {
        const int64_t iota = evaluation_interval(t, nk, xbar[g]);
        const double fit = spline_evaluate(t, z, 1, iota, xbar[g], 0);
        const double res = mul_rn(sub_rn(unique_mean_y[g * d + c], fit), sqrt_w[g]);
        squared[g] = mul_rn(res, res);
    }
}

// GCV: residual-sum term of each group for column c (the group sum of w y^2 minus W ybar^2).
__global__ void gcv_term_kernel(const double* __restrict__ y, const double* __restrict__ wn,
                                const int64_t* __restrict__ members, const int64_t* __restrict__ gstart,
                                int64_t nx, int64_t d, int64_t c, bool no_ties, const double* __restrict__ unique_w,
                                const double* __restrict__ unique_mean_y, double* __restrict__ term) {
    TNX_GRID_LOOP(g, nx) {
        const int64_t b0 = gstart[g], b1 = gstart[g + 1];
        double qg;
        if (no_ties) {
            const int64_t i = members[b0];
            qg = mul_rn(wn[i], mul_rn(y[i * d + c], y[i * d + c]));
        } else if (b1 - b0 == 1) {
            const int64_t i = members[b0];
            qg = ext_sum_single(mul_rn(wn[i], mul_rn(y[i * d + c], y[i * d + c])));
        } else {
            ExtAccumulator acc;
            for (int64_t k = b0; k < b1; ++k) {
                const int64_t i = members[k];
                acc.add(mul_rn(wn[i], mul_rn(y[i * d + c], y[i * d + c])));
            }
            qg = acc.result_sum();
        }
        const double yb = unique_mean_y[g * d + c];
        term[g] = sub_rn(qg, mul_rn(unique_w[g], mul_rn(yb, yb)));
    }
}

// 8. Prediction at every input x, one thread per (point, column).
__global__ void predict_kernel(const double* __restrict__ x, int64_t n, int64_t d, const double* __restrict__ t,
                               int64_t nk, const double* __restrict__ coef, double u0, double rho,
                               double* __restrict__ fitted, DeviceFlags* flags) {
    TNX_GRID_LOOP(q, n * d) {
        const int64_t i = q / d, c = q - i * d;
        const double xi = div_rn(sub_rn(x[i], u0), rho);
        if (xi > 1.0) {
            const int64_t iota_one = evaluation_interval(t, nk, 1.0);
            if (iota_one < 0) {
                atomicOr(&flags->interval_bad, 1);
                continue;
            }
            const double s1 = spline_evaluate(t, coef + c, d, iota_one, 1.0, 0);
            const double d1 = spline_evaluate(t, coef + c, d, iota_one, 1.0, 1);
            fitted[q] = extrapolate_right(s1, d1, rho, xi);
            continue;
        }
        const int64_t iota = evaluation_interval(t, nk, xi);
        if (iota < 0) {
            atomicOr(&flags->interval_bad, 1);
            continue;
        }
        fitted[q] = spline_evaluate(t, coef + c, d, iota, xi, 0);
    }
}

#undef TNX_GRID_LOOP

// One device allocation from the caller's allocator, carved into aligned pieces.
class DeviceArena {
public:
    DeviceArena(const DeviceAllocator& allocator, cudaStream_t stream) : allocator_(allocator), stream_(stream) {}
    ~DeviceArena() {
        if (base_ != nullptr) allocator_.release(base_, stream_, allocator_.context);
    }
    DeviceArena(const DeviceArena&) = delete;
    DeviceArena& operator=(const DeviceArena&) = delete;
    template <typename T>
    void reserve(int64_t count) {
        size_ += round_up(static_cast<size_t>(count > 0 ? count : 1) * sizeof(T));
    }
    void reserve_bytes(size_t bytes) { size_ += round_up(bytes > 0 ? bytes : 1); }
    bool allocate() {
        base_ = static_cast<char*>(allocator_.allocate(size_, stream_, allocator_.context));
        return base_ != nullptr;
    }
    template <typename T>
    T* take(int64_t count) {
        T* pointer = reinterpret_cast<T*>(base_ + offset_);
        offset_ += round_up(static_cast<size_t>(count > 0 ? count : 1) * sizeof(T));
        return pointer;
    }
    void* take_bytes(size_t bytes) {
        void* pointer = base_ + offset_;
        offset_ += round_up(bytes > 0 ? bytes : 1);
        return pointer;
    }

private:
    static size_t round_up(size_t bytes) { return (bytes + 255) & ~static_cast<size_t>(255); }
    const DeviceAllocator& allocator_;
    cudaStream_t stream_;
    char* base_ = nullptr;
    size_t size_ = 0;
    size_t offset_ = 0;
};

// The pieces of the device workspace of smoothing_spline_cuda_impl for n points, d responses, kmax knots and the cub
// buffer of cub_bytes, in the order in which it takes them.
template <class W>
void reserve_spline(W& arena, int64_t n, int64_t d, int64_t kmax, size_t cub_bytes) {
    arena.template reserve<DeviceFlags>(1);
    arena.template reserve<int64_t>(1);       // nx
    for (int i = 0; i < 5; ++i) arena.template reserve<double>(n);   // wn, unique_x, unique_w, xbar, omega
    arena.template reserve<double>(n);        // sqrt_w
    arena.template reserve<double>(n);        // lev (and GCV squared residuals)
    arena.template reserve<double>(n);        // GCV terms
    arena.template reserve<double>(n * d);    // unique_mean_y
    arena.template reserve<uint64_t>(n);      // keys_in
    arena.template reserve<uint64_t>(n);      // keys_out
    arena.template reserve<int64_t>(n);       // vals_in
    arena.template reserve<int64_t>(n);       // members
    arena.template reserve<int>(n);           // is_start
    arena.template reserve<int>(n);           // position
    arena.template reserve<int64_t>(n + 1);   // gstart
    arena.template reserve<int64_t>(n);       // gram_beta
    arena.template reserve<int64_t>(n);       // lev_beta
    arena.template reserve<double>(4 * n);    // gram_basis
    arena.template reserve<double>(4 * n);    // lev_basis
    arena.template reserve<double>(kmax + 4); // knots
    arena.template reserve<int64_t>(kmax + 1);  // first_point
    for (int i = 0; i < 6; ++i) arena.template reserve<double>(4 * kmax);  // gram, pen, pen_left, pen_right, sel, pen_h
    arena.template reserve<double>(kmax * d + kmax);  // coef (and GCV trial coefficients)
    arena.reserve_bytes(cub_bytes);
}

// The knots and the cub buffer of a fit of n points (host-side queries of cub, no device work).
cudaError_t plan_spline(int64_t n, bool all_knots, cudaStream_t stream, int64_t* kmax, size_t* cub_bytes) {
    int64_t kinner_max = all_knots ? n : inner_knot_count(n);
    if (kinner_max < 0) kinner_max = largest_inner_knot_count();
    *kmax = kinner_max + 2;
    size_t sort_bytes = 0, scan_bytes = 0;
    cudaError_t e = cub::DeviceRadixSort::SortPairs(
        nullptr, sort_bytes, static_cast<const uint64_t*>(nullptr), static_cast<uint64_t*>(nullptr),
        static_cast<const int64_t*>(nullptr), static_cast<int64_t*>(nullptr), static_cast<int>(n), 0, 64, stream);
    if (e != cudaSuccess) return e;
    e = cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, static_cast<const int*>(nullptr),
                                      static_cast<int*>(nullptr), static_cast<int>(n), stream);
    *cub_bytes = std::max(sort_bytes, scan_bytes);
    return e;
}

// The bytes of a workspace (the rounding of DeviceArena, no allocation).
struct ArenaBytes {
    size_t size = 0;
    template <typename T>
    void reserve(int64_t count) { reserve_bytes(static_cast<size_t>(count > 0 ? count : 1) * sizeof(T)); }
    void reserve_bytes(size_t bytes) { size += ((bytes > 0 ? bytes : 1) + 255) & ~static_cast<size_t>(255); }
};

TENEX_KERNEL_CODE_MODULE(check_kernel);   // (the module of this file, for the preload of its code, kernel_code.h)
}  // namespace

Status smoothing_spline_workspace_bytes(int64_t n, int64_t d, int64_t* bytes) {
    try {
        if (n < 1 || d < 1 || n > static_cast<int64_t>(INT32_MAX) || bytes == nullptr) return Status::invalid_argument;
        int64_t kmax = 0;
        size_t cub_bytes = 0;
        if (plan_spline(n, false, nullptr, &kmax, &cub_bytes) != cudaSuccess) return Status::cuda_error;
        ArenaBytes count;
        reserve_spline(count, n, d, kmax, cub_bytes);
        *bytes = static_cast<int64_t>(count.size);
        return Status::ok;
    } catch (...) {
        return Status::internal_error;
    }
}

namespace detail {

Status smoothing_spline_cuda_impl(const double* lambda, const double* y, const double* w, int64_t n, int64_t d,
                               const Options& options, const InternalOptions& internal, double* fitted,
                               cudaStream_t stream, const DeviceAllocator& allocator, FitDetails* details,
                               Diagnostics* diagnostics, std::vector<FitDetails>* column_details) {
    try {
        if (diagnostics != nullptr) {
            diagnostics->message.clear();
            diagnostics->warnings.clear();
        }
        if (details != nullptr) *details = FitDetails();
        if (column_details != nullptr) column_details->clear();
        if (!valid_arguments(lambda, y, w, n, d, fitted, options) || allocator.allocate == nullptr ||
            allocator.release == nullptr || n > static_cast<int64_t>(INT32_MAX)) {
            if (diagnostics != nullptr) diagnostics->message = SPLINE_MSG_INVALID_ARGUMENT;
            return Status::invalid_argument;
        }
        const double* x = lambda;
        auto fail = [diagnostics](Status status, const char* message) {
            if (diagnostics != nullptr) diagnostics->message = message;
            return status;
        };
        auto cuda_failure = [diagnostics](cudaError_t e) {
            if (diagnostics != nullptr) diagnostics->message = std::string("CUDA error: ") + cudaGetErrorString(e);
            return Status::cuda_error;
        };
        // Knots and CUB temporary storage (host-side queries, no device work).
        int64_t kmax = 0;
        size_t cub_bytes = 0;
        cudaError_t e = plan_spline(n, internal.all_knots, stream, &kmax, &cub_bytes);
        if (e != cudaSuccess) return cuda_failure(e);
        const size_t sort_bytes = cub_bytes, scan_bytes = cub_bytes;

        DeviceArena arena(allocator, stream);
        reserve_spline(arena, n, d, kmax, cub_bytes);
        if (!arena.allocate()) {
            if (diagnostics != nullptr) diagnostics->message = "the device workspace could not be allocated";
            return Status::out_of_memory;
        }
        DeviceFlags* dflags = arena.take<DeviceFlags>(1);
        int64_t* dnx = arena.take<int64_t>(1);
        double* wn = arena.take<double>(n);
        double* unique_x = arena.take<double>(n);
        double* unique_w = arena.take<double>(n);
        double* xbar = arena.take<double>(n);
        double* omega = arena.take<double>(n);
        double* sqrt_w = arena.take<double>(n);
        double* dlev = arena.take<double>(n);
        double* dterm = arena.take<double>(n);
        double* unique_mean_y = arena.take<double>(n * d);
        uint64_t* keys_in = arena.take<uint64_t>(n);
        uint64_t* keys_out = arena.take<uint64_t>(n);
        int64_t* vals_in = arena.take<int64_t>(n);
        int64_t* members = arena.take<int64_t>(n);
        int* is_start = arena.take<int>(n);
        int* position = arena.take<int>(n);
        int64_t* gstart = arena.take<int64_t>(n + 1);
        int64_t* gram_beta = arena.take<int64_t>(n);
        int64_t* lev_beta = arena.take<int64_t>(n);
        double* gram_basis = arena.take<double>(4 * n);
        double* lev_basis = arena.take<double>(4 * n);
        double* t = arena.take<double>(kmax + 4);
        int64_t* first_point = arena.take<int64_t>(kmax + 1);
        double* dgram = arena.take<double>(4 * kmax);
        double* dpen = arena.take<double>(4 * kmax);
        double* pen_left = arena.take<double>(4 * kmax);
        double* pen_right = arena.take<double>(4 * kmax);
        double* dsel = arena.take<double>(4 * kmax);
        double* pen_h = arena.take<double>(4 * kmax);
        double* dcoef = arena.take<double>(kmax * d + kmax);
        double* dz = dcoef + kmax * d;
        void* cub_temp = arena.take_bytes(std::max(sort_bytes, scan_bytes));

        // Host memory: x and w, later the leverages (and the GCV terms and residuals); then
        // the small arrays copied in either direction.
        const size_t vector_bytes = static_cast<size_t>(n) * sizeof(double);
        const size_t small_doubles = static_cast<size_t>(4 * kmax * 3 + kmax * d + kmax + 16);
        HostStaging host(allocator, stream, 2 * vector_bytes + small_doubles * sizeof(double) + 64);
        if (!host.valid()) return Status::cuda_error;
        double* hx = host.at<double>();
        double* hw = host.at<double>(vector_bytes);
        DeviceFlags* hflags = host.at<DeviceFlags>(2 * vector_bytes);
        double* hsmall = host.at<double>(2 * vector_bytes + 64);
        double* hgram = hsmall;                  // 4 kmax
        double* hpen = hgram + 4 * kmax;          // 4 kmax
        double* hsel = hpen + 4 * kmax;           // 4 kmax
        double* hcoef = hsel + 4 * kmax;          // kmax d (right-hand sides, then coefficients)
        double* hz = hcoef + kmax * d;            // kmax
        double* hscalars = hz + kmax;             // 16: nx, u0, last unique x

        auto copy = [stream](void* to, const void* from, size_t bytes, cudaMemcpyKind kind) {
            return cudaMemcpyAsync(to, from, bytes, kind, stream);
        };
        auto sync = [stream]() {
            const cudaError_t launched = cudaGetLastError();
            if (launched != cudaSuccess) return launched;
            return cudaStreamSynchronize(stream);
        };
#define TNX_CUDA_TRY(call)                         \
    do {                                           \
        const cudaError_t status_ = (call);        \
        if (status_ != cudaSuccess) return cuda_failure(status_); \
    } while (0)

        // 1. Input checks; x and w to the host.
        TNX_CUDA_TRY(cudaMemsetAsync(dflags, 0, sizeof(DeviceFlags), stream));
        check_kernel<<<grid_for(n), kThreads, 0, stream>>>(x, y, w, n, d, dflags);
        TNX_CUDA_TRY(copy(hflags, dflags, sizeof(DeviceFlags), cudaMemcpyDeviceToHost));
        TNX_CUDA_TRY(copy(hx, x, vector_bytes, cudaMemcpyDeviceToHost));
        TNX_CUDA_TRY(copy(hw, w, vector_bytes, cudaMemcpyDeviceToHost));
        TNX_CUDA_TRY(sync());
        if (hflags->bad_x) return fail(Status::reference_error, SPLINE_MSG_NONFINITE);
        if (hflags->negative) return fail(Status::reference_error, SPLINE_MSG_NEGATIVE_WEIGHT);
        if (hflags->has_nan) return fail(Status::reference_error, SPLINE_MSG_NAN_WEIGHT);
        if (hflags->positive == 0) return fail(Status::reference_error, SPLINE_MSG_NO_POSITIVE_WEIGHT);
        // Weight sum and mean of x (ordered extended-precision sums, host code of the CPU path).
        ExtAccumulator wsum;
        for (int64_t i = 0; i < n; ++i) wsum.add(hw[i]);
        const double s_total = wsum.result_sum();
        const double p_count = static_cast<double>(hflags->positive);
        const double mean_x = ext_mean(n, [hx](int64_t i) { return hx[i]; });

        // 2.-4. Normalized weights and codes, stable sort, group starts.
        normalize_kernel<<<grid_for(n), kThreads, 0, stream>>>(x, w, n, p_count, s_total, mean_x,
                                                              options.pooling_tolerance, wn, keys_in, vals_in, dflags);
        size_t temp = sort_bytes;
        TNX_CUDA_TRY(cub::DeviceRadixSort::SortPairs(cub_temp, temp, keys_in, keys_out, vals_in, members,
                                                     static_cast<int>(n), 0, 64, stream));
        boundary_kernel<<<grid_for(n), kThreads, 0, stream>>>(keys_out, n, is_start);
        temp = scan_bytes;
        TNX_CUDA_TRY(cub::DeviceScan::ExclusiveSum(cub_temp, temp, is_start, position, static_cast<int>(n), stream));
        start_kernel<<<grid_for(n), kThreads, 0, stream>>>(is_start, position, n, gstart, dnx);
        TNX_CUDA_TRY(copy(hflags, dflags, sizeof(DeviceFlags), cudaMemcpyDeviceToHost));
        TNX_CUDA_TRY(copy(hscalars, dnx, sizeof(int64_t), cudaMemcpyDeviceToHost));
        TNX_CUDA_TRY(sync());
        int64_t nx = 0;
        std::memcpy(&nx, hscalars, sizeof nx);
        if (nx < 4) return fail(Status::reference_error, SPLINE_MSG_FEW_UNIQUE);
        if (hflags->weights_bad) return fail(Status::reference_error, SPLINE_MSG_FOREIGN_NONFINITE);
        const bool gcv = options.target_df > static_cast<double>(nx);
        if (gcv && !options.allow_gcv) return fail(Status::unsupported, SPLINE_MSG_GCV_DISABLED);
        if (gcv && d == 0) return fail(Status::unsupported, SPLINE_MSG_GCV_NO_COLUMN);
        const int64_t kinner = internal.all_knots ? nx : inner_knot_count(nx);
        if (kinner < 0) return fail(Status::unsupported, SPLINE_MSG_KNOT_COUNT);
        const int64_t nk = kinner + 2;
        const bool no_ties = (nx == n);

        // 5.-6. Groups, scaled points, knots, basis, penalty, bands, right-hand sides.
        group_kernel<<<grid_for(nx), kThreads, 0, stream>>>(x, wn, members, gstart, nx, no_ties, unique_x, unique_w);
        if (d > 0)
            group_mean_kernel<<<grid_for(nx * d), kThreads, 0, stream>>>(y, wn, members, gstart, nx, d, no_ties,
                                                                         unique_w, unique_mean_y);
        scale_kernel<<<grid_for(nx), kThreads, 0, stream>>>(unique_x, nx, xbar);
        knot_kernel<<<grid_for(kinner + 6), kThreads, 0, stream>>>(xbar, nx, kinner, nk, t);
        basis_kernel<<<grid_for(nx), kThreads, 0, stream>>>(t, nk, xbar, unique_w, nx, omega, sqrt_w, gram_basis,
                                                           gram_beta, lev_basis, lev_beta);
        penalty_kernel<<<grid_for(nk - 3), kThreads, 0, stream>>>(t, nk, pen_h, pen_left, pen_right);
        first_point_kernel<<<grid_for(nk + 1), kThreads, 0, stream>>>(gram_beta, nx, nk, first_point);
        band_kernel<<<grid_for(4 * nk, 64), 64, 0, stream>>>(first_point, gram_beta, gram_basis, omega, pen_h, pen_left,
                                                         pen_right, nk, dgram, dpen);
        if (d > 0)
            rhs_kernel<<<grid_for(nk * d, 64), 64, 0, stream>>>(first_point, gram_beta, gram_basis, omega, unique_mean_y,
                                                            nk, d, dcoef);
        TNX_CUDA_TRY(copy(hgram, dgram, 4 * nk * sizeof(double), cudaMemcpyDeviceToHost));
        TNX_CUDA_TRY(copy(hpen, dpen, 4 * nk * sizeof(double), cudaMemcpyDeviceToHost));
        if (d > 0) TNX_CUDA_TRY(copy(hcoef, dcoef, nk * d * sizeof(double), cudaMemcpyDeviceToHost));
        TNX_CUDA_TRY(copy(hscalars + 1, unique_x, sizeof(double), cudaMemcpyDeviceToHost));
        TNX_CUDA_TRY(copy(hscalars + 2, unique_x + (nx - 1), sizeof(double), cudaMemcpyDeviceToHost));
        // Few pooled points: the data of the trials go to the host once.
        const bool host_trials = nx <= kHostTrialLimit;
        std::vector<double> h_lev_basis, h_omega, h_xbar, h_mean_y, h_sqrt_w, h_knots;
        std::vector<int64_t> h_lev_beta;
        if (host_trials) {
            h_lev_basis.resize(4 * nx);
            h_omega.resize(nx);
            h_lev_beta.resize(nx);
            TNX_CUDA_TRY(copy(h_lev_basis.data(), lev_basis, 4 * nx * sizeof(double), cudaMemcpyDeviceToHost));
            TNX_CUDA_TRY(copy(h_omega.data(), omega, nx * sizeof(double), cudaMemcpyDeviceToHost));
            TNX_CUDA_TRY(copy(h_lev_beta.data(), lev_beta, nx * sizeof(int64_t), cudaMemcpyDeviceToHost));
            if (gcv) {
                h_xbar.resize(nx);
                h_mean_y.resize(nx * d);
                h_sqrt_w.resize(nx);
                h_knots.resize(nk + 4);
                TNX_CUDA_TRY(copy(h_xbar.data(), xbar, nx * sizeof(double), cudaMemcpyDeviceToHost));
                TNX_CUDA_TRY(copy(h_mean_y.data(), unique_mean_y, nx * d * sizeof(double), cudaMemcpyDeviceToHost));
                TNX_CUDA_TRY(copy(h_sqrt_w.data(), sqrt_w, nx * sizeof(double), cudaMemcpyDeviceToHost));
                TNX_CUDA_TRY(copy(h_knots.data(), t, (nk + 4) * sizeof(double), cudaMemcpyDeviceToHost));
            }
        }
        TNX_CUDA_TRY(sync());
        const double u0 = hscalars[1];
        const double rho = sub_rn(hscalars[2], u0);

        // Trace ratio (host, as the CPU path).
        double tg = 0.0, tp = 0.0;
        for (int64_t j = 2; j <= nk - 4; ++j) {
            tg = add_rn(tg, hgram[j]);
            tp = add_rn(tp, hpen[j]);
        }
        const double ratio = div_rn(tg, tp);
        if (!(ratio > 0.0) || !is_finite(ratio)) return fail(Status::unsupported, SPLINE_MSG_RATIO);

        // 7. Smoothing-parameter search on the host, leverages on the device.
        std::vector<double> sys(4 * nk), fac(4 * nk), lev;
        std::fill(hsel, hsel + 4 * nk, 0.0);
        double last_lambda = 0.0;
        cudaError_t trial_error = cudaSuccess;
        // GCV state of the column being searched.
        int64_t gcv_column = 0;
        double y_rss = 0.0, wsum_omega = 0.0;
        double gcv_rss = 0.0;
        double* hlev = hx;          // nx leverages of a trial
        double* hsquared = hw;      // nx squared residuals of a GCV trial
        auto factor_and_df = [&](double spar, double* df_out) -> bool {
            const double lam = lambda_of_spar(ratio, spar);
            for (int64_t k = 0; k < 4 * nk; ++k) sys[k] = add_rn(hgram[k], mul_rn(lam, hpen[k]));
            last_lambda = lam;
            if (!band_cholesky(sys.data(), fac.data(), nk)) return false;
            band_selected_inverse(fac.data(), hsel, nk);
            if (gcv) {
                // Coefficients of the trial for column gcv_column (the criterion of the host code).
                for (int64_t j = 0; j < nk; ++j) hz[j] = hcoef[j * d + gcv_column];
                band_solve(fac.data(), nk, hz, 1);
            }
            if (host_trials) {
                for (int64_t g = 0; g < nx; ++g)
                    hlev[g] = mul_rn(leverage_quadratic_form(hsel, nk, h_lev_beta[g], &h_lev_basis[4 * g]), h_omega[g]);
                if (gcv) {
                    for (int64_t g = 0; g < nx; ++g) {
                        const int64_t iota = evaluation_interval(h_knots.data(), nk, h_xbar[g]);
                        const double fit = spline_evaluate(h_knots.data(), hz, 1, iota, h_xbar[g], 0);
                        const double res = mul_rn(sub_rn(h_mean_y[g * d + gcv_column], fit), h_sqrt_w[g]);
                        hsquared[g] = mul_rn(res, res);
                    }
                }
            } else {
                trial_error = copy(dsel, hsel, 4 * nk * sizeof(double), cudaMemcpyHostToDevice);
                if (trial_error != cudaSuccess) return false;
                leverage_kernel<<<grid_for(nx), kThreads, 0, stream>>>(dsel, nk, lev_beta, lev_basis, omega, nx, dlev);
                trial_error = copy(hlev, dlev, static_cast<size_t>(nx) * sizeof(double), cudaMemcpyDeviceToHost);
                if (trial_error != cudaSuccess) return false;
                if (gcv) {
                    trial_error = copy(dz, hz, nk * sizeof(double), cudaMemcpyHostToDevice);
                    if (trial_error != cudaSuccess) return false;
                    residual_kernel<<<grid_for(nx), kThreads, 0, stream>>>(t, nk, dz, xbar, unique_mean_y, sqrt_w, nx,
                                                                           d, gcv_column, dterm);
                    trial_error =
                        copy(hsquared, dterm, static_cast<size_t>(nx) * sizeof(double), cudaMemcpyDeviceToHost);
                    if (trial_error != cudaSuccess) return false;
                }
                trial_error = sync();
                if (trial_error != cudaSuccess) return false;
            }
            double df = 0.0;
            for (int64_t g = 0; g < nx; ++g) df = add_rn(df, hlev[g]);
            if (gcv) {
                double rss = y_rss;
                for (int64_t g = 0; g < nx; ++g) rss = add_rn(rss, hsquared[g]);
                gcv_rss = rss;
            }
            *df_out = df;
            return true;
        };
        auto search_with = [&](ParameterSearch& search, auto&& criterion) -> const char* {
            double df_trial;
            if (!factor_and_df(search.begin(k_search_pass_limit), &df_trial)) return SPLINE_MSG_FACTORIZATION;
            search.first_value(criterion(df_trial));
            double next = 0.0;
            while (search.advance(&next)) {
                if (!factor_and_df(next, &df_trial)) return SPLINE_MSG_FACTORIZATION;
                search.trial_value(criterion(df_trial));
            }
            return search.failed() ? SPLINE_MSG_CRITERION : nullptr;
        };
        auto lev_ext_sum = [](const std::vector<double>& v) {
            ExtAccumulator acc;
            for (double term : v) acc.add(term);
            return acc.result_sum();
        };

        ParameterSearch result_search{};
        double result_lambda = 0.0;
        std::vector<double> result_lev;
        std::vector<ColumnSearch> col_search;
        const bool want_columns = column_details != nullptr;
        auto record = [&](const ParameterSearch& sr, double lam, const std::vector<double>& lv) {
            ColumnSearch cs;
            cs.spar = sr.best_point();
            cs.criterion_value = sr.best_value();
            cs.lambda = lam;
            cs.iterations = sr.passes();
            cs.lev = lv;
            cs.df = lev_ext_sum(lv);
            col_search.push_back(std::move(cs));
        };
        if (!gcv) {
            const char* failure =
                search_with(result_search, [&](double df) { return criterion_of_df(options.target_df, df); });
            if (trial_error != cudaSuccess) return cuda_failure(trial_error);
            if (failure != nullptr) return fail(Status::unsupported, failure);
            lev.assign(hlev, hlev + nx);  // leverages of the last trial
            // Coefficients from the factor of the last trial.
            for (int64_t c = 0; c < d; ++c) band_solve(fac.data(), nk, hcoef + c, d);
            result_lambda = last_lambda;
            result_lev = lev;
            if (want_columns)
                for (int64_t c = 0; c < d; ++c) record(result_search, result_lambda, result_lev);
        } else {
            // GCV: one search per data column with the GCV criterion; hcoef keeps the
            // right-hand sides, the coefficients of the last trials are collected in coef.
            std::vector<double> coef(hcoef, hcoef + nk * d);
            TNX_CUDA_TRY(copy(hlev, omega, static_cast<size_t>(nx) * sizeof(double), cudaMemcpyDeviceToHost));
            TNX_CUDA_TRY(sync());
            for (int64_t g = 0; g < nx; ++g) wsum_omega = add_rn(wsum_omega, hlev[g]);
            for (int64_t c = 0; c < d; ++c) {
                gcv_column = c;
                gcv_term_kernel<<<grid_for(nx), kThreads, 0, stream>>>(y, wn, members, gstart, nx, d, c, no_ties,
                                                                       unique_w, unique_mean_y, dterm);
                TNX_CUDA_TRY(copy(hsquared, dterm, static_cast<size_t>(nx) * sizeof(double), cudaMemcpyDeviceToHost));
                TNX_CUDA_TRY(sync());
                ExtAccumulator ysum;
                for (int64_t g = 0; g < nx; ++g) ysum.add(hsquared[g]);
                y_rss = ysum.result_sum();
                auto gcv_criterion = [&](double df) {
                    const double den = sub_rn(1.0, div_rn(df, wsum_omega));
                    return div_rn(div_rn(gcv_rss, wsum_omega), mul_rn(den, den));
                };
                ParameterSearch search{};
                const char* failure = search_with(search, gcv_criterion);
                if (trial_error != cudaSuccess) return cuda_failure(trial_error);
                if (failure != nullptr) return fail(Status::unsupported, failure);
                lev.assign(hlev, hlev + nx);  // leverages of the last trial
                for (int64_t j = 0; j < nk; ++j) coef[j * d + c] = hz[j];  // last trial
                if (want_columns) record(search, last_lambda, lev);
                if (c == 0) {
                    result_search = search;
                    result_lambda = last_lambda;
                    result_lev = lev;
                }
            }
            std::copy(coef.begin(), coef.end(), hcoef);
        }

        // 8. Prediction at every input x.
        if (d > 0) {
            TNX_CUDA_TRY(copy(dcoef, hcoef, nk * d * sizeof(double), cudaMemcpyHostToDevice));
            const int64_t total = n * d;
            predict_kernel<<<grid_for(total), kThreads, 0, stream>>>(x, n, d, t, nk, dcoef, u0, rho, fitted, dflags);
            TNX_CUDA_TRY(copy(hflags, dflags, sizeof(DeviceFlags), cudaMemcpyDeviceToHost));
        }
        FitDetails local;
        const bool want = details != nullptr || want_columns;
        if (want) {
            local.unique_x.resize(nx);
            local.unique_w.resize(nx);
            local.unique_mean_y.resize(static_cast<size_t>(nx * d));
            local.knots.resize(nk + 4);
            TNX_CUDA_TRY(copy(local.unique_x.data(), unique_x, nx * sizeof(double), cudaMemcpyDeviceToHost));
            TNX_CUDA_TRY(copy(local.unique_w.data(), unique_w, nx * sizeof(double), cudaMemcpyDeviceToHost));
            if (d > 0)
                TNX_CUDA_TRY(copy(local.unique_mean_y.data(), unique_mean_y, nx * d * sizeof(double),
                                  cudaMemcpyDeviceToHost));
            TNX_CUDA_TRY(copy(local.knots.data(), t, (nk + 4) * sizeof(double), cudaMemcpyDeviceToHost));
        }
        TNX_CUDA_TRY(sync());
#undef TNX_CUDA_TRY
        if (d > 0 && hflags->interval_bad) return fail(Status::unsupported, SPLINE_MSG_INTERVAL);

        if (gcv && diagnostics != nullptr)
            for (int64_t c = 0; c < d; ++c) diagnostics->warnings.push_back(gcv_warning(nx));
        if (want) {
            local.nx = nx;
            local.nk = nk;
            local.iterations = result_search.passes();
            local.spar = result_search.best_point();
            local.criterion_value = result_search.best_value();
            local.lambda = result_lambda;
            local.ratio = ratio;
            local.df = lev_ext_sum(result_lev);
            local.x_origin = u0;
            local.x_span = rho;
            local.criterion = gcv ? Criterion::gcv : Criterion::df_match;
            local.lev = std::move(result_lev);
            local.coef.assign(hcoef, hcoef + nk * d);
            if (want_columns) make_column_details(local, d, col_search, column_details);
            if (details != nullptr) *details = std::move(local);
        }
        return Status::ok;
    } catch (const std::exception& ex) {
        if (diagnostics != nullptr) diagnostics->message = ex.what();
        return Status::internal_error;
    } catch (...) {
        if (diagnostics != nullptr) diagnostics->message = "internal error";
        return Status::internal_error;
    }
}

}  // namespace detail

Status smoothing_spline_cuda(const double* lambda, const double* y, const double* w, int64_t n, int64_t d,
                          const Options& options, double* fitted, cudaStream_t stream,
                          const DeviceAllocator& allocator, FitDetails* details, Diagnostics* diagnostics,
                          std::vector<FitDetails>* column_details) {
    return detail::smoothing_spline_cuda_impl(lambda, y, w, n, d, options, detail::InternalOptions(), fitted, stream,
                                           allocator, details, diagnostics, column_details);
}

}  // namespace tnx_traj::spline
