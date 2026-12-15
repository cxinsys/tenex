// CUDA projection onto a polygonal curve and stable ordering.
//
// Build with nvcc --fmad=false, no fast-math; every floating-point operation goes
// through the explicitly rounded helpers of curve_projection_core.h, shared with the
// host version, so the bits are identical.
//
// The closest segment of every point (projection step 3) is found by one thread per point,
// with up to 16 coordinates of the point in registers and the curve data in shared memory
// when they fit. Only the segments that can hold the closest point are evaluated with the
// binary64 arithmetic of the host: a binary32 estimate with a proven error bound excludes the
// others (see the prefilter below; long curves first skip segment blocks by a binary64
// distance bound, block_bounds_kernel), which selects the same segment as the scan of all
// segments.
//
// The projection order is first computed with a stable sort: a bottom-up merge sort in
// which every element finds its output position by binary search in the neighboring run
// (left-run elements count the strictly smaller keys of the right run, right-run elements
// the smaller-or-equal keys of the left run); the permutation is the unique stable one
// and does not depend on the launch configuration. Without equal keys it is the only
// sorted order and therefore the host order. When two keys are equal, the (key, index)
// slots are copied to the host and put into the order of the host library sort by the
// host form of curve_host_order.h on one CPU core (including the library's depth-limit
// step), so that the order equals the host order, ties included, for every key array.
// The arc length along the order and the total squared distance are fixed-order binary64
// sums: their increments are computed on the device, the sums on one CPU core (one GPU
// thread runs such a chain far slower), and the arc lengths are scattered back on the
// device. Host memory: 16 n bytes (host_staging.h).
#include "curve_projection.h"

#include <algorithm>

#include <cub/device/device_radix_sort.cuh>

#include "../common/host_staging.h"
#include "../../kernel_stack_stage.h"
#include "curve_projection_core.h"
#include "curve_host_order.h"

namespace tnx_traj::curve {

namespace {

constexpr int k_block = 128;
constexpr int k_flag_unsupported = 0;
constexpr int k_flag_ties = 1;  // set by the tie check: two keys are equal
constexpr int k_flags = 2;
constexpr size_t k_shared_limit = 48 * 1024;  // curve data staged in shared memory up to this size

unsigned grid_for(int64_t count) { return static_cast<unsigned>((count + k_block - 1) / k_block); }

// One temporary allocation from the caller's allocator, carved into aligned pieces.
class Workspace {
public:
    Workspace(const DeviceAllocator& allocator, cudaStream_t stream)
        : allocator_(allocator), stream_(stream) {}
    ~Workspace() {
        if (base_) allocator_.release(base_, stream_, allocator_.context);
    }
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;
    template <typename T>
    void reserve(int64_t count) {
        size_ += round_up(static_cast<size_t>(count > 0 ? count : 1) * sizeof(T));
    }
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

private:
    static size_t round_up(size_t bytes) { return (bytes + 255) & ~static_cast<size_t>(255); }
    const DeviceAllocator& allocator_;
    cudaStream_t stream_;
    char* base_ = nullptr;
    size_t size_ = 0;
    size_t offset_ = 0;
};

// ------------------------------------------------------------------ stable merge sort
__device__ int64_t count_less(const uint64_t* run, int64_t length, uint64_t key) {
    int64_t lo = 0, hi = length;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (run[mid] < key) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__device__ int64_t count_less_equal(const uint64_t* run, int64_t length, uint64_t key) {
    int64_t lo = 0, hi = length;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (run[mid] <= key) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__global__ void merge_pass_kernel(const uint64_t* keys_in, const int64_t* values_in,
                                  uint64_t* keys_out, int64_t* values_out, int64_t n,
                                  int64_t width) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t pair_start = (i / (2 * width)) * (2 * width);
    const int64_t middle = min(pair_start + width, n);
    const int64_t end = min(pair_start + 2 * width, n);
    const uint64_t key = keys_in[i];
    int64_t destination;
    if (i < middle)
        destination = i + count_less(keys_in + middle, end - middle, key);
    else
        destination = (i - middle) + pair_start +
                      count_less_equal(keys_in + pair_start, middle - pair_start, key);
    keys_out[destination] = key;
    values_out[destination] = values_in[i];
}

// Sorts (keys[0], values[0]) stably by key using (keys[1], values[1]) as the second
// buffer; returns the index (0 or 1) of the buffer pair that holds the result.
int stable_sort_pairs(uint64_t* keys[2], int64_t* values[2], int64_t n, cudaStream_t stream) {
    int current = 0;
    for (int64_t width = 1; width < n; width *= 2) {
        merge_pass_kernel<<<grid_for(n), k_block, 0, stream>>>(
            keys[current], values[current], keys[1 - current], values[1 - current], n, width);
        current = 1 - current;
    }
    return current;
}

// ------------------------------------------------------------------ projection kernels
// Largest magnitude of the coordinates (the bit pattern of |v| orders like |v| for finite v),
// and the non-finite check. Called by all 32 lanes of a warp.
__device__ void magnitude_max(unsigned long long* magnitude, double value) {
    unsigned long long bits = detail::bits_of(value) & UINT64_C(0x7fffffffffffffff);
    for (int offset = 16; offset > 0; offset /= 2) {
        const unsigned long long other = __shfl_xor_sync(0xffffffffu, bits, offset);
        if (other > bits) bits = other;
    }
    if ((threadIdx.x & 31) == 0 && bits != 0) atomicMax(magnitude, bits);
}

__global__ void non_finite_kernel(const double* values, int64_t count, int* flags,
                                  unsigned long long* magnitude) {
    double largest = 0.0;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const double v = values[i];
        if (!detail::finite(v)) atomicOr(&flags[k_flag_unsupported], 1);
        else if (fabs(v) > largest) largest = fabs(v);
    }
    magnitude_max(magnitude, largest);
}

// One block: stretched curve, segment deltas and squared lengths (projection steps 1-2).
__global__ void curve_setup_kernel(const double* curve, int64_t m, int64_t d, double stretch,
                                   double* s, double* delta, double* length, int* flags,
                                   unsigned long long* magnitude) {
    for (int64_t i = threadIdx.x; i < m * d; i += blockDim.x) s[i] = curve[i];
    __syncthreads();
    if (stretch > 0.0)
        for (int64_t c = threadIdx.x; c < d; c += blockDim.x)
            detail::stretch_endpoints(curve, m, d, c, stretch, &s[c], &s[(m - 1) * d + c]);
    __syncthreads();
    for (int64_t k = threadIdx.x; k < m - 1; k += blockDim.x)
        length[k] = detail::segment_setup(s, d, k, delta + k * d);
    double largest = 0.0;
    for (int64_t i = threadIdx.x; i < m * d; i += blockDim.x)
        if (detail::finite(s[i]) && fabs(s[i]) > largest) largest = fabs(s[i]);
    magnitude_max(magnitude, largest);
    __syncthreads();
    if (threadIdx.x == 0) {
        bool any_positive = false;
        for (int64_t k = 0; k < m - 1; ++k) {
            if (!detail::finite(length[k])) flags[k_flag_unsupported] = 1;
            if (length[k] > 0.0) any_positive = true;
        }
        if (!any_positive) flags[k_flag_unsupported] = 1;
    }
}

// Segment blocks for the culling of the projection (curve_projection_core.h). Block b holds the
// segments [b B, min((b + 1) B, segments)); every point of those segments lies in the ball of
// center center[b] (center of the bounding box of the block's vertices) and radius at most
// radius[b] (largest computed vertex distance, enlarged for rounding). Without culling
// (M > 1e100, or one block) every segment is scanned in order as on the host.
constexpr int64_t k_cull_blocks_max = 64;
using detail::k_cull_magnitude_limit;
using detail::cull_margin;

__global__ void block_bounds_kernel(const double* s, int64_t d, int64_t segments, int64_t block_size,
                                    int64_t blocks, const unsigned long long* magnitude_bits,
                                    double* center, double* radius) {
    const int64_t b = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= blocks) return;
    const int64_t v0 = b * block_size;
    const int64_t v1 = min((b + 1) * block_size, segments);  // last vertex of the block
    double* c = center + b * d;
    for (int64_t j = 0; j < d; ++j) {
        double lo = s[v0 * d + j], hi = lo;
        for (int64_t v = v0 + 1; v <= v1; ++v) {
            lo = fmin(lo, s[v * d + j]);
            hi = fmax(hi, s[v * d + j]);
        }
        c[j] = 0.5 * lo + 0.5 * hi;
    }
    double largest = 0.0;
    for (int64_t v = v0; v <= v1; ++v) {
        double sum = 0.0;
        for (int64_t j = 0; j < d; ++j) {
            const double diff = s[v * d + j] - c[j];
            sum += diff * diff;
        }
        largest = fmax(largest, sqrt(sum));
    }
    radius[b] = detail::cull_radius(largest, d, detail::double_of(*magnitude_bits));
}

// Single-precision prefilter of the candidates (at most 16 coordinates, every coordinate at
// most 1e100 in magnitude). The coordinates are scaled by the
// power of two sigma >= M (M the largest magnitude of x and the stretched curve) and rounded to
// binary32. For a point x, h_k is the binary32 squared distance of x to segment k at the clamped
// binary32 fraction (segment_prefilter). Pass 1 takes the segment j with the smallest h_k and
// evaluates it with the binary64 arithmetic of the host (squared distance G). Pass 2 evaluates
// with the binary64 arithmetic every other segment with h_k <= T(G), where T bounds h_k from
// above for every segment whose binary64 squared distance can be at most G:
//   with e = 2^-24, u = 2^-53, D the exact distance of x to the segment (scaled by 1 / sigma),
//   the binary64 squared distance is at least ((sigma D - a)(1 - c1))^2 (a = 20 sqrt(d) u M,
//   c1 = 4 (d + 3) u: rounding of the projected point and of the sum of squares), and
//   D >= sqrt(max(0, sqrt(h / (1 + c2)) - beta)^2 - kappa) - b (c2 = 4 (d + 2) e and
//   beta = 36 sqrt(d) e: rounding of the binary32 sum and point; kappa = 48 d e^2 (4 d + 10)^2:
//   the binary32 fraction is not the optimal one, which adds at most 3 |delta|^2 dt^2;
//   b = 16 sqrt(d) e + 2^-140: rounding of the coordinates to binary32), so
//   T(G) = (1 + c2)(beta + sqrt((D* + b)^2 + kappa))^2 with D* = (sqrt(G) / (1 - c1) + a) / sigma.
// The constants are four times the first-order bounds. Segments whose binary32 squared length
// is below 2^-100 are always evaluated, those without positive binary64 length never (as in the
// scan). The candidates are compared by (squared distance, segment index), which selects the same
// segment as the scan in segment order. Curves of more than k_prefilter_segments segments (long
// polylines through many cells) take a first j from the segment block with the smallest block
// bound, then the smallest binary32 estimate over the blocks that this j does not exclude, apply
// pass 2 only inside the blocks that the block bound (block_bounds_kernel) with the best so far
// does not exclude, and compute the binary32 values in the local frame of each block (x minus the block
// center, unscaled; coordinates up to 2^50): the rounding terms beta, b and kappa then scale
// with the local magnitude Lambda (the larger of |x - center| and the block radius) instead of
// sigma, so that the bound separates the dense, nearly collinear segments of such polylines.
constexpr int64_t k_prefilter_segments = 1024;
// Long curves use the local frames only up to this magnitude (no binary32 overflow).
constexpr double k_local_magnitude_limit = 0x1p50;

// Per segment: start / sigma and direction / sigma in binary32 (long curves: start minus the
// center of its segment block, and direction, unscaled), the reciprocal of the binary32 squared
// length, and a flag (1 prefiltered, -1 always evaluated, 0 never: no positive length).
__global__ void prefilter_setup_kernel(const double* s, const double* delta, const double* length, int64_t d,
                                       int64_t segments, const unsigned long long* magnitude_bits,
                                       const double* center, int64_t block_size, bool local,
                                       float* prefilter, double* sigma_out) {
    const double magnitude = detail::double_of(*magnitude_bits);
    int exponent = 0;
    frexp(magnitude > 0.0 ? magnitude : 1.0, &exponent);
    const double sigma = ldexp(1.0, exponent);  // a power of two >= magnitude
    const int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k == 0) *sigma_out = sigma;
    if (k >= segments) return;
    float* row = prefilter + k * (2 * d + 2);
    const double* origin = center + (k / block_size) * d;
    float squared = 0.0f;
    for (int64_t c = 0; c < d; ++c) {
        row[c] = local ? __double2float_rn(s[k * d + c] - origin[c]) : __double2float_rn(s[k * d + c] / sigma);
        const float direction = local ? __double2float_rn(delta[k * d + c]) : __double2float_rn(delta[k * d + c] / sigma);
        row[d + c] = direction;
        squared = __fadd_rn(squared, __fmul_rn(direction, direction));
    }
    float flag = 1.0f;
    if (!(length[k] > 0.0)) flag = 0.0f;
    else if (!(squared >= 0x1p-100f)) flag = -1.0f;
    row[2 * d] = flag > 0.0f ? __frcp_rn(squared) : 0.0f;
    row[2 * d + 1] = flag;
}

// Binary32 squared distance of the scaled point to segment k at the clamped binary32 fraction.
template <int D>
__device__ __forceinline__ float segment_prefilter(const float* xs, int64_t d, const float* row) {
    const int64_t count = D > 0 ? D : d;
    float numerator = 0.0f;
    for (int64_t c = 0; c < count; ++c)
        numerator = __fadd_rn(numerator, __fmul_rn(__fsub_rn(xs[c], row[c]), row[count + c]));
    float t = __fmul_rn(numerator, row[2 * count]);
    t = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
    float sum = 0.0f;
    for (int64_t c = 0; c < count; ++c) {
        const float diff = __fsub_rn(__fadd_rn(row[c], __fmul_rn(t, row[count + c])), xs[c]);
        sum = __fadd_rn(sum, __fmul_rn(diff, diff));
    }
    return sum;
}

// T(G) of the prefilter (see above), rounded up to binary32. The binary32 values are the data
// divided by `divisor` (sigma), with rounding errors relative to `extent` (1 for the scaled
// coordinates; the local magnitude Lambda in the local frame of a segment block of a long curve).
__device__ __forceinline__ float prefilter_threshold(double best, int64_t d, double divisor, double extent,
                                                     double magnitude) {
    const double dd = static_cast<double>(d);
    const double root_d = sqrt(dd);
    const double e = 0x1p-24, u = 0x1p-53;
    const double a = 20.0 * root_d * u * magnitude;
    const double c1 = 4.0 * (dd + 3.0) * u;
    const double c2 = 4.0 * (dd + 2.0) * e;
    const double beta = 36.0 * root_d * e;
    const double kappa = 48.0 * dd * e * e * (4.0 * dd + 10.0) * (4.0 * dd + 10.0);
    const double b = 16.0 * root_d * e + 0x1p-140;
    const double target = (sqrt(best) / (1.0 - c1) + a) / divisor + b * extent + 0x1p-120;
    const double root = beta * extent + sqrt(target * target + kappa * extent * extent);
    return __double2float_ru((1.0 + c2) * root * root * (1.0 + 0x1p-40));
}

// Lower bound L of the distance of x to the points of a block (see block_bounds_kernel).
template <int D>
__device__ __forceinline__ double block_lower_bound(const double* x, int64_t d, const double* center,
                                                    double radius, double e, double e_magnitude) {
    return detail::cull_lower_bound<D>(x, d, center, radius, e, e_magnitude);
}

// Candidates of the segments [k0, k1), compared by (squared distance, segment index).
template <int D>
__device__ __forceinline__ void scan_segments(const double* x, int64_t d, const double* s,
                                              const double* delta, const double* length, int64_t k0,
                                              int64_t k1, double& best, int64_t& best_segment,
                                              double& best_fraction, bool& all_finite) {
    const int64_t count = D > 0 ? D : d;
    for (int64_t k = k0; k < k1; ++k) {
        const double segment_length = length[k];
        if (!(segment_length > 0.0)) continue;
        double fraction;
        const double distance = detail::segment_candidate<D>(x, d, s + k * count, delta + k * count,
                                                             segment_length, &fraction, &all_finite);
        if (distance < best || (distance == best && k < best_segment)) {
            best = distance;
            best_segment = k;
            best_fraction = fraction;
        }
    }
}

struct CurveView {
    const double* s;
    const double* delta;
    const double* length;
    const double* center;
    const double* radius;
    const float* prefilter;   // null: no prefilter (more than 16 coordinates)
    const double* sigma;
    int64_t m, segments, block_size, blocks;
};

// Long curves with the binary32 prefilter run in two phases. Phase 1 evaluates the first
// candidate of every point (the smallest binary32 estimate in the block with the smallest block
// bound) and records it. The points are then sorted by the segment of that candidate, so that
// the threads of a warp hold points near the same part of the curve, whose remaining work mostly
// coincides (the SIMT cost of a warp is that of the union of the blocks and binary64 candidates
// of its threads, and neighboring points read the same segment data). Phase 2 takes the points
// in that order and runs the rest. Phase 0 is the one-phase projection of all other curves.
// Points that phase 1 completes (another path) are marked done.
struct LongState {
    double* best;
    int64_t* segment;
    double* fraction;
    int* status;          // bit 0: done in phase 1, bit 1: a candidate was not finite, bit 2: no first candidate
    unsigned* sort_key;   // phase 1 output: segment of the best candidate
    const int* order;     // phase 2 input: the points in sorted order
};

// Projection step 3 for the points of the grid (D > 0: D coordinates held in registers). The
// curve data are staged in shared memory when shared_bytes > 0.
template <int D>
__global__ void project_kernel(const double* x, int64_t n, int64_t d, CurveView curve,
                               const unsigned long long* magnitude_bits, size_t shared_bytes,
                               double* projected, double* point_distance, uint64_t* keys, int64_t* values,
                               double* point_key, int* flags, int phase, LongState state) {
    extern __shared__ double shared[];
    const int64_t count = D > 0 ? D : d;
    if (shared_bytes > 0) {
        double* cursor = shared;
        auto stage = [&](const double*& pointer, int64_t entries) {
            for (int64_t t = threadIdx.x; t < entries; t += blockDim.x) cursor[t] = pointer[t];
            pointer = cursor;
            cursor += entries;
        };
        stage(curve.s, curve.m * count);
        stage(curve.delta, curve.segments * count);
        stage(curve.length, curve.segments);
        stage(curve.center, curve.blocks * count);
        stage(curve.radius, curve.blocks);
        if (curve.prefilter != nullptr) {
            float* floats = reinterpret_cast<float*>(cursor);
            const int64_t entries = curve.segments * (2 * count + 2);
            for (int64_t t = threadIdx.x; t < entries; t += blockDim.x) floats[t] = curve.prefilter[t];
            curve.prefilter = floats;
        }
        __syncthreads();
    }
    const int64_t thread = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (thread >= n) return;
    const int64_t i = phase == 2 ? static_cast<int64_t>(state.order[thread]) : thread;
    if (phase == 2 && (state.status[i] & 1)) return;  // completed in phase 1
    double registers[D > 0 ? D : 1];
    const double* point = x + i * count;
    if constexpr (D > 0) {
#pragma unroll
        for (int c = 0; c < D; ++c) registers[c] = point[c];
        point = registers;
    }
    const double magnitude = detail::double_of(*magnitude_bits);
    double best = detail::double_of(detail::k_pos_inf_bits);
    int64_t best_segment = -1;
    double best_fraction = 0.0;
    bool all_finite = true;
    const bool long_curve = curve.blocks > 1 && curve.segments > k_prefilter_segments;
    if (curve.prefilter != nullptr && count <= 16 &&
        magnitude <= (long_curve ? k_local_magnitude_limit : k_cull_magnitude_limit)) {
        const double sigma = *curve.sigma;
        float scaled[16];
#pragma unroll
        for (int c = 0; c < 16; ++c)
            if (c < count) scaled[c] = __double2float_rn(point[c] / sigma);
        const int64_t stride = 2 * count + 2;
        // The segments [k0, k1): binary32 estimates, the smallest evaluated in binary64.
        auto first_candidate = [&](const float* xs, int64_t k0, int64_t k1) {
            float smallest = __int_as_float(0x7f800000);
            int64_t chosen = -1;
            for (int64_t k = k0; k < k1; ++k) {
                const float* row = curve.prefilter + k * stride;
                if (!(row[2 * count + 1] > 0.0f)) continue;
                const float h = segment_prefilter<D>(xs, count, row);
                if (h < smallest) {
                    smallest = h;
                    chosen = k;
                }
            }
            if (chosen >= 0)
                scan_segments<D>(point, count, curve.s, curve.delta, curve.length, chosen, chosen + 1, best,
                                 best_segment, best_fraction, all_finite);
            return chosen;
        };
        // The segments [k0, k1) other than skip that the binary32 bound does not exclude.
        auto remaining = [&](const float* xs, int64_t k0, int64_t k1, int64_t skip, float threshold) {
            for (int64_t k = k0; k < k1; ++k) {
                if (k == skip) continue;
                const float* row = curve.prefilter + k * stride;
                const float flag = row[2 * count + 1];
                if (flag == 0.0f) continue;
                if (flag > 0.0f && segment_prefilter<D>(xs, count, row) > threshold) continue;
                scan_segments<D>(point, count, curve.s, curve.delta, curve.length, k, k + 1, best, best_segment,
                                 best_fraction, all_finite);
            }
        };
        const float infinity = __int_as_float(0x7f800000);
        if (!long_curve) {
            const int64_t first = first_candidate(scaled, 0, curve.segments);
            const float threshold =
                first >= 0 ? prefilter_threshold(best, count, sigma, 1.0, magnitude) : infinity;
            remaining(scaled, 0, curve.segments, first, threshold);
        } else {
            // Long curves: the segment blocks of the culling first, then the binary32 bound
            // inside the blocks that the block bound does not exclude.
            const double e = cull_margin(count);
            const double e_magnitude = e * magnitude;
            double bounds[k_cull_blocks_max];
            int64_t first_block = 0;
            double first_bound = detail::double_of(detail::k_pos_inf_bits);
            for (int64_t b = 0; b < curve.blocks; ++b) {
                const double bound = block_lower_bound<D>(point, count, curve.center + b * count,
                                                          curve.radius[b], e, e_magnitude);
                bounds[b] = bound;
                if (bound < first_bound) {
                    first_bound = bound;
                    first_block = b;
                }
            }
            // The point in the local frame of block b (minus its center, binary32) and the
            // magnitude Lambda that bounds the binary32 values of the block's computations.
            float local[16];
            auto to_local = [&](int64_t b) {
                const double* origin = curve.center + b * count;
                double largest = 0.0;
#pragma unroll
                for (int c = 0; c < 16; ++c)
                    if (c < count) {
                        local[c] = __double2float_rn(point[c] - origin[c]);
                        largest = fmax(largest, fabs(static_cast<double>(local[c])));
                    }
                return fmax(largest * (1.0 + 0x1p-20), curve.radius[b]);
            };
            int64_t first = -1;
            auto pending_blocks = [&]() {
                unsigned long long pending = 0;
                for (int64_t b = 0; b < curve.blocks; ++b) {
                    const double bound = bounds[b];
                    if (b == first_block || !(bound > 0.0 && bound * bound * (1.0 - e) > best)) pending |= 1ull << b;
                }
                return pending;
            };
            if (phase != 2) {
                to_local(first_block);
                first = first_candidate(local, first_block * curve.block_size,
                                        min((first_block + 1) * curve.block_size, curve.segments));
                if (phase == 1) {
                    state.best[i] = best;
                    state.segment[i] = best_segment;
                    state.fraction[i] = best_fraction;
                    state.status[i] = (all_finite ? 0 : 2) | (first >= 0 ? 0 : 4);
                    state.sort_key[i] = static_cast<unsigned>(best_segment >= 0 ? best_segment : 0);
                    return;
                }
            } else {
                best = state.best[i];
                best_segment = state.segment[i];
                best_fraction = state.fraction[i];
                all_finite = (state.status[i] & 2) == 0;
                first = (state.status[i] & 4) == 0 ? best_segment : -1;
            }
            // The smallest binary32 estimate over the blocks that the first candidate does not
            // exclude, evaluated in binary64 (a near-smallest best keeps the thresholds tight).
            if (first >= 0) {
                float smallest = __int_as_float(0x7f800000);
                int64_t second = -1;
                for (unsigned long long pending = pending_blocks(); pending != 0; pending &= pending - 1) {
                    const int64_t b = __ffsll(static_cast<long long>(pending)) - 1;
                    to_local(b);
                    for (int64_t k = b * curve.block_size; k < min((b + 1) * curve.block_size, curve.segments); ++k) {
                        const float* row = curve.prefilter + k * stride;
                        if (!(row[2 * count + 1] > 0.0f)) continue;
                        const float h = segment_prefilter<D>(local, count, row);
                        if (h < smallest) {
                            smallest = h;
                            second = k;
                        }
                    }
                }
                if (second >= 0 && second != first)
                    scan_segments<D>(point, count, curve.s, curve.delta, curve.length, second, second + 1, best,
                                     best_segment, best_fraction, all_finite);
            }
            // Every block that the best so far does not exclude, with its binary32 threshold.
            for (unsigned long long pending = pending_blocks(); pending != 0; pending &= pending - 1) {
                const int64_t b = __ffsll(static_cast<long long>(pending)) - 1;
                const double extent = to_local(b);
                const float threshold =
                    first >= 0 ? prefilter_threshold(best, count, 1.0, extent, magnitude) : infinity;
                remaining(local, b * curve.block_size, min((b + 1) * curve.block_size, curve.segments),
                          best_segment, threshold);
            }
        }
    } else if (curve.blocks > 1 && magnitude <= k_cull_magnitude_limit) {
        const double e = cull_margin(count);
        const double e_magnitude = e * magnitude;
        // The block with the smallest lower bound first, then every block that the bound
        // does not exclude.
        double bounds[k_cull_blocks_max];
        int64_t first = 0;
        double first_bound = detail::double_of(detail::k_pos_inf_bits);
        for (int64_t b = 0; b < curve.blocks; ++b) {
            const double bound = block_lower_bound<D>(point, count, curve.center + b * count, curve.radius[b],
                                                      e, e_magnitude);
            bounds[b] = bound;
            if (bound < first_bound) {
                first_bound = bound;
                first = b;
            }
        }
        scan_segments<D>(point, count, curve.s, curve.delta, curve.length, first * curve.block_size,
                         min((first + 1) * curve.block_size, curve.segments), best, best_segment,
                         best_fraction, all_finite);
        unsigned long long pending = 0;
        for (int64_t b = 0; b < curve.blocks; ++b) {
            if (b == first) continue;
            const double bound = bounds[b];
            if (!(bound > 0.0 && bound * bound * (1.0 - e) > best)) pending |= 1ull << b;
        }
        while (pending != 0) {
            const int64_t b = __ffsll(static_cast<long long>(pending)) - 1;
            pending &= pending - 1;
            scan_segments<D>(point, count, curve.s, curve.delta, curve.length, b * curve.block_size,
                             min((b + 1) * curve.block_size, curve.segments), best, best_segment,
                             best_fraction, all_finite);
        }
    } else {
        scan_segments<D>(point, count, curve.s, curve.delta, curve.length, 0, curve.segments, best,
                         best_segment, best_fraction, all_finite);
    }
    double key = 0.0;
    if (!all_finite || best_segment < 0) {
        atomicOr(&flags[k_flag_unsupported], 1);
    } else {
        double q[D > 0 ? D : 1];
        double* out = projected + i * count;
        if constexpr (D > 0) {
            detail::projection_result<D>(count, curve.s, curve.delta, best_segment, best_fraction, best, q,
                                         &point_distance[i], &key);
#pragma unroll
            for (int c = 0; c < D; ++c) out[c] = q[c];
        } else {
            detail::projection_result(count, curve.s, curve.delta, best_segment, best_fraction, best, out,
                                      &point_distance[i], &key);
        }
    }
    // key >= 0.1 and finite for supported inputs: its bit pattern orders like its value.
    keys[i] = detail::bits_of(key);
    values[i] = i;
    point_key[i] = key;
    if (phase == 1) {
        state.status[i] = 1;  // completed (not the two-phase path)
        state.sort_key[i] = 0;
    }
}

template <int D>
void launch_project(unsigned grid, size_t shared_bytes, cudaStream_t stream, const double* x, int64_t n,
                    int64_t d, const CurveView& curve, const unsigned long long* magnitude, double* projected,
                    double* point_distance, uint64_t* keys, int64_t* values, double* point_key, int* flags, int phase,
                    const LongState& state) {
    tenex_stack::note_launch(tenex_stack::groups::kCurveProjection);
    project_kernel<D><<<grid, k_block, shared_bytes, stream>>>(x, n, d, curve, magnitude, shared_bytes, projected,
                                                               point_distance, keys, values, point_key, flags, phase,
                                                               state);
}

void launch_project_any(unsigned grid, size_t shared_bytes, cudaStream_t stream, const double* x, int64_t n,
                        int64_t d, const CurveView& curve, const unsigned long long* magnitude,
                        double* projected, double* point_distance, uint64_t* keys, int64_t* values,
                        double* point_key, int* flags, int phase, const LongState& state) {
#define TNX_PROJECT_CASE(D_)                                                                          \
    case D_:                                                                                          \
        launch_project<D_>(grid, shared_bytes, stream, x, n, d, curve, magnitude, projected, point_distance, \
                           keys, values, point_key, flags, phase, state);                             \
        return;
    switch (d) {
        TNX_PROJECT_CASE(1) TNX_PROJECT_CASE(2) TNX_PROJECT_CASE(3) TNX_PROJECT_CASE(4)
        TNX_PROJECT_CASE(5) TNX_PROJECT_CASE(6) TNX_PROJECT_CASE(7) TNX_PROJECT_CASE(8)
        TNX_PROJECT_CASE(9) TNX_PROJECT_CASE(10) TNX_PROJECT_CASE(11) TNX_PROJECT_CASE(12)
        TNX_PROJECT_CASE(13) TNX_PROJECT_CASE(14) TNX_PROJECT_CASE(15) TNX_PROJECT_CASE(16)
        default:
            launch_project<0>(grid, shared_bytes, stream, x, n, d, curve, magnitude, projected, point_distance, keys,
                              values, point_key, flags, phase, state);
    }
#undef TNX_PROJECT_CASE
}

__global__ void iota_kernel(int* values, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) values[i] = static_cast<int>(i);
}

// Tie check: two equal keys next to each other in the stable order (equal bit patterns are
// equal keys: the keys are finite and at least 0.1 for supported inputs). Equal-key runs are
// contiguous in the stable order.
__global__ void tie_check_kernel(const uint64_t* sorted_keys, int64_t n, int* flags) {
    const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (r < 1 || r >= n) return;
    if (sorted_keys[r] == sorted_keys[r - 1]) atomicOr(&flags[k_flag_ties], 1);
}

// (key, index) slots in index order for the host order (used only when the keys have ties;
// copied to the host together with the flags, which saves a synchronisation when they do).
__global__ void host_order_slots_kernel(const double* point_key, int64_t n,
                                        host_order::OrderSlot* slots) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) slots[i] = host_order::OrderSlot{point_key[i], i};
}

// Arc-length increments (projection step 5) along the final order, r >= 1.
__global__ void increment_kernel(const int64_t* order, const double* projected, int64_t n,
                                 int64_t d, double* increment) {
    const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (r < 1 || r >= n) return;
    increment[r] = detail::arc_increment(projected + order[r] * d, projected + order[r - 1] * d, d);
}

// lambda[order[r]] = arc[r] (the arc lengths come from the host).
__global__ void scatter_kernel(const int64_t* order, const double* arc, int64_t n, double* lambda) {
    const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (r < n) lambda[order[r]] = arc[r];
}

// ------------------------------------------------------------------ order kernels
__global__ void order_keys_kernel(const double* x, int64_t n, bool decreasing, uint64_t* keys,
                                  int64_t* values) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    keys[i] = detail::order_key(x[i], decreasing);
    values[i] = i;
}

// The plan of the device workspace of project_onto_polyline_cuda for n points, d coordinates and a curve of m
// points: the culling blocks, the two-phase projection of long curves and the size of its sort buffer (a host-side
// query of cub, no device work).
struct ProjectionPlan {
    int64_t segments = 0, block_size = 8, blocks = 0, state_n = 1;
    bool prefilter = false, two_phase = false;
    size_t sort_bytes = 0;
};

Status plan_projection(int64_t n, int64_t d, int64_t m, cudaStream_t stream, ProjectionPlan* plan) {
    plan->segments = m - 1;
    // Segment blocks of the culling (at most 64, at least 8 segments each).
    plan->block_size = std::max<int64_t>(8, (plan->segments + k_cull_blocks_max - 1) / k_cull_blocks_max);
    plan->blocks = (plan->segments + plan->block_size - 1) / plan->block_size;
    plan->prefilter = d <= 16;
    // Two-phase projection of long curves: the state of each point and the sort of the points.
    plan->two_phase =
        plan->prefilter && plan->blocks > 1 && plan->segments > k_prefilter_segments && n <= INT32_MAX;
    plan->sort_bytes = 0;
    if (plan->two_phase &&
        cub::DeviceRadixSort::SortPairs(nullptr, plan->sort_bytes, static_cast<const unsigned*>(nullptr),
                                        static_cast<unsigned*>(nullptr), static_cast<const int*>(nullptr),
                                        static_cast<int*>(nullptr), static_cast<int>(n), 0, 32,
                                        stream) != cudaSuccess)
        return Status::cuda_error;
    plan->state_n = plan->two_phase ? n : 1;
    return Status::ok;
}

// The pieces of the workspace, in the order in which project_onto_polyline_cuda takes them.
template <class W>
void reserve_projection(W& workspace, int64_t n, int64_t d, int64_t m, const ProjectionPlan& plan) {
    workspace.template reserve<int>(k_flags);
    workspace.template reserve<unsigned long long>(1);
    workspace.template reserve<double>(plan.blocks * d);
    workspace.template reserve<double>(plan.blocks);
    workspace.template reserve<float>(plan.prefilter ? plan.segments * (2 * d + 2) : 1);
    workspace.template reserve<double>(1);
    workspace.template reserve<double>(plan.state_n);
    workspace.template reserve<int64_t>(plan.state_n);
    workspace.template reserve<double>(plan.state_n);
    workspace.template reserve<int>(plan.state_n);
    for (int i = 0; i < 2; ++i) workspace.template reserve<unsigned>(plan.state_n);
    for (int i = 0; i < 2; ++i) workspace.template reserve<int>(plan.state_n);
    workspace.template reserve<char>(static_cast<int64_t>(plan.sort_bytes > 0 ? plan.sort_bytes : 1));
    workspace.template reserve<double>(m * d);
    workspace.template reserve<double>(plan.segments * d);
    workspace.template reserve<double>(plan.segments);
    workspace.template reserve<uint64_t>(n);
    workspace.template reserve<uint64_t>(n);
    workspace.template reserve<int64_t>(n);
    workspace.template reserve<int64_t>(n);
    workspace.template reserve<double>(n);
    workspace.template reserve<double>(n);
    workspace.template reserve<host_order::OrderSlot>(n);
}

// The bytes of a workspace (the rounding of Workspace, no allocation).
struct WorkspaceBytes {
    size_t size = 0;
    template <typename T>
    void reserve(int64_t count) {
        size += (static_cast<size_t>(count > 0 ? count : 1) * sizeof(T) + 255) & ~static_cast<size_t>(255);
    }
};

}  // namespace

Status projection_workspace_bytes(int64_t n, int64_t d, int64_t m, int64_t* bytes) {
    try {
        if (n < 1 || m < 2 || d < 1 || bytes == nullptr) return Status::invalid_argument;
        ProjectionPlan plan;
        const Status status = plan_projection(n, d, m, nullptr, &plan);
        if (status != Status::ok) return status;
        WorkspaceBytes count;
        reserve_projection(count, n, d, m, plan);
        *bytes = static_cast<int64_t>(count.size);
        return Status::ok;
    } catch (...) {
        return Status::internal_error;
    }
}

Status project_onto_polyline_cuda(const double* x, int64_t n, int64_t d, const double* curve,
                                  int64_t m, double stretch, double* projected, int64_t* order,
                                  double* lambda, double* point_distance, double* dist, cudaStream_t stream,
                                  const DeviceAllocator& allocator) {
    try {
        if (n < 0 || m < 0 || d < 1) return Status::invalid_argument;
        if (n < 1 || m < 2) return Status::unsupported;  // before the pointer checks: empty arrays may be null
        if (!x || !curve || !projected || !order || !lambda || !point_distance || !dist)
            return Status::invalid_argument;
        if (!allocator.allocate || !allocator.release) return Status::invalid_argument;
        if (!detail::finite(stretch) || stretch < 0.0) return Status::unsupported;
        const size_t vector_bytes = static_cast<size_t>(n) * sizeof(double);
        ProjectionPlan plan;
        const Status planned = plan_projection(n, d, m, stream, &plan);
        if (planned != Status::ok) return planned;
        const int64_t segments = plan.segments;
        const int64_t block_size = plan.block_size;
        const int64_t blocks = plan.blocks;
        const bool two_phase = plan.two_phase;
        const bool prefilter = plan.prefilter;
        const size_t sort_bytes = plan.sort_bytes;
        const int64_t state_n = plan.state_n;

        Workspace workspace(allocator, stream);
        reserve_projection(workspace, n, d, m, plan);
        if (!workspace.allocate()) return Status::out_of_memory;
        int* flags = workspace.take<int>(k_flags);
        unsigned long long* magnitude = workspace.take<unsigned long long>(1);
        double* center = workspace.take<double>(blocks * d);
        double* radius = workspace.take<double>(blocks);
        float* prefilter_data = workspace.take<float>(prefilter ? segments * (2 * d + 2) : 1);
        double* sigma = workspace.take<double>(1);
        LongState state{};
        state.best = workspace.take<double>(state_n);
        state.segment = workspace.take<int64_t>(state_n);
        state.fraction = workspace.take<double>(state_n);
        state.status = workspace.take<int>(state_n);
        unsigned* sort_keys[2] = {workspace.take<unsigned>(state_n), workspace.take<unsigned>(state_n)};
        int* sort_points[2] = {workspace.take<int>(state_n), workspace.take<int>(state_n)};
        void* sort_temp = workspace.take<char>(static_cast<int64_t>(sort_bytes > 0 ? sort_bytes : 1));
        state.sort_key = sort_keys[0];
        double* s = workspace.take<double>(m * d);
        double* delta = workspace.take<double>(segments * d);
        double* length = workspace.take<double>(segments);
        uint64_t* keys[2] = {workspace.take<uint64_t>(n), workspace.take<uint64_t>(n)};
        int64_t* values[2] = {workspace.take<int64_t>(n), workspace.take<int64_t>(n)};
        double* increment = workspace.take<double>(n);
        double* point_key = workspace.take<double>(n);
        host_order::OrderSlot* slots = workspace.take<host_order::OrderSlot>(n);
        // Host memory: the slots (16 n bytes), later the increments and the squared distances.
        HostStaging host(allocator, stream, 2 * vector_bytes + 64);
        if (!host.valid()) return Status::cuda_error;
        int* host_flags = host.at<int>(2 * vector_bytes);
        double* host_total = host.at<double>(2 * vector_bytes + 32);

        auto copy = [stream](void* to, const void* from, size_t bytes, cudaMemcpyKind kind) {
            return cudaMemcpyAsync(to, from, bytes, kind, stream) == cudaSuccess;
        };
        auto finish_stream = [stream]() {
            return cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(stream) == cudaSuccess;
        };

        if (cudaMemsetAsync(flags, 0, k_flags * sizeof(int), stream) != cudaSuccess ||
            cudaMemsetAsync(magnitude, 0, sizeof(unsigned long long), stream) != cudaSuccess)
            return Status::cuda_error;
        non_finite_kernel<<<grid_for(std::min<int64_t>(n * d, int64_t{1} << 20)), k_block, 0,
                            stream>>>(x, n * d, flags, magnitude);
        non_finite_kernel<<<grid_for(m * d), k_block, 0, stream>>>(curve, m * d, flags, magnitude);
        curve_setup_kernel<<<1, 256, 0, stream>>>(curve, m, d, stretch, s, delta, length, flags, magnitude);
        block_bounds_kernel<<<grid_for(blocks), k_block, 0, stream>>>(s, d, segments, block_size, blocks,
                                                                     magnitude, center, radius);
        if (prefilter)
            prefilter_setup_kernel<<<grid_for(segments), k_block, 0, stream>>>(
                s, delta, length, d, segments, magnitude, center, block_size,
                blocks > 1 && segments > k_prefilter_segments, prefilter_data, sigma);
        const CurveView view{s, delta, length, center, radius, prefilter ? prefilter_data : nullptr, sigma,
                             m, segments, block_size, blocks};
        const size_t curve_bytes =
            static_cast<size_t>(m * d + segments * d + segments + blocks * d + blocks) * sizeof(double) +
            (prefilter ? static_cast<size_t>(segments * (2 * d + 2)) * sizeof(float) : 0);
        const size_t shared_bytes = curve_bytes <= k_shared_limit ? curve_bytes : 0;
        if (!two_phase) {
            launch_project_any(grid_for(n), shared_bytes, stream, x, n, d, view, magnitude, projected, point_distance,
                               keys[0], values[0], point_key, flags, 0, state);
        } else {
            launch_project_any(grid_for(n), shared_bytes, stream, x, n, d, view, magnitude, projected, point_distance,
                               keys[0], values[0], point_key, flags, 1, state);
            iota_kernel<<<grid_for(n), k_block, 0, stream>>>(sort_points[0], n);
            size_t temp = sort_bytes;
            if (cub::DeviceRadixSort::SortPairs(sort_temp, temp, sort_keys[0], sort_keys[1], sort_points[0],
                                                sort_points[1], static_cast<int>(n), 0, 32, stream) != cudaSuccess)
                return Status::cuda_error;
            state.order = sort_points[1];
            launch_project_any(grid_for(n), shared_bytes, stream, x, n, d, view, magnitude, projected, point_distance,
                               keys[0], values[0], point_key, flags, 2, state);
        }
        const int sorted = stable_sort_pairs(keys, values, n, stream);
        if (!copy(order, values[sorted], static_cast<size_t>(n) * sizeof(int64_t),
                  cudaMemcpyDeviceToDevice))
            return Status::cuda_error;
        tie_check_kernel<<<grid_for(n), k_block, 0, stream>>>(keys[sorted], n, flags);
        host_order_slots_kernel<<<grid_for(n), k_block, 0, stream>>>(point_key, n, slots);
        host_order::OrderSlot* host_slots = host.at<host_order::OrderSlot>();
        if (!copy(host_flags, flags, k_flags * sizeof(int), cudaMemcpyDeviceToHost) ||
            !copy(host_slots, slots, static_cast<size_t>(n) * sizeof(host_order::OrderSlot),
                  cudaMemcpyDeviceToHost) ||
            !finish_stream())
            return Status::cuda_error;
        if (host_flags[k_flag_unsupported]) return Status::unsupported;

        // Equal keys: the order of the host library sort, on the host (projection step 4).
        if (host_flags[k_flag_ties]) {
            // Finite keys: the host form always completes (it has the depth-limit step).
            if (host_order::order_slots_status(host_slots, n) != host_order::OrderStatus::ok)
                return Status::internal_error;
            // order[r] = slot r's index, packed in place (position r lies in slot r / 2 <= r,
            // which has been read).
            int64_t* host_order_values = host.at<int64_t>();
            for (int64_t r = 0; r < n; ++r) {
                const int64_t index = host_slots[r].index;
                host_order_values[r] = index;
            }
            if (!copy(order, host_order_values, static_cast<size_t>(n) * sizeof(int64_t),
                      cudaMemcpyHostToDevice))
                return Status::cuda_error;
        }

        // Projection steps 5 and 6: increments on the device, the two sequential binary64
        // sums on the host, the arc lengths scattered on the device. The copies to the host
        // follow the copy of the order in stream order, so they may reuse its memory.
        increment_kernel<<<grid_for(n), k_block, 0, stream>>>(order, projected, n, d, increment);
        double* host_distance = host.at<double>();
        double* host_arc = host.at<double>(vector_bytes);
        if (!copy(host_arc, increment, vector_bytes, cudaMemcpyDeviceToHost) ||
            !copy(host_distance, point_distance, vector_bytes, cudaMemcpyDeviceToHost) || !finish_stream())
            return Status::cuda_error;
        double arc = 0.0;
        host_arc[0] = arc;
        for (int64_t r = 1; r < n; ++r) {
            arc = detail::op_add(arc, host_arc[r]);
            host_arc[r] = arc;
        }
        if (!detail::finite(arc)) return Status::unsupported;
        double total = 0.0;
        for (int64_t i = 0; i < n; ++i) total = detail::op_add(total, host_distance[i]);
        *host_total = total;
        if (!copy(increment, host_arc, vector_bytes, cudaMemcpyHostToDevice) ||
            !copy(dist, host_total, sizeof(double), cudaMemcpyHostToDevice))
            return Status::cuda_error;
        scatter_kernel<<<grid_for(n), k_block, 0, stream>>>(order, increment, n, lambda);
        // The host memory is released with the stream (host_staging.h): the copies from it
        // complete before it can be reused.
        return cudaGetLastError() == cudaSuccess ? Status::ok : Status::cuda_error;
    } catch (...) {
        return Status::internal_error;
    }
}

Status stable_order_cuda(const double* x, int64_t n, bool decreasing, int64_t* order,
                         cudaStream_t stream, const DeviceAllocator& allocator) {
    try {
        if (n < 0) return Status::invalid_argument;
        if (n == 0) return Status::ok;
        if (!x || !order || !allocator.allocate || !allocator.release)
            return Status::invalid_argument;
        Workspace workspace(allocator, stream);
        workspace.reserve<uint64_t>(n);
        workspace.reserve<uint64_t>(n);
        workspace.reserve<int64_t>(n);
        workspace.reserve<int64_t>(n);
        if (!workspace.allocate()) return Status::out_of_memory;
        uint64_t* keys[2] = {workspace.take<uint64_t>(n), workspace.take<uint64_t>(n)};
        int64_t* values[2] = {workspace.take<int64_t>(n), workspace.take<int64_t>(n)};
        order_keys_kernel<<<grid_for(n), k_block, 0, stream>>>(x, n, decreasing, keys[0], values[0]);
        const int sorted = stable_sort_pairs(keys, values, n, stream);
        if (cudaMemcpyAsync(order, values[sorted], static_cast<size_t>(n) * sizeof(int64_t),
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
            return Status::cuda_error;
        return cudaGetLastError() == cudaSuccess ? Status::ok : Status::cuda_error;
    } catch (...) {
        return Status::internal_error;
    }
}

}  // namespace tnx_traj::curve
