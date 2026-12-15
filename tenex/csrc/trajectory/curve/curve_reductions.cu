// CUDA launchers of the extended-precision reductions.
//
// Uses the binary80 arithmetic of curve_ext80.h (adapted from Berkeley SoftFloat 3e,
// BSD-3-Clause; notice retained there). Build with nvcc --fmad=false, no fast-math.
//
// Each reduction is a fixed-order binary80 accumulation, so one thread evaluates one
// output (one scalar, one row, one column or one group column), and independent outputs
// run in parallel threads; results do not depend on the launch configuration. The
// device code instantiates the same reduction templates as the host functions
// (curve_reductions.h) with a loop policy that prefetches loads, so the bits are
// identical. The single-output chains over a whole vector (cumulative sum, sum) run the
// host functions on one CPU core instead (host_staging.h): one GPU thread runs a long
// binary80 chain far slower than a CPU core.
#include "curve_reductions.h"

#include "../common/host_staging.h"

namespace tnx_traj::curve {

namespace {

constexpr int k_block = 128;

// Loop policy for one GPU thread: the loads of the next k_prefetch elements are issued
// before the current ones are accumulated, so the global-memory latency overlaps the
// binary80 arithmetic. The buffers are fully unrolled (registers, no local memory).
constexpr int k_prefetch = 8;

struct PrefetchLoop {
    template <typename Step>
    __device__ __forceinline__ void operator()(const double* x, int64_t n, int64_t stride,
                                               Step&& step) const {
        double current[k_prefetch];
#pragma unroll
        for (int k = 0; k < k_prefetch; ++k) current[k] = k < n ? x[k * stride] : 0.0;
        for (int64_t base = 0; base < n; base += k_prefetch) {
            double next[k_prefetch];
#pragma unroll
            for (int k = 0; k < k_prefetch; ++k) {
                const int64_t j = base + k_prefetch + k;
                next[k] = j < n ? x[j * stride] : 0.0;
            }
#pragma unroll
            for (int k = 0; k < k_prefetch; ++k)
                if (base + k < n) step(base + k, current[k]);
#pragma unroll
            for (int k = 0; k < k_prefetch; ++k) current[k] = next[k];
        }
    }
};

int64_t grid_for(int64_t count) { return (count + k_block - 1) / k_block; }

Status launch_status() {
    return cudaGetLastError() == cudaSuccess ? Status::ok : Status::cuda_error;
}

__global__ void mean_kernel(const double* x, int64_t n, double* out) {
    if (blockIdx.x == 0 && threadIdx.x == 0) out[0] = detail::mean_with(PrefetchLoop{}, x, n, 1);
}

// rows x cols row-major: line i of `lines` starts at i * line_step and its terms are
// `stride` apart.
__global__ void lines_kernel(const double* m, int64_t lines, int64_t terms, int64_t line_step,
                             int64_t stride, bool mean, double* out) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= lines) return;
    out[i] = detail::line_with(PrefetchLoop{}, m + i * line_step, terms, stride, mean);
}

__global__ void group_means_kernel(const double* values, int64_t dims, const int64_t* starts,
                                   const int64_t* counts, int64_t groups, double* out) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= groups * dims) return;
    const int64_t g = index / dims;
    const int64_t j = index - g * dims;
    out[index] = extended_mean(values + starts[g] * dims + j, counts[g], dims);
}

// Weighted column means: one thread per column; the weight sum is formed by every thread in
// the same order (it is cheap relative to the column sum and keeps the kernel simple).
__global__ void weighted_means_kernel(const double* m, int64_t rows, int64_t cols,
                                      const double* w, double* out) {
    using namespace detail;
    const int64_t j = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= cols) return;
    Ext80 weight_total = ext80_zero();
    int64_t kept = 0;
    PrefetchLoop{}(w, rows, 1, [&](int64_t, double weight) {
        if (!weighted_row_kept(weight)) return;
        weight_total = ext80_add_m(weight_total, weight);
        ++kept;
    });
    if (kept == 0) {
        out[j] = double_of(k_default_nan_bits);
        return;
    }
    const double weight_sum = to_double_sum_rule(weight_total);
    Ext80 total = ext80_zero();
    PrefetchLoop{}(m + j, rows, cols, [&](int64_t i, double entry) {
        const double weight = w[i];
        if (!weighted_row_kept(weight)) return;
        total = ext80_add_m(total, x86_multiply(entry, x86_divide(weight, weight_sum)));
    });
    out[j] = to_double(total);
}

Status run_lines(const double* m, int64_t rows, int64_t cols, double* out, bool by_row, bool mean,
                 cudaStream_t stream) {
    if (rows < 0 || cols < 0) return Status::invalid_argument;
    const int64_t lines = by_row ? rows : cols;
    if (lines == 0) return Status::ok;
    if (!out || (rows > 0 && cols > 0 && !m)) return Status::invalid_argument;
    const int64_t terms = by_row ? cols : rows;
    const int64_t line_step = by_row ? cols : 1;
    const int64_t stride = by_row ? 1 : cols;
    lines_kernel<<<static_cast<unsigned>(grid_for(lines)), k_block, 0, stream>>>(
        m, lines, terms, line_step, stride, mean, out);
    return launch_status();
}

}  // namespace

// The vector goes to the host, cumulative_sum_host runs in place, the result comes back
// (8 n bytes of host memory; synchronises the stream once).
Status cumulative_sum_cuda(const double* x, int64_t n, double* out, cudaStream_t stream,
                           const DeviceAllocator& allocator) {
    if (n < 0) return Status::invalid_argument;
    if (n == 0) return Status::ok;
    if (!x || !out) return Status::invalid_argument;
    try {
        const size_t bytes = static_cast<size_t>(n) * sizeof(double);
        HostStaging host(allocator, stream, bytes);
        if (!host.valid()) return Status::cuda_error;
        double* values = host.at<double>();
        if (cudaMemcpyAsync(values, x, bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess)
            return Status::cuda_error;
        cumulative_sum_host(values, n, values);  // in place: out[k] is written after x[k] is read
        // The host memory is released with the stream (host_staging.h).
        return cudaMemcpyAsync(out, values, bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess
                   ? Status::ok
                   : Status::cuda_error;
    } catch (...) {
        return Status::internal_error;
    }
}

Status row_sums_cuda(const double* m, int64_t rows, int64_t cols, double* out,
                     cudaStream_t stream, const DeviceAllocator&) {
    return run_lines(m, rows, cols, out, true, false, stream);
}
Status row_means_cuda(const double* m, int64_t rows, int64_t cols, double* out,
                      cudaStream_t stream, const DeviceAllocator&) {
    return run_lines(m, rows, cols, out, true, true, stream);
}
Status col_sums_cuda(const double* m, int64_t rows, int64_t cols, double* out,
                     cudaStream_t stream, const DeviceAllocator&) {
    return run_lines(m, rows, cols, out, false, false, stream);
}
Status col_means_cuda(const double* m, int64_t rows, int64_t cols, double* out,
                      cudaStream_t stream, const DeviceAllocator&) {
    return run_lines(m, rows, cols, out, false, true, stream);
}

Status group_means_cuda(const double* values, int64_t dims, const int64_t* starts,
                        const int64_t* counts, int64_t groups, double* out, cudaStream_t stream,
                        const DeviceAllocator&) {
    if (dims < 0 || groups < 0) return Status::invalid_argument;
    if (dims == 0 || groups == 0) return Status::ok;
    if (!values || !starts || !counts || !out) return Status::invalid_argument;
    group_means_kernel<<<static_cast<unsigned>(grid_for(groups * dims)), k_block, 0, stream>>>(
        values, dims, starts, counts, groups, out);
    return launch_status();
}

// The vector goes to the host, extended_sum runs there, the scalar comes back (8 n bytes of
// host memory; synchronises the stream once).
Status extended_sum_cuda(const double* x, int64_t n, bool na_rm, double* out_device, cudaStream_t stream,
                         const DeviceAllocator& allocator) {
    if (n < 0 || !out_device || (n > 0 && !x)) return Status::invalid_argument;
    try {
        const size_t bytes = static_cast<size_t>(n) * sizeof(double);
        HostStaging host(allocator, stream, bytes + sizeof(double));
        if (!host.valid()) return Status::cuda_error;
        double* values = host.at<double>();
        double* total = host.at<double>(bytes);
        if (n > 0 && (cudaMemcpyAsync(values, x, bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
                      cudaStreamSynchronize(stream) != cudaSuccess))
            return Status::cuda_error;
        *total = extended_sum(values, n, 1, na_rm);
        return cudaMemcpyAsync(out_device, total, sizeof(double), cudaMemcpyHostToDevice, stream) == cudaSuccess
                   ? Status::ok
                   : Status::cuda_error;
    } catch (...) {
        return Status::internal_error;
    }
}

Status extended_mean_cuda(const double* x, int64_t n, double* out_device, cudaStream_t stream,
                          const DeviceAllocator&) {
    if (n < 0 || !out_device || (n > 0 && !x)) return Status::invalid_argument;
    mean_kernel<<<1, 1, 0, stream>>>(x, n, out_device);
    return launch_status();
}

Status weighted_column_means_cuda(const double* m, int64_t rows, int64_t cols, const double* w,
                                  double* out, cudaStream_t stream, const DeviceAllocator&) {
    if (rows < 0 || cols < 0) return Status::invalid_argument;
    if (cols == 0) return Status::ok;
    if (!out || (rows > 0 && (!m || !w))) return Status::invalid_argument;
    weighted_means_kernel<<<static_cast<unsigned>(grid_for(cols)), k_block, 0, stream>>>(
        m, rows, cols, w, out);
    return launch_status();
}

}  // namespace tnx_traj::curve
