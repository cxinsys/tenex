#include "device_calls_api.h"
#include <cuda_runtime.h>

#include "numpy_discretizer.h"
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cmath>
#include <cfloat>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
#include "kernel_code.h"
#include "kernel_code_bindings.h"

namespace {

constexpr int kBlockSize = 256;

// One block processes one gene. Thread 0 follows FastTENET's strided NumPy
// float32 reduction order, independently of block scheduling.
__global__ void fsbw_l_stats_kernel(
    const float* __restrict__ input,
    float* __restrict__ widths,
    float* __restrict__ mins,
    float* __restrict__ maxs,
    int32_t* __restrict__ n_bins,
    int32_t* __restrict__ raw_spans,
    int n_genes,
    int64_t n_time,
    float kp) {
    const int gene = blockIdx.x;
    if (gene >= n_genes || threadIdx.x != 0) return;
    const float* row = input + static_cast<int64_t>(gene) * n_time;
    const tenex_numpy::RowStatistics statistics =
        tenex_numpy::row_statistics(row, n_time);
    const tenex_numpy::FsbwLGeometry geometry =
        tenex_numpy::fsbw_l_geometry(statistics, kp);

    widths[gene] = geometry.width;
    mins[gene] = statistics.minimum;
    maxs[gene] = statistics.maximum;
    n_bins[gene] = geometry.formula_bins;
    raw_spans[gene] = geometry.raw_span;
}

// Counts the occupied raw bins of one gene in a shared-memory occupancy vector.
__global__ void occupied_bins_kernel(
    const int32_t* __restrict__ raw_bins,
    const int32_t* __restrict__ raw_spans,
    int32_t* __restrict__ occupied,
    int n_genes,
    int64_t n_time) {
    const int gene = blockIdx.x;
    if (gene >= n_genes) return;

    extern __shared__ int32_t flags[];
    const int span = raw_spans[gene];
    const int64_t offset = static_cast<int64_t>(gene) * n_time;
    for (int raw = threadIdx.x; raw < span; raw += blockDim.x) flags[raw] = 0;
    __syncthreads();
    for (int64_t t = threadIdx.x; t < n_time; t += blockDim.x) {
        atomicExch(&flags[raw_bins[offset + t]], 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int count = 0;
        for (int raw = 0; raw < span; ++raw) count += flags[raw];
        occupied[gene] = count;
    }
}

// Widens the FSBW-L bins of every gene whose bins occupy more than bin_limit
// values.  The other genes keep their widths.
__global__ void fsbw_l_limit_kernel(
    const float* __restrict__ mins,
    const float* __restrict__ maxs,
    const int32_t* __restrict__ occupied,
    float* __restrict__ widths,
    int32_t* __restrict__ n_bins,
    int32_t* __restrict__ raw_spans,
    int n_genes,
    float kp,
    int bin_limit) {
    for (int gene = blockIdx.x * blockDim.x + threadIdx.x;
         gene < n_genes;
         gene += gridDim.x * blockDim.x) {
        if (occupied[gene] <= bin_limit) continue;
        const tenex_numpy::FsbwLGeometry geometry =
            tenex_numpy::fsbw_l_limited_geometry(
                mins[gene], maxs[gene], kp, bin_limit);
        widths[gene] = geometry.width;
        n_bins[gene] = geometry.formula_bins;
        raw_spans[gene] = geometry.raw_span;
    }
}

__global__ void fsbw_l_assign_kernel(
    const float* __restrict__ input,
    const float* __restrict__ widths,
    const float* __restrict__ mins,
    const int32_t* __restrict__ raw_spans,
    int32_t* __restrict__ raw_bins,
    int n_genes,
    int64_t n_time,
    float kp) {
    const int gene = blockIdx.x;
    if (gene >= n_genes) return;

    const int64_t offset = static_cast<int64_t>(gene) * n_time;
    const float width = widths[gene];
    const float shifted_min = mins[gene] - kp * width;
    const int max_raw = raw_spans[gene] - 1;

    for (int64_t t = threadIdx.x; t < n_time; t += blockDim.x) {
        int raw = static_cast<int>(floorf((input[offset + t] - shifted_min) / width));
        raw = max(0, min(raw, max_raw));
        raw_bins[offset + t] = raw;
    }
}

// Dense remapping is gene-local. The occupancy/mapping vector lives in shared
// memory, so the global raw-bin matrix is read and written in place without an
// auxiliary matrix proportional to n_genes * raw_span.
__global__ void dense_remap_kernel(
    int32_t* __restrict__ raw_bins,
    const int32_t* __restrict__ raw_spans,
    int32_t* __restrict__ n_per_var,
    int n_genes,
    int64_t n_time) {
    const int gene = blockIdx.x;
    if (gene >= n_genes) return;

    extern __shared__ int32_t mapping[];
    const int span = raw_spans[gene];
    const int64_t offset = static_cast<int64_t>(gene) * n_time;

    for (int raw = threadIdx.x; raw < span; raw += blockDim.x) {
        mapping[raw] = 0;
    }
    __syncthreads();

    for (int64_t t = threadIdx.x; t < n_time; t += blockDim.x) {
        atomicExch(&mapping[raw_bins[offset + t]], 1);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int dense = 0;
        for (int raw = 0; raw < span; ++raw) {
            if (mapping[raw] != 0) {
                mapping[raw] = dense++;
            } else {
                mapping[raw] = -1;
            }
        }
        n_per_var[gene] = dense;
    }
    __syncthreads();

    for (int64_t t = threadIdx.x; t < n_time; t += blockDim.x) {
        raw_bins[offset + t] = mapping[raw_bins[offset + t]];
    }
}

// Dynamic shared memory that one block may use on the current device.
size_t shared_memory_limit() {
    int device = -1;
    int shared_limit = 0;
    C10_CUDA_CHECK(cudaGetDevice(&device));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(
        &shared_limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    if (shared_limit == 0) {
        C10_CUDA_CHECK(cudaDeviceGetAttribute(
            &shared_limit, cudaDevAttrMaxSharedMemoryPerBlock, device));
    }
    return static_cast<size_t>(shared_limit);
}

void allow_shared_memory(const void* kernel, size_t shared_bytes) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(shared_bytes)));
}

TENEX_KERNEL_CODE_MODULE(fsbw_l_stats_kernel);   // (the module of this file, for the preload of its code, kernel_code.h)
}  // namespace

std::vector<torch::Tensor> fsbw_l_raw(
    torch::Tensor input, double kp, int64_t bin_limit) {
    TORCH_CHECK(input.is_cuda(), "fsbw_l_raw expects a CUDA tensor");
    TORCH_CHECK(input.dim() == 2,
                "fsbw_l_raw expects shape (n_genes, n_time)");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32,
                "fsbw_l_raw expects float32 input");
    TORCH_CHECK(input.size(0) > 0, "fsbw_l_raw requires at least one gene");
    TORCH_CHECK(input.size(1) > 0,
                "fsbw_l_raw requires at least one time point");
    TORCH_CHECK(input.size(0) <= std::numeric_limits<int>::max(),
                "the number of genes exceeds the CUDA launch limit");
    TORCH_CHECK(input.size(1) <= std::numeric_limits<int>::max(),
                "the number of time points exceeds the supported int32 limit");
    TORCH_CHECK(std::isfinite(kp), "kp must be finite");
    TORCH_CHECK(bin_limit == 0 || (bin_limit >= 2 && bin_limit <= 255),
                "bin_limit must be 0 or lie in [2, 255]");

    const c10::cuda::CUDAGuard guard(input.device());
    input = input.contiguous();
    const int n_genes = static_cast<int>(input.size(0));
    const int64_t n_time = input.size(1);

    const auto float_options = input.options().dtype(torch::kFloat32);
    const auto int_options = input.options().dtype(torch::kInt32);
    auto widths = torch::empty({n_genes}, float_options);
    auto mins = torch::empty({n_genes}, float_options);
    auto maxs = torch::empty({n_genes}, float_options);
    auto n_bins = torch::empty({n_genes}, int_options);
    auto raw_spans = torch::empty({n_genes}, int_options);
    auto raw_bins = torch::empty({n_genes, n_time}, int_options);

    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
    fsbw_l_stats_kernel<<<n_genes, 1, 0, stream>>>(
        input.data_ptr<float>(), widths.data_ptr<float>(), mins.data_ptr<float>(),
        maxs.data_ptr<float>(), n_bins.data_ptr<int32_t>(),
        raw_spans.data_ptr<int32_t>(), n_genes, n_time, static_cast<float>(kp));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // A gene of more than one value whose raw bins are not representable (tenex_numpy::raw_bins_representable, the
    // test of every route) stops the binning with ValueError before its bins are assigned. The raw span of such a
    // gene is at least 2^24 (the float32 sum of a floored quotient above 2^24 and 1, or the saturated int32 of an
    // infinite quotient), so only a binning with a span that large reads the statistics of its genes. A gene without
    // a float32 geometry (the formula bins kNoGeometryBins) raises first, in the check of the caller.
    if (raw_spans.max().item<int>() >= static_cast<int>(tenex_numpy::kRawBinLimit) &&
        !n_bins.eq(tenex_numpy::kNoGeometryBins).any().item<bool>()) {
        const auto spans = raw_spans.cpu();
        const auto low = mins.cpu();
        const auto high = maxs.cpu();
        const auto width = widths.cpu();
        const int32_t* span = spans.data_ptr<int32_t>();
        const float* minimum = low.data_ptr<float>();
        const float* maximum = high.data_ptr<float>();
        const float* step = width.data_ptr<float>();
        const float kp32 = static_cast<float>(kp);
        for (int gene = 0; gene < n_genes; ++gene) {
            if (span[gene] < static_cast<int>(tenex_numpy::kRawBinLimit)) continue;
            const float origin = minimum[gene] - kp32 * step[gene];
            if (!tenex_numpy::raw_bins_representable(minimum[gene], maximum[gene], origin, step[gene])) {
                throw std::invalid_argument(
                    tenex_numpy::unrepresentable_bins_message("FSBW-L", gene, " of the binned rows"));
            }
        }
    }

    const auto assign = [&]() {
        fsbw_l_assign_kernel<<<n_genes, kBlockSize, 0, stream>>>(
            input.data_ptr<float>(), widths.data_ptr<float>(),
            mins.data_ptr<float>(), raw_spans.data_ptr<int32_t>(),
            raw_bins.data_ptr<int32_t>(), n_genes, n_time,
            static_cast<float>(kp));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };
    assign();

    if (bin_limit > 0) {
        // Genes whose FSBW-L bins occupy more than bin_limit values are
        // binned again with wider bins.
        const size_t shared_bytes =
            static_cast<size_t>(raw_spans.max().item<int>()) * sizeof(int32_t);
        torch::Tensor occupied;
        if (shared_bytes <= shared_memory_limit()) {
            allow_shared_memory(
                reinterpret_cast<const void*>(occupied_bins_kernel), shared_bytes);
            occupied = torch::empty({n_genes}, int_options);
            occupied_bins_kernel<<<n_genes, kBlockSize, shared_bytes, stream>>>(
                raw_bins.data_ptr<int32_t>(), raw_spans.data_ptr<int32_t>(),
                occupied.data_ptr<int32_t>(), n_genes, n_time);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        } else {
            // A raw range wider than shared memory is counted after sorting.
            const auto sorted = std::get<0>(raw_bins.sort(1));
            occupied = (sorted.slice(1, 1).ne(sorted.slice(1, 0, -1))
                            .sum(1).to(torch::kInt32) + 1);
        }
        if (occupied.max().item<int>() > bin_limit) {
            fsbw_l_limit_kernel<<<(n_genes + kBlockSize - 1) / kBlockSize,
                                  kBlockSize, 0, stream>>>(
                mins.data_ptr<float>(), maxs.data_ptr<float>(),
                occupied.data_ptr<int32_t>(), widths.data_ptr<float>(),
                n_bins.data_ptr<int32_t>(), raw_spans.data_ptr<int32_t>(),
                n_genes, static_cast<float>(kp), static_cast<int>(bin_limit));
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            assign();
        }
    }

    return {raw_bins, n_bins, raw_spans};
}

std::vector<torch::Tensor> dense_remap(torch::Tensor raw_bins,
                                      torch::Tensor raw_spans) {
    TORCH_CHECK(raw_bins.is_cuda() && raw_spans.is_cuda(),
                "dense_remap expects CUDA tensors");
    TORCH_CHECK(raw_bins.device() == raw_spans.device(),
                "raw_bins and raw_spans must be on one CUDA device");
    TORCH_CHECK(raw_bins.dim() == 2,
                "raw_bins must have shape (n_genes, n_time)");
    TORCH_CHECK(raw_spans.dim() == 1 && raw_spans.size(0) == raw_bins.size(0),
                "raw_spans must have shape (n_genes,)");
    TORCH_CHECK(raw_bins.scalar_type() == torch::kInt32 &&
                    raw_spans.scalar_type() == torch::kInt32,
                "dense_remap expects int32 tensors");
    TORCH_CHECK(raw_bins.size(0) > 0 && raw_bins.size(1) > 0,
                "dense_remap requires a non-empty matrix");
    TORCH_CHECK(raw_bins.size(0) <= std::numeric_limits<int>::max(),
                "the number of genes exceeds the CUDA launch limit");

    const c10::cuda::CUDAGuard guard(raw_bins.device());
    raw_bins = raw_bins.contiguous();
    raw_spans = raw_spans.contiguous();
    const int n_genes = static_cast<int>(raw_bins.size(0));
    const int64_t n_time = raw_bins.size(1);
    const int max_span = raw_spans.max().item<int>();
    TORCH_CHECK(max_span > 0, "raw bin spans must be positive");

    const size_t shared_bytes =
        static_cast<size_t>(max_span) * sizeof(int32_t);
    const size_t shared_limit = shared_memory_limit();
    TORCH_CHECK(shared_bytes <= shared_limit,
                "dense_remap needs ", shared_bytes,
                " bytes of shared memory, but the device permits ",
                shared_limit, " bytes");
    allow_shared_memory(
        reinterpret_cast<const void*>(dense_remap_kernel), shared_bytes);

    auto n_per_var = torch::empty(
        {n_genes}, raw_bins.options().dtype(torch::kInt32));
    const auto stream = at::cuda::getCurrentCUDAStream(raw_bins.get_device());
    dense_remap_kernel<<<n_genes, kBlockSize, shared_bytes, stream>>>(
        raw_bins.data_ptr<int32_t>(), raw_spans.data_ptr<int32_t>(),
        n_per_var.data_ptr<int32_t>(), n_genes, n_time);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {raw_bins, n_per_var};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    // (the preload of the code of the kernels of this extension, kernel_code_bindings.h)
    tenex_code::define_code_bindings(module, true, false);
    // one TENEX call at a time on each GPU: the lease table of the process (tenex._ext.device_leases)
    tenex_device_calls::attach();

    module.def("fsbw_l_raw", &fsbw_l_raw,
               "FSBW-L statistics and raw-bin assignment (CUDA)",
               pybind11::arg("input"), pybind11::arg("kp"),
               pybind11::arg("bin_limit") = 0);
    module.def("dense_remap", &dense_remap,
               "In-place gene-wise dense remapping (CUDA)");
    // every function holds the GPUs of its CUDA tensors (and of its device index argument) for its call
    tenex_device_calls::wrap_module(module, {});
}
