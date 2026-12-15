// CUDA cluster label coding of sc.tl.paga (see paga_labels.h).
//
// Category codes are validated and widened by a kernel. Numeric labels are
// mapped to order-preserving 64-bit keys, sorted with the stable CUB radix
// sort, and coded by a CUB inclusive scan of the group heads. Only the
// cluster count and the validation flags (control values) reach the host.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cub/cub.cuh>

#include <cstdint>
#include <string>
#include <vector>

#include "paga_labels.h"
#include "pseudotime_memory.h"
#include "kernel_code.h"

namespace tnx_pt {
namespace paga_labels {
namespace {

inline dim3 grid_for(int64_t n, int threads) {
    const int64_t blocks = (n + threads - 1) / threads;
    return dim3(static_cast<unsigned>(blocks < 1 ? 1 : blocks));
}

template <typename T>
__global__ void widen_codes_kernel(const T* __restrict__ in, int64_t n,
                                   int64_t* __restrict__ out,
                                   unsigned long long* __restrict__ max_plus_one,
                                   int* __restrict__ negative) {
    const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    const int64_t c = static_cast<int64_t>(in[i]);
    out[i] = c;
    if (c < 0) {
        atomicOr(negative, 1);
        return;
    }
    atomicMax(max_plus_one, static_cast<unsigned long long>(c) + 1ULL);
}

// Order-preserving unsigned keys: integers flip the sign bit; floating
// values are widened to double, -0.0 becomes 0.0, and negative values are
// bit-inverted. NaN raises the flag.
template <typename T>
__global__ void numeric_keys_kernel(const T* __restrict__ in, int64_t n,
                                    unsigned long long* __restrict__ keys,
                                    int64_t* __restrict__ index,
                                    int* __restrict__ nan_flag) {
    const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    index[i] = i;
    constexpr unsigned long long sign = 0x8000000000000000ULL;
    if constexpr (std::is_floating_point<T>::value) {
        double v = static_cast<double>(in[i]);
        if (v != v) {
            atomicOr(nan_flag, 1);
            keys[i] = 0ULL;
            return;
        }
        if (v == 0.0) v = 0.0;
        const unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(v));
        keys[i] = (bits & sign) ? ~bits : (bits | sign);
    } else {
        const int64_t v = static_cast<int64_t>(in[i]);
        keys[i] = static_cast<unsigned long long>(v) ^ sign;
    }
}

__global__ void group_heads_kernel(const unsigned long long* __restrict__ sorted_keys, int64_t n,
                                   int64_t* __restrict__ heads) {
    const int64_t p = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (p >= n) return;
    heads[p] = (p == 0 || sorted_keys[p] != sorted_keys[p - 1]) ? 1 : 0;
}

__global__ void scatter_codes_kernel(const int64_t* __restrict__ sorted_index,
                                     const int64_t* __restrict__ heads,
                                     const int64_t* __restrict__ rank, int64_t n,
                                     int64_t* __restrict__ codes,
                                     int64_t* __restrict__ first) {
    const int64_t p = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (p >= n) return;
    const int64_t code = rank[p] - 1;
    codes[sorted_index[p]] = code;
    if (heads[p]) first[code] = sorted_index[p];
}

template <typename T>
__global__ void gather_kernel(const T* __restrict__ in, const int64_t* __restrict__ first,
                              int64_t m, T* __restrict__ out) {
    const int64_t c = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (c < m) out[c] = in[first[c]];
}

template <typename T>
void launch_widen(const torch::Tensor& in, torch::Tensor& out, unsigned long long* max_plus_one,
                  int* negative, cudaStream_t stream) {
    const int64_t n = in.numel();
    widen_codes_kernel<T><<<grid_for(n, 256), 256, 0, stream>>>(
        in.data_ptr<T>(), n, out.data_ptr<int64_t>(), max_plus_one, negative);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T>
void launch_keys(const torch::Tensor& in, unsigned long long* keys, int64_t* index, int* nan_flag,
                 cudaStream_t stream) {
    const int64_t n = in.numel();
    numeric_keys_kernel<T><<<grid_for(n, 256), 256, 0, stream>>>(in.data_ptr<T>(), n, keys, index, nan_flag);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T>
void launch_gather(const torch::Tensor& in, const int64_t* first, int64_t m, torch::Tensor& out,
                   cudaStream_t stream) {
    gather_kernel<T><<<grid_for(m, 256), 256, 0, stream>>>(in.data_ptr<T>(), first, m, out.data_ptr<T>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

TENEX_KERNEL_CODE_MODULE(group_heads_kernel);   // (the module of this file, for the preload of its code, kernel_code.h)
}  // namespace

Coding code_category_codes_cuda(const torch::Tensor& input) {
    TORCH_CHECK_VALUE(input.dim() == 1 && input.numel() >= 1,
                      "category codes must be a nonempty one-dimensional array");
    const c10::cuda::CUDAGuard guard(input.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    // (the copy of the codes when they are not in order, the int64 codes and the flags, before any is made)
    memory::require_blocks_room(
        "the cluster codes of PAGA",
        {input.is_contiguous() ? int64_t{0} : input.numel() * static_cast<int64_t>(input.element_size()),
         8 * input.numel(), int64_t{16}},
        input.device().index(), " for " + std::to_string(input.numel()) + " cells");
    const torch::Tensor in = input.contiguous();
    const int64_t n = in.numel();
    torch::Tensor codes = torch::empty({n}, in.options().dtype(torch::kInt64));
    torch::Tensor flags = torch::zeros({2}, in.options().dtype(torch::kInt64));
    auto* max_plus_one = reinterpret_cast<unsigned long long*>(flags.data_ptr<int64_t>());
    int* negative = reinterpret_cast<int*>(flags.data_ptr<int64_t>() + 1);
    switch (in.scalar_type()) {
        case torch::kInt8: launch_widen<int8_t>(in, codes, max_plus_one, negative, stream); break;
        case torch::kInt16: launch_widen<int16_t>(in, codes, max_plus_one, negative, stream); break;
        case torch::kInt32: launch_widen<int32_t>(in, codes, max_plus_one, negative, stream); break;
        case torch::kInt64: launch_widen<int64_t>(in, codes, max_plus_one, negative, stream); break;
        default: TORCH_CHECK_TYPE(false, "category codes must be signed integers");
    }
    int64_t host[2] = {0, 0};
    C10_CUDA_CHECK(cudaMemcpyAsync(host, flags.data_ptr<int64_t>(), sizeof(host), cudaMemcpyDeviceToHost, stream));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    TORCH_CHECK_VALUE(static_cast<int32_t>(host[1]) == 0,
                      "cluster labels contain missing values (category code -1), which sc.tl.paga "
                      "cannot place in a cluster");
    Coding coding;
    coding.codes = codes;
    coding.n_clusters = host[0];
    return coding;
}

Coding code_numeric_cuda(const torch::Tensor& input) {
    TORCH_CHECK_VALUE(input.dim() == 1 && input.numel() >= 1,
                      "clusters must be a nonempty one-dimensional array");
    const c10::cuda::CUDAGuard guard(input.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK_VALUE(input.numel() <= static_cast<int64_t>(INT32_MAX), "too many cells for the CUB label sort");
    // The arrays of the coding do not split; each group is refused before it is made when the device cannot hold it
    // beside the arrays above: the copy of the labels when they are not in order, the keys and positions with their
    // sorted copies and the flag; the workspace of the sort, the heads, the ranks and the workspace of their scan;
    // the codes, the first cell of each cluster and the categories.
    const auto require = [&](const std::vector<int64_t>& blocks, const char* step) {
        memory::require_blocks_room("the cluster labels of PAGA", blocks, input.device().index(),
                                    std::string(" for ") + step + " of " + std::to_string(input.numel()) + " cells");
    };
    require({input.is_contiguous() ? int64_t{0} : input.numel() * static_cast<int64_t>(input.element_size()),
             8 * input.numel(), 8 * input.numel(), 8 * input.numel(), 8 * input.numel(), int64_t{4}},
            "the keys of the sort");
    const torch::Tensor in = input.contiguous();
    const int64_t n = in.numel();
    const auto i64 = in.options().dtype(torch::kInt64);
    torch::Tensor keys = torch::empty({n}, i64);
    torch::Tensor keys_sorted = torch::empty({n}, i64);
    torch::Tensor index = torch::empty({n}, i64);
    torch::Tensor index_sorted = torch::empty({n}, i64);
    torch::Tensor nan_flag = torch::zeros({1}, in.options().dtype(torch::kInt32));
    auto* k_in = reinterpret_cast<unsigned long long*>(keys.data_ptr<int64_t>());
    auto* k_out = reinterpret_cast<unsigned long long*>(keys_sorted.data_ptr<int64_t>());
    switch (in.scalar_type()) {
        case torch::kBool: launch_keys<bool>(in, k_in, index.data_ptr<int64_t>(), nan_flag.data_ptr<int>(), stream); break;
        case torch::kUInt8: launch_keys<uint8_t>(in, k_in, index.data_ptr<int64_t>(), nan_flag.data_ptr<int>(), stream); break;
        case torch::kInt8: launch_keys<int8_t>(in, k_in, index.data_ptr<int64_t>(), nan_flag.data_ptr<int>(), stream); break;
        case torch::kInt16: launch_keys<int16_t>(in, k_in, index.data_ptr<int64_t>(), nan_flag.data_ptr<int>(), stream); break;
        case torch::kInt32: launch_keys<int32_t>(in, k_in, index.data_ptr<int64_t>(), nan_flag.data_ptr<int>(), stream); break;
        case torch::kInt64: launch_keys<int64_t>(in, k_in, index.data_ptr<int64_t>(), nan_flag.data_ptr<int>(), stream); break;
        case torch::kFloat32: launch_keys<float>(in, k_in, index.data_ptr<int64_t>(), nan_flag.data_ptr<int>(), stream); break;
        case torch::kFloat64: launch_keys<double>(in, k_in, index.data_ptr<int64_t>(), nan_flag.data_ptr<int>(), stream); break;
        default:
            TORCH_CHECK_TYPE(false, "numeric cluster labels must be bool, integer, float32, or float64, got ",
                             in.scalar_type());
    }
    int nan_host = 0;
    C10_CUDA_CHECK(cudaMemcpyAsync(&nan_host, nan_flag.data_ptr<int>(), sizeof(int), cudaMemcpyDeviceToHost, stream));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    TORCH_CHECK_VALUE(nan_host == 0, "cluster labels contain NaN, which pd.Categorical treats as missing");

    size_t bytes = 0;
    C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, bytes, k_in, k_out, index.data_ptr<int64_t>(),
                                                   index_sorted.data_ptr<int64_t>(), static_cast<int>(n), 0, 64,
                                                   stream));
    {
        size_t scan_bytes = 0;
        C10_CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr, scan_bytes, static_cast<const int64_t*>(nullptr),
                                                     static_cast<int64_t*>(nullptr), static_cast<int>(n), stream));
        require({static_cast<int64_t>(bytes) + 1, 8 * n, 8 * n, static_cast<int64_t>(scan_bytes) + 1},
                "the sort and the ranks");
    }
    torch::Tensor scratch = torch::empty({static_cast<int64_t>(bytes) + 1}, in.options().dtype(torch::kUInt8));
    C10_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(scratch.data_ptr<uint8_t>(), bytes, k_in, k_out,
                                                   index.data_ptr<int64_t>(), index_sorted.data_ptr<int64_t>(),
                                                   static_cast<int>(n), 0, 64, stream));
    torch::Tensor heads = torch::empty({n}, i64);
    group_heads_kernel<<<grid_for(n, 256), 256, 0, stream>>>(k_out, n, heads.data_ptr<int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    torch::Tensor rank = torch::empty({n}, i64);
    bytes = 0;
    C10_CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr, bytes, heads.data_ptr<int64_t>(),
                                                 rank.data_ptr<int64_t>(), static_cast<int>(n), stream));
    torch::Tensor scan_scratch = torch::empty({static_cast<int64_t>(bytes) + 1}, in.options().dtype(torch::kUInt8));
    C10_CUDA_CHECK(cub::DeviceScan::InclusiveSum(scan_scratch.data_ptr<uint8_t>(), bytes, heads.data_ptr<int64_t>(),
                                                 rank.data_ptr<int64_t>(), static_cast<int>(n), stream));
    int64_t n_clusters = 0;
    C10_CUDA_CHECK(cudaMemcpyAsync(&n_clusters, rank.data_ptr<int64_t>() + (n - 1), sizeof(int64_t),
                                   cudaMemcpyDeviceToHost, stream));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    require({8 * n, 8 * n_clusters, n_clusters * static_cast<int64_t>(in.element_size())}, "the codes");
    torch::Tensor codes = torch::empty({n}, i64);
    torch::Tensor first = torch::empty({n_clusters}, i64);
    scatter_codes_kernel<<<grid_for(n, 256), 256, 0, stream>>>(
        index_sorted.data_ptr<int64_t>(), heads.data_ptr<int64_t>(), rank.data_ptr<int64_t>(), n,
        codes.data_ptr<int64_t>(), first.data_ptr<int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    torch::Tensor categories = torch::empty({n_clusters}, in.options());
    switch (in.scalar_type()) {
        case torch::kBool: launch_gather<bool>(in, first.data_ptr<int64_t>(), n_clusters, categories, stream); break;
        case torch::kUInt8: launch_gather<uint8_t>(in, first.data_ptr<int64_t>(), n_clusters, categories, stream); break;
        case torch::kInt8: launch_gather<int8_t>(in, first.data_ptr<int64_t>(), n_clusters, categories, stream); break;
        case torch::kInt16: launch_gather<int16_t>(in, first.data_ptr<int64_t>(), n_clusters, categories, stream); break;
        case torch::kInt32: launch_gather<int32_t>(in, first.data_ptr<int64_t>(), n_clusters, categories, stream); break;
        case torch::kInt64: launch_gather<int64_t>(in, first.data_ptr<int64_t>(), n_clusters, categories, stream); break;
        case torch::kFloat32: launch_gather<float>(in, first.data_ptr<int64_t>(), n_clusters, categories, stream); break;
        default: launch_gather<double>(in, first.data_ptr<int64_t>(), n_clusters, categories, stream); break;
    }
    Coding coding;
    coding.codes = codes;
    coding.n_clusters = n_clusters;
    coding.numeric_categories = categories;
    return coding;
}

}  // namespace paga_labels
}  // namespace tnx_pt
