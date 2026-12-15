/* CUDA torch glue of the native eigsh (Arnaud) replay. The input CSR stays
 * on the device: index narrowing and the float64 copy of the values are done
 * by the kernels below, the replay (dpt_arnaud_cuda.cu) keeps every
 * intermediate in device memory, and the descending reordering of the
 * outputs is a device kernel. Only integer validation flags are read back. */
#include "dpt_arnaud/dpt_arnaud_torch.h"
#include "dpt_arnaud/dpt_arnaud.h"
#include "memory_refusal.h"
#include "pseudotime_device_memory.cuh"
#include "pseudotime_memory.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>
#include <string>
#include <vector>
#include "kernel_code.h"

namespace tnx_pt {
namespace {

inline unsigned arnaud_grid(int64_t count) {
    int64_t blocks = (count + 255) / 256;
    if (blocks < 1) blocks = 1;
    if (blocks > 2147483647LL) blocks = 2147483647LL;
    return static_cast<unsigned>(blocks);
}

template <class Index>
__global__ void arnaud_narrow_indices(const Index* __restrict__ in, int64_t nnz, int64_t n,
                                      int* __restrict__ out, int* __restrict__ bad) {
    const int64_t e = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (e >= nnz) return;
    const int64_t col = static_cast<int64_t>(in[e]);
    if (col < 0 || col >= n) { atomicOr(bad, 1); out[e] = 0; return; }
    out[e] = static_cast<int>(col);
}

template <class Index>
__global__ void arnaud_widen_indptr(const Index* __restrict__ in, int64_t n, long long* __restrict__ out,
                                    int* __restrict__ bad) {
    const int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (i > n) return;
    out[i] = static_cast<long long>(in[i]);
    if (i == 0 && in[0] != 0) atomicOr(bad, 2);
    if (i < n && in[i + 1] < in[i]) atomicOr(bad, 2);
}

template <class Value>
__global__ void arnaud_widen_values(const Value* __restrict__ in, int64_t nnz, double* __restrict__ out,
                                    int* __restrict__ bad) {
    const int64_t e = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (e >= nnz) return;
    const double v = static_cast<double>(in[e]);  // exact float32 -> float64
    if (!isfinite(v)) atomicOr(bad, 4);
    out[e] = v;
}

__global__ void arnaud_descending(const double* __restrict__ evals, const double* __restrict__ evecs,
                                  const double* __restrict__ ritz, int64_t n, int64_t k,
                                  double* __restrict__ evals_out, double* __restrict__ evecs_out,
                                  double* __restrict__ ritz_out) {
    const int64_t idx = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
    if (idx < k) {
        evals_out[idx] = evals[k - 1 - idx];
        ritz_out[idx] = ritz[k - 1 - idx];
    }
    if (idx >= n * k) return;
    const int64_t i = idx / k, c = idx % k;
    evecs_out[idx] = evecs[i + n * (k - 1 - c)];  // (n, k) row-major output
}

TENEX_KERNEL_CODE_MODULE(arnaud_narrow_indices<int64_t>);   // (the module of this file, for the preload of its code, kernel_code.h)
}  // namespace

// The blocks of symmetric_eigen_arnaud_cuda in the order it makes them, all held until it returns: indptr64,
// indices32, values64, the flag, evals, evecs and ritz, the arena of the buffers of the eigensolver
// (arnaud_eigsh_device_bytes), then the descending copies of the outputs.
std::vector<int64_t> dpt_eigensolver_blocks(int64_t n, int64_t nnz, int64_t k) {
    const int64_t stored = std::max<int64_t>(nnz, 1);
    const int64_t arena = std::max<int64_t>(
        1, static_cast<int64_t>(tnx_dpt::arnaud_eigsh_device_bytes(n, static_cast<int>(k))));
    return {8 * (n + 1), 4 * stored, 8 * stored, 4, 8 * k, 8 * k * n, 8 * k, arena, 8 * k, 8 * n * k, 8 * k};
}

int64_t dpt_eigensolver_bytes(int64_t n, int64_t nnz, int64_t k, c10::DeviceIndex device) {
    return memory::blocks_need(dpt_eigensolver_blocks(n, nnz, k), device);
}

void require_dpt_eigensolver_room(int64_t n, int64_t nnz, int64_t k, c10::DeviceIndex device, const char* when) {
    memory::require_blocks_room(
        "the DPT eigensolver", dpt_eigensolver_blocks(n, nnz, k), device,
        std::string(" for ") + std::to_string(k) + " eigenpairs of " + std::to_string(n) + " cells and " +
            std::to_string(nnz) + " stored values of the transition matrix" + when + ": its Krylov basis and the "
            "copies of the matrix, taken at once");
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
symmetric_eigen_arnaud_cuda(const torch::Tensor& indptr_input, const torch::Tensor& indices_input,
                            const torch::Tensor& data_input, int64_t n_components, int64_t seed) {
    TORCH_CHECK(data_input.is_cuda() && indptr_input.is_cuda() && indices_input.is_cuda(),
                "symmetric_eigen_arnaud_cuda requires CUDA tensors");
    TORCH_CHECK(indptr_input.device() == data_input.device() && indices_input.device() == data_input.device(),
                "CSR arrays must be on one device");
    TORCH_CHECK(indptr_input.dim() == 1 && indices_input.dim() == 1 && data_input.dim() == 1,
                "CSR arrays must be one-dimensional");
    TORCH_CHECK(data_input.scalar_type() == torch::kFloat32 || data_input.scalar_type() == torch::kFloat64,
                "CSR data must be float32 or float64");
    TORCH_CHECK(indptr_input.scalar_type() == torch::kInt64 || indptr_input.scalar_type() == torch::kInt32,
                "CSR indptr must be int32 or int64");
    TORCH_CHECK(indices_input.scalar_type() == torch::kInt64 || indices_input.scalar_type() == torch::kInt32,
                "CSR indices must be int32 or int64");
    TORCH_CHECK(seed >= 0 && seed <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
                "the native DPT eigensolver reproduces numpy.random.RandomState(seed) and requires "
                "an integer seed in [0, 2**32 - 1]");
    const c10::cuda::CUDAGuard guard(data_input.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const int64_t n = indptr_input.numel() - 1;
    TORCH_CHECK(n >= 2, "the matrix needs at least two rows");
    TORCH_CHECK(n <= std::numeric_limits<int>::max(), "the native DPT eigensolver supports n < 2**31");
    const int64_t k = std::min<int64_t>(n - 1, n_components);
    TORCH_CHECK(k >= 1, "n_components must be positive");
    // (the room of the whole eigensolver before any of its allocations; the stages before it hold the matrix)
    require_dpt_eigensolver_room(n, indices_input.numel(), k, data_input.device().index(), "");
    torch::Tensor indptr_t = indptr_input.contiguous();
    torch::Tensor indices_t = indices_input.contiguous();
    torch::Tensor data_t = data_input.contiguous();
    const int64_t nnz = indices_t.numel();
    TORCH_CHECK(data_t.numel() == nnz, "CSR indices and data must have the same length");
    auto dev = data_input.device();
    torch::Tensor indptr64 = torch::empty({n + 1}, torch::TensorOptions().dtype(torch::kInt64).device(dev));
    torch::Tensor indices32 = torch::empty({std::max<int64_t>(nnz, 1)}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
    torch::Tensor values64 = torch::empty({std::max<int64_t>(nnz, 1)}, torch::TensorOptions().dtype(torch::kFloat64).device(dev));
    torch::Tensor flag = torch::zeros({1}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
    int* bad = flag.data_ptr<int>();
    long long* ip = reinterpret_cast<long long*>(indptr64.data_ptr<int64_t>());
    if (indptr_t.scalar_type() == torch::kInt64)
        arnaud_widen_indptr<<<arnaud_grid(n + 1), 256, 0, stream>>>(indptr_t.data_ptr<int64_t>(), n, ip, bad);
    else
        arnaud_widen_indptr<<<arnaud_grid(n + 1), 256, 0, stream>>>(indptr_t.data_ptr<int32_t>(), n, ip, bad);
    if (indices_t.scalar_type() == torch::kInt64)
        arnaud_narrow_indices<<<arnaud_grid(nnz), 256, 0, stream>>>(indices_t.data_ptr<int64_t>(), nnz, n,
                                                                     indices32.data_ptr<int>(), bad);
    else
        arnaud_narrow_indices<<<arnaud_grid(nnz), 256, 0, stream>>>(indices_t.data_ptr<int32_t>(), nnz, n,
                                                                     indices32.data_ptr<int>(), bad);
    if (data_t.scalar_type() == torch::kFloat32)
        arnaud_widen_values<<<arnaud_grid(nnz), 256, 0, stream>>>(data_t.data_ptr<float>(), nnz,
                                                                   values64.data_ptr<double>(), bad);
    else
        arnaud_widen_values<<<arnaud_grid(nnz), 256, 0, stream>>>(data_t.data_ptr<double>(), nnz,
                                                                   values64.data_ptr<double>(), bad);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    int host_bad = 0;
    long long host_last = 0;
    C10_CUDA_CHECK(cudaMemcpyAsync(&host_bad, bad, sizeof(int), cudaMemcpyDeviceToHost, stream));
    C10_CUDA_CHECK(cudaMemcpyAsync(&host_last, ip + n, sizeof(long long), cudaMemcpyDeviceToHost, stream));
    C10_CUDA_CHECK(cudaStreamSynchronize(stream));
    TORCH_CHECK(host_last == nnz, "CSR indptr[-1] must equal the number of stored entries");
    TORCH_CHECK(!(host_bad & 1), "CSR column index out of range");
    TORCH_CHECK(!(host_bad & 2), "CSR indptr must start at zero and be non-decreasing");
    TORCH_CHECK(!(host_bad & 4), "CSR data must be finite");
    auto f64 = torch::TensorOptions().dtype(torch::kFloat64).device(dev);
    torch::Tensor evals = torch::empty({k}, f64);
    torch::Tensor evecs = torch::empty({k, n}, f64);  // column-major (n, k)
    torch::Tensor ritz = torch::empty({k}, f64);
    // The buffers of the eigensolver, carved from one block of the PyTorch allocator (counted with the other blocks by
    // dpt_eigensolver_bytes) and kept until the eigensolver has returned.
    const int64_t arena_bytes = static_cast<int64_t>(tnx_dpt::arnaud_eigsh_device_bytes(n, static_cast<int>(k)));
    torch::Tensor arena =
        torch::empty({std::max<int64_t>(1, arena_bytes)}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
    struct ArenaScope {
        ArenaScope(void* base, int64_t bytes) { tnx_dpt::arnaud_use_device_arena(base, static_cast<unsigned long long>(bytes)); }
        ~ArenaScope() { tnx_dpt::arnaud_use_device_arena(nullptr, 0); }
    };
    auto solve = [&] {
        const ArenaScope scope(arena.data_ptr(), arena_bytes);
        return tnx_dpt::arnaud_eigsh_device(
            stream, n, static_cast<int>(k), 0, 0, 0.0, ip, indices32.data_ptr<int>(), values64.data_ptr<double>(),
            nullptr, seed, evals.data_ptr<double>(), evecs.data_ptr<double>(), ritz.data_ptr<double>(), nullptr, 0,
            nullptr, nullptr, nullptr, nullptr, nullptr);
    };
    // The eigensolver carves its buffers from the arena, which dpt_eigensolver_bytes counts: a failed allocation of
    // it (status -1000 - cudaErrorMemoryAllocation) is an out-of-memory error of the device, and no error of the
    // runtime stays behind for a later check. Its control block in page-locked host memory has a status of its own.
    constexpr int kOutOfMemory = -1000 - static_cast<int>(cudaErrorMemoryAllocation);
    const int status = solve();
    // (its page-locked control block is host memory: a shortage of host memory, MemoryError, which lowers no plan of
    // the device)
    if (status == tnx_dpt::kStatusPinnedHostMemory)
        throw tenex_memory::HostRefusal(std::string("the DPT eigensolver: ") + tnx_dpt::arnaud_status_message(status));
    if (status == kOutOfMemory) {
        (void)cudaGetLastError();
        tnx_pt::raise_device_out_of_memory("the DPT eigensolver", static_cast<size_t>(arena_bytes));
    }
    if (status <= -1000) (void)cudaGetLastError();
    TORCH_CHECK(status == 0, "the DPT eigensolver failed on CUDA with status ",
                status, ": ", tnx_dpt::arnaud_status_message(status));
    torch::Tensor values_desc = torch::empty({k}, f64);
    torch::Tensor vectors_desc = torch::empty({n, k}, f64);
    torch::Tensor ritz_desc = torch::empty({k}, f64);
    arnaud_descending<<<arnaud_grid(n * k), 256, 0, stream>>>(
        evals.data_ptr<double>(), evecs.data_ptr<double>(), ritz.data_ptr<double>(), n, k,
        values_desc.data_ptr<double>(), vectors_desc.data_ptr<double>(), ritz_desc.data_ptr<double>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {values_desc, vectors_desc, ritz_desc};
}

}  // namespace tnx_pt
