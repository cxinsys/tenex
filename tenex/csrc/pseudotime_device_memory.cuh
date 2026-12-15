// Device memory of the pseudotime stages outside the allocator of PyTorch (cudaMalloc buffers, the stream-ordered pool
// of the DPT eigensolver, the workspaces of cuBLAS and cuSOLVER). A failure for memory there is one of the stage: it
// must reach the retry of the stage (tenex._memory_plan.retry_out_of_memory) as torch.OutOfMemoryError, so that the
// stage runs again with smaller plans, and it must not stay behind as the last error of the runtime, which a later check
// of a kernel launch reads as its own (it then raised torch.AcceleratorError "out of memory" at the copy of the input in
// the next attempt). The blocks that PyTorch caches without a tensor are not free for these allocations: they are
// released, and the allocation is tried once more, before the error.
#pragma once

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <c10/util/Exception.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace tnx_pt {

// Raises torch.OutOfMemoryError for an allocation of `bytes` (0: a workspace of a library, of a size that it does not
// give) that `what` could not make on the current device, with the GPU and its free memory (the retry of the stage reads
// the GPU from "GPU n"). The last error of the runtime is cleared.
[[noreturn]] inline void raise_device_out_of_memory(const char* what, size_t bytes) {
    (void)cudaGetLastError();
    int device = -1;
    (void)cudaGetDevice(&device);
    size_t free_bytes = 0, total_bytes = 0;
    (void)cudaMemGetInfo(&free_bytes, &total_bytes);
    (void)cudaGetLastError();
    if (bytes == 0) {
        TORCH_CHECK_WITH(OutOfMemoryError, false, what, " could not allocate its workspace on GPU ", device, " with ",
                         free_bytes, " bytes free: out of memory");
    }
    TORCH_CHECK_WITH(OutOfMemoryError, false, what, " could not allocate ", bytes, " bytes on GPU ", device, " with ",
                     free_bytes, " bytes free: out of memory");
}

// cudaMalloc of `bytes` (at least 1) for `what`: on a failure for memory the cached blocks of PyTorch are released and
// the allocation is tried once more; a second failure raises torch.OutOfMemoryError (raise_device_out_of_memory). Other
// errors raise as C10_CUDA_CHECK does.
inline void* device_malloc(size_t bytes, const char* what) {
    void* pointer = nullptr;
    const size_t size = bytes == 0 ? 1 : bytes;
    cudaError_t status = cudaMalloc(&pointer, size);
    if (status == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        c10::cuda::CUDACachingAllocator::emptyCache();
        status = cudaMalloc(&pointer, size);
    }
    if (status == cudaErrorMemoryAllocation) raise_device_out_of_memory(what, size);
    C10_CUDA_CHECK(status);
    return pointer;
}

}  // namespace tnx_pt
