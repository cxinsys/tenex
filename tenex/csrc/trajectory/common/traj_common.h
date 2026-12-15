// Declarations shared by the trajectory sources: status codes, diagnostics, the
// host/device function qualifier TNX_TRAJ_HD and the device allocator interface.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#if defined(__CUDACC__)
#include <cuda_runtime.h>
#define TNX_TRAJ_HD __host__ __device__ __forceinline__
#else
#define TNX_TRAJ_HD inline
#endif
#if defined(TNX_TRAJ_WITH_CUDA) && !defined(__CUDACC__)
#include <cuda_runtime_api.h>   // cudaStream_t for host-only translation units
#endif

namespace tnx_traj {
enum class Status : int32_t {
    ok = 0, invalid_argument = 1, unsupported = 2, tie_conflict = 3,
    reference_error = 4, numerical_failure = 5, cuda_error = 6, internal_error = 7,
    // A test switch requests a form of a kernel that this CPU or build does not support
    // (no automatic substitution); the diagnostics name the form and the instruction set.
    instruction_set_unavailable = 8,
    // A device workspace of the function could not be allocated (the device memory is short).
    out_of_memory = 9,
};
struct Diagnostics {
    std::string message;
    std::vector<std::string> warnings;
};
#if defined(TNX_TRAJ_WITH_CUDA)
struct DeviceAllocator {
    void* (*allocate)(size_t bytes, cudaStream_t stream, void* context);
    void  (*release)(void* pointer, cudaStream_t stream, void* context);
    void* context;
    // Optional page-locked host memory for the steps of the CUDA functions that run on one
    // CPU core (host_staging.h). host_release must keep the block from reuse until the work
    // enqueued on the stream so far has completed (copies from the block may be pending).
    // When host_allocate is null those steps use ordinary host memory; the results are the
    // same either way.
    void* (*host_allocate)(size_t bytes, void* context) = nullptr;
    void  (*host_release)(void* pointer, cudaStream_t stream, void* context) = nullptr;
};
#endif
}  // namespace tnx_traj
