// Host memory for the steps of the CUDA functions that run on one CPU core.
//
// Some steps of the CUDA functions are long chains of dependent operations whose order fixes
// the result bits (sequential binary64 or binary80 sums, the order of the host library sort).
// One GPU thread runs such a chain far slower than one CPU core, so these steps copy their
// operands to the host, run the host code of the CPU path, and copy the results back. The
// buffer is page-locked memory from DeviceAllocator::host_allocate when the allocator provides
// it, ordinary host memory otherwise. On release, page-locked memory is handed back with the
// stream (the allocator keeps it from reuse until the pending copies have completed); ordinary
// memory is released after the stream has been synchronized.
#pragma once

#if defined(TNX_TRAJ_WITH_CUDA)
#include <cstddef>
#include <cstdint>
#include <vector>

#include "traj_common.h"

namespace tnx_traj {

class HostStaging {
public:
    HostStaging(const DeviceAllocator& allocator, cudaStream_t stream, size_t bytes)
        : allocator_(allocator), stream_(stream) {
        bytes = bytes > 0 ? bytes : 1;
        if (allocator_.host_allocate != nullptr && allocator_.host_release != nullptr) {
            pointer_ = allocator_.host_allocate(bytes, allocator_.context);
            page_locked_ = pointer_ != nullptr;
        } else {
            ordinary_.resize((bytes + sizeof(double) - 1) / sizeof(double));
            pointer_ = ordinary_.data();
        }
    }
    ~HostStaging() {
        if (page_locked_) allocator_.host_release(pointer_, stream_, allocator_.context);
        else cudaStreamSynchronize(stream_);
    }
    HostStaging(const HostStaging&) = delete;
    HostStaging& operator=(const HostStaging&) = delete;
    // False when the page-locked allocation failed (the caller reports cuda_error).
    bool valid() const { return pointer_ != nullptr; }
    template <typename T>
    T* at(size_t byte_offset = 0) const {
        return reinterpret_cast<T*>(static_cast<char*>(pointer_) + byte_offset);
    }

private:
    const DeviceAllocator& allocator_;
    cudaStream_t stream_;
    void* pointer_ = nullptr;
    bool page_locked_ = false;
    std::vector<double> ordinary_;  // 8-byte aligned ordinary memory
};

}  // namespace tnx_traj
#endif
