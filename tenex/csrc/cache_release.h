#pragma once

// The one release of the cache of the PyTorch allocator for the C++ stages of the package (release_cache_for), and the
// bytes of the segments that hold no tensor on a device. CUDA builds only.
#include <ATen/Context.h>
#include <c10/cuda/CUDACachingAllocator.h>

#include <algorithm>
#include <cstdint>

namespace tnx_pt::memory {

// The statistics and the snapshot of the PyTorch allocator need its initialization, which PyTorch makes lazily at the
// first CUDA operation of the process: before it they raise "Invalid device argument". A plan that reads them as the
// first CUDA work of a process (a native entry called before any tensor went to a device) initializes CUDA first.
inline void ensure_cuda_allocator() { at::globalContext().lazyInitDevice(c10::DeviceType::CUDA); }

// The bytes of the segments of the PyTorch allocator on `device` that hold no tensor (reserved beyond allocated, less
// the free parts of the segments that also hold tensors, which a release keeps).
inline int64_t unused_cached_bytes(c10::DeviceIndex device) {
    ensure_cuda_allocator();
    const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(device);
    const auto all = static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
    const int64_t unused = stats.reserved_bytes[all].current - stats.allocated_bytes[all].current;
    const int64_t split = unused > 0 ? stats.inactive_split_bytes[all].current : 0;
    return std::max<int64_t>(0, unused - split);
}

// The one release of the cache of PyTorch for the C++ stages: a unit that is `short_by` bytes short of the free
// memory of `device` (memory that the PyTorch allocator cannot give from its cache: the stack of a launch, cudaMalloc,
// the handles of cuBLAS and cuSOLVER) releases the cache only when that device holds segments without a tensor, and
// returns whether it did. No other case releases: a unit that fits without it does not.
// PyTorch 2.12.1 has no public release of the default pool of one device: c10/cuda/CUDACachingAllocator.h has
// emptyCache(MempoolId_t) and CUDAAllocator::emptyCache(MempoolId_t), c10/core/CachingDeviceAllocator.h has
// DeviceAllocator::emptyCache(MempoolId_t), none with a device (the native allocator loops over every device), and
// releasePool(device, MempoolId_t) frees a private pool (of CUDA graphs and torch.cuda.MemPool), not the default one;
// torch.cuda.empty_cache() takes no device either. So a release empties and synchronizes every GPU, and it is made
// only where it is needed. Two other ways were not taken: an allocation that cannot succeed on the device (the
// allocator then releases that device's cache before it raises) counts an out-of-memory error in the statistics of
// the allocator (num_ooms, which the plan tests read as a retry) and runs the observers of out-of-memory errors and
// the memory history of the user; and allocations in a private pool of their own, which releasePool frees for one
// device, would change the model of every planner.
inline bool release_cache_for(c10::DeviceIndex device, int64_t short_by) {
    if (short_by <= 0 || unused_cached_bytes(device) <= 0) return false;
    c10::cuda::CUDACachingAllocator::emptyCache();
    return true;
}

}  // namespace tnx_pt::memory
