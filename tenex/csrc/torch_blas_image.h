#pragma once

// The cuBLAS handle of PyTorch made inside a check of its room (require_torch_blas_image), before the first product of
// PyTorch (at::matmul, at::mm) of a thread on a device in an extension.
//
// The first product of PyTorch of a thread on a device makes the cuBLAS handle of PyTorch for the thread
// (at::cuda::getCurrentCUDABlasHandle), outside the allocator, and its workspace for the stream, in the allocator
// (blas_workspace_bytes of tenex._memory_plan); under eager loading (kernel_code.h module_loading_eager) the first
// handle of the process on the device also loads the image of cuBLAS (blas_eager_image_bytes), and its first products
// of float32 and float64 the modules of those kinds (blas_eager_product_bytes, kBlasProductsOfPyTorch). So before the
// first product of a thread on a device the free memory must hold the handle, the segment of the workspace, what still
// loads of those while it is not loaded there, and two pages;
// else the stage is refused typed before the product. The check then makes the handle itself, so that the image loads
// inside it (and counts for the running call, as memory that it holds).
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "blas_handle_room.h"
#include "cache_release.h"

namespace tenex_code {

// The devices on which the calling thread has the cuBLAS handle of PyTorch, as far as this shared object made sure of
// it (bit d).
TENEX_KERNEL_CODE_HIDDEN inline uint64_t& torch_blas_handle_devices() {
    thread_local uint64_t devices = 0;
    return devices;
}

// The bytes of the cuBLAS workspace that PyTorch takes in its allocator for a handle and a stream on `device`
// (parseChosenWorkspaceSize of PyTorch 2.12, which libtorch does not export; tenex._memory_plan.blas_workspace_bytes):
// the ":SIZE:COUNT" pairs of CUBLAS_WORKSPACE_CONFIG (SIZE in KiB), else 32 MiB on devices of compute capability 9, 10
// and 12 and 8 MiB and 128 KiB on the others.
inline uint64_t torch_blas_workspace_bytes(int device) {
    const char* config = std::getenv("CUBLAS_WORKSPACE_CONFIG");
    if (config != nullptr) {
        uint64_t total = 0;
        bool found = false;
        const std::string text = config;
        size_t at = 0;
        while ((at = text.find(':', at)) != std::string::npos) {
            unsigned long long size = 0, count = 0;
            int used = 0;
            if (std::sscanf(text.c_str() + at, ":%llu:%llu%n", &size, &count, &used) == 2 && used > 0) {
                total += static_cast<uint64_t>(size) * 1024 * static_cast<uint64_t>(count);
                found = true;
                at += static_cast<size_t>(used);
            } else {
                ++at;
            }
        }
        if (found) return total;
    }
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess) {
        cudaGetLastError();
        major = 0;
    }
    if (major == 9 || major == 10 || major == 12) return uint64_t{4096} * 8 * 1024;
    return uint64_t{4096} * 1024 * 2 + uint64_t{16} * 1024 * 8;
}

// The segment that the allocator of PyTorch gives that workspace: a segment of 2 MiB for a block of at most 1 MiB, of
// 20 MiB for a block below 10 MiB, else the block in whole pages of 2 MiB.
inline uint64_t torch_blas_workspace_segment(int device) {
    constexpr uint64_t mib = uint64_t{1} << 20;
    const uint64_t size = torch_blas_workspace_bytes(device);
    if (size <= mib) return 2 * mib;
    if (size < 10 * mib) return 20 * mib;
    return (size + 2 * mib - 1) / (2 * mib) * (2 * mib);
}

// The bytes that the caching allocator of PyTorch can still reserve for a new segment on `device` under the memory
// fraction of the process (torch.cuda.set_per_process_memory_fraction), with its cached segments that hold no tensor,
// which it releases first: the bound of the allocator that the free memory of the device does not show (as
// pseudotime_memory.h device_room counts it); no bound (UINT64_MAX) without a fraction.
inline uint64_t torch_allocator_fraction_room(int device) {
    tnx_pt::memory::ensure_cuda_allocator();
    const auto index = static_cast<c10::DeviceIndex>(device);
    const double fraction = c10::cuda::CUDACachingAllocator::getMemoryFraction(index);
    if (!(fraction < 1.0)) return UINT64_MAX;
    size_t free_bytes = 0, total = 0;
    if (cudaMemGetInfo(&free_bytes, &total) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(index);
    const auto all = static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
    const int64_t reserved = stats.reserved_bytes[all].current;
    const int64_t unused = reserved - stats.allocated_bytes[all].current;
    const int64_t split = unused > 0 ? stats.inactive_split_bytes[all].current : 0;
    const int64_t releasable = std::max<int64_t>(0, unused - split);
    constexpr int64_t granule = int64_t{2} << 20;
    const int64_t bound = std::max<int64_t>(0, static_cast<int64_t>(fraction * static_cast<double>(total)) - reserved);
    return static_cast<uint64_t>(bound / granule * granule + releasable);
}

// Before the first product of PyTorch of the calling thread on the current device: refuses (tenex_memory::DeviceRefusal)
// when the free memory, after a release of the cached blocks of PyTorch that hold no tensor, cannot hold the cuBLAS
// handle of PyTorch, the segment of its workspace, the image of cuBLAS under eager loading while it is not loaded on
// the device, and two pages; else makes the handle and its workspace (at::cuda::getCurrentCUDABlasHandle), which load
// the image under eager loading. `products`: the kinds of the products of PyTorch that the call runs (BlasProducts),
// whose modules eager loading loads at their first product: counted with the handle, and once the thread has the handle there
// only those not loaded yet (require_blas_products). `what` names the call in the refusal.
inline void require_torch_blas_image(const std::string& what, unsigned products = kBlasProductsOfPyTorch) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    const uint64_t bit = device >= 0 && device < 64 ? uint64_t{1} << device : 0;
    if (bit != 0 && (torch_blas_handle_devices() & bit) != 0) {
        require_blas_products(what, device, products);
        return;
    }
    const uint64_t need = blas_handle_need(device, products) + torch_blas_workspace_segment(device);
    size_t free_bytes = 0, total = 0;
    if (cudaMemGetInfo(&free_bytes, &total) != cudaSuccess) {
        cudaGetLastError();
        free_bytes = 0;
    }
    if (free_bytes < need && code_release_hook() != nullptr) {
        code_release_hook()();
        if (cudaMemGetInfo(&free_bytes, &total) != cudaSuccess) {
            cudaGetLastError();
            free_bytes = 0;
        }
    }
    if (free_bytes < need) {
        throw blas_handle_refusal(what, device, free_bytes,
                                  "; with the workspace of PyTorch, " +
                                      tenex_memory::grouped(torch_blas_workspace_segment(device)) +
                                      " bytes in the segment that its allocator gives it",
                                  torch_blas_workspace_segment(device), products);
    }
    if (!image_resident(kTorchBlasMade, device)) {
        // (the workspace is a block of the caching allocator, which a memory fraction of the process bounds and the
        // free memory above does not show: its segment within that bound, else the workspace would run the allocator
        // out of memory inside getCurrentCUDABlasHandle)
        const uint64_t room = torch_allocator_fraction_room(device);
        const uint64_t segment = torch_blas_workspace_segment(device);
        if (room < segment) {
            throw tenex_memory::DeviceRefusal(tenex_memory::refusal(
                what, segment, static_cast<int64_t>(room), device,
                " for the segment of the workspace of the handle in the allocator of PyTorch (" +
                    tenex_memory::grouped(segment) + " bytes, within the memory that the process can take there)"));
        }
    }
    (void)at::cuda::getCurrentCUDABlasHandle();
    // (the handle, with the image when it loaded now, and the segment of the workspace: memory that the call holds,
    // which a fresh process takes again; once in the process, since the pool of PyTorch gives a later thread the
    // handle and the workspace that an earlier thread left)
    const bool made = !image_resident(kTorchBlasMade, device);
    note_blas_handle(device, made, products);
    if (made && device >= 0 && device < 64) call_code_loaded()[device].fetch_add(torch_blas_workspace_segment(device));
    if (bit != 0) torch_blas_handle_devices() |= bit;
    mark_image_resident(kTorchBlasMade, device);
}

// The kind of the products of PyTorch on tensors of the dtype `type` (BlasProducts): float32, float64, float16 (and
// bfloat16) or int8; both float kinds for another dtype.
inline unsigned blas_products_of(at::ScalarType type) {
    switch (type) {
        case at::kFloat:
            return kBlasFloat32;
        case at::kDouble:
            return kBlasFloat64;
        case at::kHalf:
        case at::kBFloat16:
            return kBlasFloat16;
        case at::kChar:
            return kBlasInt8;
        default:
            return kBlasProductsOfPyTorch;
    }
}

// require_torch_blas_image on the device of `rows` when they are on a CUDA device (nothing for host rows), for products
// of their dtype and of `extra` kinds (blas_products_of).
inline void require_torch_blas_image(const at::Tensor& rows, const std::string& what, unsigned extra = 0) {
    if (!rows.is_cuda()) return;
    const c10::cuda::CUDAGuard guard(rows.device());
    require_torch_blas_image(what, blas_products_of(rows.scalar_type()) | extra);
}

}  // namespace tenex_code
