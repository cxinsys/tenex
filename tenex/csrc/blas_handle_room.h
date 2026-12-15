#pragma once

// A cuBLAS handle of the package made with a typed refusal (create_blas_handle).
//
// A cuBLAS handle takes device memory outside the allocator of PyTorch when it is made, and cublasCreate fails with
// CUBLAS_STATUS_ALLOC_FAILED (or CUBLAS_STATUS_NOT_INITIALIZED) on a device that cannot hold it. Unlike a cuSOLVER
// handle (solver_handle_room.h), a cuBLAS handle that fails under lazy loading breaks no later call of the process: the
// later products, triangular solves and solves with room give the bits of a free device
// (benchmarks/kernel_code/library_poison_probe.py, tests/test_solver_handle_room.py). So under lazy loading the handle
// is not checked before it is made: a creation that fails for want of memory releases the cached blocks of PyTorch that
// hold no tensor and tries once more, and a second failure is refused with tenex_memory::DeviceRefusal.
//
// Under eager loading (CUDA_MODULE_LOADING=EAGER, kernel_code.h module_loading_eager) the first cuBLAS handle of a
// process on a device loads the image of cuBLAS and cuBLASLt there (blas_eager_image_bytes), and the first product of
// each kind (int8, float32, float64, float16) loads the modules of that kind beside it (blas_eager_product_bytes),
// which lazy loading loads kernel by kernel at their first launch. A handle is made for the products of its call
// (BlasProducts: the kinds that the call runs). So until the image and the modules of those kinds are loaded on the
// device (kernel_code.h image_resident), the handle is checked before it is made, for the handle, what still loads and
// two pages, and refused typed when the free memory cannot hold them; a creation that fails under eager loading is
// refused at once and never tried again. An image that a call outside the package loaded is not known to the package,
// which counts it once more.
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>

#include "kernel_code.h"
#include "memory_refusal.h"

namespace tenex_code {

// The device memory that a cuBLAS handle takes when it is made on a device of architecture `architecture`: the
// measured handles of the Gaussian TE (tenex/gaussian_te.py HANDLE_BYTES_MAX), at least those of PyTorch
// (benchmarks/kernel_code/readings library_code_sm*.jsonl, step cublas_handle).
inline uint64_t blas_handle_bytes(int architecture) {
    switch (architecture) {
        case 75:
            return uint64_t{10} << 20;      // RTX 2080 Ti
        case 86:
            return uint64_t{10} << 20;      // RTX A5000
        case 120:
            return uint64_t{66} << 20;      // RTX PRO 6000
        case 89:
            return uint64_t{10} << 20;      // RTX 4090 (readings eager_products_sm89.jsonl, LAZY)
        default:
            return uint64_t{66} << 20;      // (an architecture without a reading: the largest reading)
    }
}

// Shared library initialization overhead (cuBLAS / cuSOLVER) charged once when the first
// handle is created on a device and released when the last live handle on that device is destroyed.
constexpr uint64_t kSharedHandleBytes = uint64_t{2} << 20;

// The shared part for the next handle on `device`: kSharedHandleBytes while no handle of the package lives there
// (kernel_code.h live_library_handles), else nothing.
inline uint64_t shared_handle_bytes(int device) { return live_library_handles(device) > 0 ? 0 : kSharedHandleBytes; }

// The device memory that the next cuBLAS handle of the process on `device` (of architecture `architecture`) takes:
// blas_handle_bytes, less the shared part when a handle lives there already.
inline uint64_t next_blas_handle_bytes(int device, int architecture) {
    return blas_handle_bytes(architecture) - kSharedHandleBytes + shared_handle_bytes(device);
}

// The bytes that the running call was charged for each live cuBLAS handle of create_blas_handle in this shared object
// (next_blas_handle_bytes when it was made), which destroy_blas_handle gives back: the shared part goes with the handle
// that took it, also when a handle of PyTorch made beside it keeps that part on the device (the call no longer holds
// the handle of PyTorch either).
TENEX_KERNEL_CODE_HIDDEN inline std::mutex& charged_blas_mutex() {
    static std::mutex mutex;
    return mutex;
}
TENEX_KERNEL_CODE_HIDDEN inline std::unordered_map<const void*, uint64_t>& charged_blas_handles() {
    static std::unordered_map<const void*, uint64_t> charged;
    return charged;
}

// The kinds of products that a call runs on a cuBLAS handle (a mask): under eager loading the first product of each
// kind in a process loads the modules of that kind on the device (blas_eager_product_bytes). int8: cublasGemmEx of int8
// with int32 sums (the exact sums of mGTE and mHTE, the Ozaki paths of the Gaussian TE); float32: cublasSgemm and
// cublasSgemmStridedBatched; float64: cublasDgemm, cublasDgemv, cublasDdot and cublasDnrm2 (also the FP64 emulation
// of cuBLAS 13, which loads no module beyond them); float16: cublasGemmEx of float16 with float32 sums.
enum BlasProducts : unsigned {
    kBlasInt8 = 1u, kBlasFloat32 = 2u, kBlasFloat64 = 4u, kBlasFloat16 = 8u,
    kBlasProductsOfPyTorch = kBlasFloat32 | kBlasFloat64,     // the products of float32 and float64 of PyTorch
    kBlasAllProducts = kBlasInt8 | kBlasFloat32 | kBlasFloat64 | kBlasFloat16
};

// Additional device memory loaded by cuBLAS/cuBLASLt on the first handle creation under
// CUDA_MODULE_LOADING=EAGER, by SM architecture.
inline uint64_t blas_eager_image_bytes(int architecture) {
    constexpr uint64_t mib = uint64_t{1} << 20;
    switch (architecture) {
        case 75:
            return 142 * mib;       // RTX 2080 Ti
        case 86:
            return 160 * mib;       // RTX A5000
        case 89:
            return 182 * mib;       // RTX 4090
        case 120:
            return 478 * mib;       // RTX PRO 6000
        default:
            return 478 * mib;       // (an architecture without a reading: the largest reading)
    }
}

// The device memory that eager loading adds at the first product of the kind `kind` (one bit of BlasProducts) in a
// process on a device of architecture `architecture`, beyond the image of the handle: the largest over the processes
// read (the same readings, each kind alone after the handle and the kinds together, small and large shapes; the first
// products of PyTorch in float32 and float64 load the same modules as cublasSgemm and cublasDgemm). The int8 products
// of mGTE and mHTE keep more than a product of int8 alone: the first call of each under EAGER less the same call under
// LAZY, beyond the image and its float32 products (benchmarks/kernel_code/eager_first_call_bytes.py, 5 or 6 fresh
// processes for each, readings eager_first_call_sm*.jsonl: 4 MiB on the RTX 2080 Ti, 4 to 6 MiB on the RTX A5000 and
// the RTX 4090, 0 to 22 MiB on the RTX PRO 6000).
inline uint64_t blas_eager_product_bytes(int architecture, unsigned kind) {
    constexpr uint64_t mib = uint64_t{1} << 20;
    // {int8, float32, float64, float16}
    static constexpr uint64_t sm75[4] = {4, 0, 0, 2}, sm86[4] = {6, 24, 10, 20}, sm89[4] = {6, 24, 10, 20},
                              sm120[4] = {22, 26, 46, 22}, largest[4] = {22, 26, 46, 22};
    const uint64_t* table = architecture == 75 ? sm75 : architecture == 86 ? sm86 : architecture == 89 ? sm89
                            : architecture == 120 ? sm120 : largest;
    switch (kind) {
        case kBlasInt8:
            return table[0] * mib;
        case kBlasFloat32:
            return table[1] * mib;
        case kBlasFloat64:
            return table[2] * mib;
        case kBlasFloat16:
            return table[3] * mib;
        default:
            return 0;
    }
}

// The residence word of the modules of a kind of products (kernel_code.h LibraryImage).
inline LibraryImage blas_product_image(unsigned kind) {
    return kind == kBlasInt8 ? kBlasInt8Image : kind == kBlasFloat32 ? kBlasFloat32Image
           : kind == kBlasFloat64 ? kBlasFloat64Image : kBlasFloat16Image;
}

// What eager loading still loads on `device` (of architecture `architecture`) for a call that makes a cuBLAS handle and
// runs the products `products`: the image of the handle while it is not loaded there, and the modules of each kind of
// `products` not loaded there (0 under lazy loading).
inline uint64_t blas_eager_need(int device, int architecture, unsigned products) {
    if (!module_loading_eager()) return 0;
    uint64_t need = image_resident(kBlasImage, device) ? 0 : blas_eager_image_bytes(architecture);
    for (unsigned kind = 1; kind <= kBlasFloat16; kind <<= 1)
        if ((products & kind) != 0 && !image_resident(blas_product_image(kind), device))
            need += blas_eager_product_bytes(architecture, kind);
    return need;
}

// The architecture of `device` as 10 major + minor (0 when CUDA cannot tell).
inline int blas_device_architecture(int device) {
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
        cudaGetLastError();
        major = minor = 0;
    }
    return major * 10 + minor;
}

// The free memory that a cuBLAS handle on `device` for the products `products` asks for: the handle and two pages, and
// under eager loading what still loads with them (blas_eager_need).
inline uint64_t blas_handle_need(int device, unsigned products) {
    const int architecture = blas_device_architecture(device);
    return next_blas_handle_bytes(device, architecture) + 2 * kCodePage +
           blas_eager_need(device, architecture, products);
}

// The refusal of a cuBLAS handle on `device` for the products `products` for which `free_bytes` of free memory are left
// (blas_handle_need, and `extra` bytes beside it).
inline tenex_memory::DeviceRefusal blas_handle_refusal(const std::string& what, int device, size_t free_bytes,
                                                       const std::string& status, uint64_t extra, unsigned products) {
    const int architecture = blas_device_architecture(device);
    const uint64_t images = blas_eager_need(device, architecture, products);
    const uint64_t bytes = next_blas_handle_bytes(device, architecture);
    clear_pending(kPendingBlas, device);   // (stated here itself)
    const uint64_t need = std::max<uint64_t>(blas_handle_need(device, products) + extra, uint64_t{free_bytes} + 1);
    return tenex_memory::DeviceRefusal(tenex_memory::refusal(
        what, need, static_cast<int64_t>(free_bytes), device,
        " for a handle of cuBLAS" +
            std::string(images > 0 ? ", the code of cuBLAS that eager loading loads with it and its first products"
                                   : "") +
            " and two pages beside it (" + tenex_memory::grouped(bytes) + " bytes measured for the handle" +
            (images > 0 ? " and " + tenex_memory::grouped(images) +
                              " for the image and the modules of the products under CUDA_MODULE_LOADING=EAGER, "
                              "counted again when a call outside the package loaded them"
                        : "") +
            ", which it takes outside the allocator of PyTorch when it is made" + status + ")"));
}

// Refuses (tenex_memory::DeviceRefusal) when the free memory of `device` cannot hold a cuBLAS handle there for the
// products `products` (blas_handle_need), after a release of the cached blocks of PyTorch that hold no tensor
// (code_release_hook).
inline void require_blas_handle_room(const std::string& what, int device, unsigned products) {
    const uint64_t need = blas_handle_need(device, products);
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
    if (free_bytes < need) throw blas_handle_refusal(what, device, free_bytes, "", 0, products);
}

// Notes that a cuBLAS handle was made on `device` for the products `products`: the handle counts for the running call
// while it lives, as memory that it holds (kernel_code.h call_code_loaded: a fresh process makes it again;
// destroy_blas_handle takes it off), and under eager loading so do the image of cuBLAS and the modules of the kinds of
// `products` that load now, which are then marked as loaded there. `handle`: false for a handle that was there already
// (the pool of PyTorch gives a thread the handle that another thread left). A new handle counts among the live handles
// of the device (live_library_handles), with the shared part when it is the only one. Returns the bytes of the handle
// that the running call is charged (0 for a handle that was there already).
inline uint64_t note_blas_handle(int device, bool handle, unsigned products) {
    const int architecture = blas_device_architecture(device);
    const uint64_t charged = handle ? next_blas_handle_bytes(device, architecture) : 0;
    uint64_t held = charged;
    if (handle) add_live_library_handle(device, 1);
    clear_pending(kPendingBlas, device);   // (the first cuBLAS use of the call is reached)
    if (module_loading_eager()) {
        held += blas_eager_need(device, architecture, products);
        mark_image_resident(kBlasImage, device);
        for (unsigned kind = 1; kind <= kBlasFloat16; kind <<= 1)
            if ((products & kind) != 0) mark_image_resident(blas_product_image(kind), device);
    }
    if (device >= 0 && device < 64) call_code_loaded()[device].fetch_add(held);
    return charged;
}

// Under eager loading, the modules of the kinds `products` that a call runs on a cuBLAS handle made before (the handle
// of PyTorch of the thread) and that are not loaded on `device` yet (blas_eager_need): refused typed when the free memory,
// after a release of the cached blocks of PyTorch that hold no tensor (code_release_hook), cannot hold them and two
// pages; else marked as loaded there and counted for the running call, as memory that it holds. Nothing under lazy
// loading or once they are loaded.
inline void require_blas_products(const std::string& what, int device, unsigned products) {
    if (!module_loading_eager()) return;
    const int architecture = blas_device_architecture(device);
    const uint64_t modules = blas_eager_need(device, architecture, products);
    if (modules == 0) return;
    const uint64_t need = modules + 2 * kCodePage;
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
        throw tenex_memory::DeviceRefusal(tenex_memory::refusal(
            what, need, static_cast<int64_t>(free_bytes), device,
            " for the code of cuBLAS that the first products of the call load under CUDA_MODULE_LOADING=EAGER and two "
            "pages beside it (" + tenex_memory::grouped(modules) + " bytes, counted again when a call outside the "
            "package loaded it)"));
    }
    mark_image_resident(kBlasImage, device);
    for (unsigned kind = 1; kind <= kBlasFloat16; kind <<= 1)
        if ((products & kind) != 0) mark_image_resident(blas_product_image(kind), device);
    if (device >= 0 && device < 64) call_code_loaded()[device].fetch_add(modules);
}

// Records the bytes that the running call was charged for `handle` (charged_blas_handles).
inline void charge_blas_handle(cublasHandle_t handle, uint64_t charged) {
    const std::lock_guard<std::mutex> lock(charged_blas_mutex());
    charged_blas_handles()[handle] = charged;
}

// cublasDestroy of a handle that create_blas_handle made on the current device: the running call no longer holds it
// (the bytes that it was charged, charged_blas_handles), and it no longer counts among the live handles there.
inline void destroy_blas_handle(cublasHandle_t handle) {
    if (handle == nullptr) return;
    (void)cublasDestroy(handle);
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
    cudaGetLastError();
    uint64_t charged = blas_handle_bytes(major * 10 + minor);
    {
        const std::lock_guard<std::mutex> lock(charged_blas_mutex());
        const auto it = charged_blas_handles().find(handle);
        if (it != charged_blas_handles().end()) {
            charged = it->second;
            charged_blas_handles().erase(it);
        }
    }
    add_live_library_handle(device, -1);
    release_call_held(device, charged);
}

// cublasCreate(handle) on the current device. A failure for want of memory (CUBLAS_STATUS_ALLOC_FAILED or
// CUBLAS_STATUS_NOT_INITIALIZED) releases the cached blocks of PyTorch that hold no tensor (code_release_hook) and
// tries once more. A second such failure is refused (tenex_memory::DeviceRefusal) with the size of a handle and two
// pages as the need, at least the free memory and one byte. Any other status goes back to the caller. `products`: the
// kinds of products that the call runs on the handle (BlasProducts), whose modules eager loading loads.
inline cublasStatus_t create_blas_handle(cublasHandle_t* handle, const std::string& what, unsigned products) {
    const auto short_of_memory = [](cublasStatus_t status) {
        return status == CUBLAS_STATUS_ALLOC_FAILED || status == CUBLAS_STATUS_NOT_INITIALIZED;
    };
    int device = 0;
    cudaGetDevice(&device);
    cudaGetLastError();
    if (module_loading_eager()) {
        // (eager loading: the room of the handle and of what still loads for its products, before it is made; a
        // failure is refused at once)
        require_blas_handle_room(what, device, products);
        const cublasStatus_t status = cublasCreate(handle);
        if (status == CUBLAS_STATUS_SUCCESS) charge_blas_handle(*handle, note_blas_handle(device, true, products));
        if (!short_of_memory(status)) return status;
        cudaGetLastError();
        size_t free_bytes = 0, total = 0;
        if (cudaMemGetInfo(&free_bytes, &total) != cudaSuccess) free_bytes = 0;
        cudaGetLastError();
        throw blas_handle_refusal(what, device, free_bytes,
                                  "; cuBLAS status " + std::to_string(static_cast<int>(status)) +
                                      ", not tried again under eager loading", 0, products);
    }
    cublasStatus_t status = cublasCreate(handle);
    if (status == CUBLAS_STATUS_SUCCESS) charge_blas_handle(*handle, note_blas_handle(device, true, products));
    if (!short_of_memory(status)) return status;
    cudaGetLastError();
    if (code_release_hook() != nullptr) {
        code_release_hook()();
        status = cublasCreate(handle);
        if (status == CUBLAS_STATUS_SUCCESS) charge_blas_handle(*handle, note_blas_handle(device, true, products));
        if (!short_of_memory(status)) return status;
        cudaGetLastError();
    }
    size_t free_bytes = 0, total = 0;
    if (cudaMemGetInfo(&free_bytes, &total) != cudaSuccess) free_bytes = 0;
    cudaGetLastError();
    throw blas_handle_refusal(what, device, free_bytes,
                              "; cuBLAS status " + std::to_string(static_cast<int>(status)), 0, products);
}

}  // namespace tenex_code
