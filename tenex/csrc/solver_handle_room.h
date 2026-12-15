#pragma once

// The free memory of a device before a cuSOLVER handle is made there (cusolverDnCreate).
//
// A cuSOLVER handle takes device memory outside the allocator of PyTorch when it is made. A creation that fails part
// way for lack of that memory breaks the solves of cuSOLVER of the whole process: every later cusolverDnDgetrs fails
// with CUSOLVER_STATUS_EXECUTION_FAILED, also on handles made later with room. This holds for the first handle of the
// process and for every later one. A creation that finds far too little memory fails cleanly. The measurements
// (benchmarks/kernel_code/library_poison_probe.py, readings in benchmarks/kernel_code/readings) are these:
//   - RTX 2080 Ti: a first handle failed part way with 12 to 14 MiB free, a second one with 10 to 12 MiB free;
//   - RTX A5000: a first handle failed part way with 11 to 13 MiB free, a second one with 9 to 11 MiB free;
//   - RTX PRO 6000: a first handle failed part way with 81 to 97 MiB free, a second one with 65 to 95 MiB free.
// A failed cuBLAS handle breaks nothing, so cuBLAS is not guarded here (the same probe).
// So every cusolverDnCreate of the package, and every first use of the handle of PyTorch by a thread on a device, comes
// after require_solver_handle_room. The free memory of the device must hold the measured size of a handle and two
// pages more, after a release of the cached blocks of PyTorch that hold no tensor. Otherwise the call is refused with
// tenex_memory::DeviceRefusal before the creation.
// Under eager loading (CUDA_MODULE_LOADING=EAGER, kernel_code.h module_loading_eager) the first cusolverDnCreate of a
// process on a device loads all the modules of cuSOLVER there and, when no cuBLAS call came first, the image of cuBLAS
// too (its solves load none of the modules of the products of cuBLAS; solver_eager_image_bytes, blas_eager_image_bytes):
// the need holds them until they are loaded there (kernel_code.h image_resident), and the first solver call of PyTorch
// on a device loads more modules beyond them (torch_solver_eager_extra_bytes). An image that a call outside the package
// loaded is counted once more.
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>

#include "blas_handle_room.h"
#include "kernel_code.h"
#include "memory_refusal.h"

namespace tenex_code {

// The device memory that a cuSOLVER handle takes when it is made on a device of architecture `architecture` (the drop
// of the free memory at cusolverDnCreate in a fresh process, benchmarks/kernel_code/library_code_bytes.py, readings in
// benchmarks/kernel_code/readings).
inline uint64_t solver_handle_bytes(int architecture) {
    switch (architecture) {
        case 75:
            return 14680064;        // RTX 2080 Ti (library_code_sm75.jsonl)
        case 120:
            return 102760448;       // RTX PRO 6000 (library_code_sm120.jsonl)
        case 86:
            return 14680064;        // RTX A5000 (library_code_sm86.jsonl)
        case 89:
            return 14680064;        // RTX 4090 (eager_image_sm89.jsonl, LAZY)
        default:
            return 102760448;       // (an architecture without a reading: the largest reading)
    }
}

// The device memory that eager loading adds to the first cusolverDnCreate of a process on a device of architecture
// `architecture` after a cuBLAS call: all the modules of cuSOLVER, which lazy loading loads kernel by kernel (the create
// under CUDA_MODULE_LOADING=EAGER less the same under LAZY, after cublasCreate: benchmarks/kernel_code/
// eager_image_bytes.py, readings eager_image_sm*.jsonl).
inline uint64_t solver_eager_image_bytes(int architecture) {
    switch (architecture) {
        case 75:
            return 48234496;        // RTX 2080 Ti
        case 86:
            return 52428800;        // RTX A5000
        case 120:
            return 371195904;       // RTX PRO 6000
        case 89:
            return 52428800;        // RTX 4090
        default:
            return 371195904;       // (an architecture without a reading: the largest reading)
    }
}

// The device memory that the first solver call of PyTorch on a device of architecture `architecture` loads under eager
// loading beyond cusolverDnCreate (the first LU factorization of PyTorch less cusolverDnCreate alone, both under
// CUDA_MODULE_LOADING=EAGER as the first library call of a process: readings eager_image_sm*.jsonl).
inline uint64_t torch_solver_eager_extra_bytes(int architecture) {
    switch (architecture) {
        case 75:
            return 0;               // RTX 2080 Ti
        case 86:
            return 54525952;        // RTX A5000
        case 120:
            return 421527552;       // RTX PRO 6000
        case 89:
            return 54525952;        // RTX 4090
        default:
            return 421527552;       // (an architecture without a reading: the largest reading)
    }
}

inline int device_architecture(int device) {
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return major * 10 + minor;
}

// The images that a first cuSOLVER handle (and, with `torch`, the first solver call of PyTorch) still loads on `device`
// under eager loading (0 under lazy loading or once they are loaded there).
inline uint64_t solver_image_need(int device, bool torch) {
    if (!module_loading_eager()) return 0;
    const int architecture = device_architecture(device);
    uint64_t need = 0;
    if (!image_resident(kSolverImage, device)) need += solver_eager_image_bytes(architecture);
    // (the image of cuBLAS only: the solves load none of the modules of the products of cuBLAS, which a first
    // cublasDgemm after an LU factorization and an eigendecomposition of PyTorch still loads, 10 MiB on the RTX A5000)
    if (!image_resident(kBlasImage, device)) need += blas_eager_image_bytes(architecture);
    if (torch && !image_resident(kTorchSolverImage, device)) need += torch_solver_eager_extra_bytes(architecture);
    return need;
}

// The bytes of free memory that require_solver_handle_room asks for on `device`: the size of a handle and two pages,
// and the images that eager loading still loads with it (solver_image_need).
// The device memory that the next cuSOLVER handle of the process on `device` takes: solver_handle_bytes, less the
// shared part when a cuBLAS or cuSOLVER handle lives there already (blas_handle_room.h shared_handle_bytes).
inline uint64_t next_solver_handle_bytes(int device) {
    return solver_handle_bytes(device_architecture(device)) - kSharedHandleBytes + shared_handle_bytes(device);
}

inline uint64_t solver_handle_need(int device, bool torch = false) {
    return next_solver_handle_bytes(device) + 2 * kCodePage + solver_image_need(device, torch);
}

// Marks the images of a first solver handle on `device` as loaded, counted for the running call as memory that it
// holds (kernel_code.h call_code_loaded: a fresh process loads them again).
inline void note_solver_images(int device, bool torch) {
    // (the first cuSOLVER use of the call is reached, and the image of cuBLAS that it loads is no longer to come)
    clear_pending(kPendingSolver, device);
    if (module_loading_eager() && !image_resident(kBlasImage, device))
        take_pending(kPendingBlas, device, blas_eager_image_bytes(device_architecture(device)));
    const uint64_t images = solver_image_need(device, torch);
    if (images == 0) return;
    mark_image_resident(kSolverImage, device);
    mark_image_resident(kBlasImage, device);
    if (torch) mark_image_resident(kTorchSolverImage, device);
    if (device >= 0 && device < 64) call_code_loaded()[device].fetch_add(images);
}

// Refuses (tenex_memory::DeviceRefusal, before any cusolverDnCreate) when the free memory of the current device cannot
// hold a cuSOLVER handle and two pages (solver_handle_need), after a release of the cached blocks of PyTorch that hold
// no tensor (code_release_hook). `what` names the call in the refusal.
// The bytes that require_solver_handle_room charged the running call for the handle that the calling thread makes next,
// and the bytes charged for each live cuSOLVER handle of this shared object (charge_solver_handle), which
// destroy_solver_handle gives back: the shared part goes with the handle that took it.
TENEX_KERNEL_CODE_HIDDEN inline uint64_t& pending_solver_charge() {
    thread_local uint64_t charge = 0;
    return charge;
}
TENEX_KERNEL_CODE_HIDDEN inline std::mutex& charged_solver_mutex() {
    static std::mutex mutex;
    return mutex;
}
TENEX_KERNEL_CODE_HIDDEN inline std::unordered_map<const void*, uint64_t>& charged_solver_handles() {
    static std::unordered_map<const void*, uint64_t> charged;
    return charged;
}

// After cusolverDnCreate of a handle that require_solver_handle_room let the calling thread make on the current device:
// the handle counts among the live handles there (live_library_handles), with the bytes that the check charged.
inline void charge_solver_handle(cusolverDnHandle_t handle) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    add_live_library_handle(device, 1);
    const std::lock_guard<std::mutex> lock(charged_solver_mutex());
    charged_solver_handles()[handle] = pending_solver_charge();
    pending_solver_charge() = 0;
}

inline void require_solver_handle_room(const std::string& what, bool torch = false) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    const uint64_t need = solver_handle_need(device, torch);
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
    if (free_bytes >= need) {
        // (the images that eager loading loads with the handle that the caller makes now, and a handle of the package:
        // memory that the call holds, which a fresh process takes again; the handle of PyTorch counts at its note,
        // note_torch_solver_handle)
        note_solver_images(device, torch);
        if (!torch && device >= 0 && device < 64) {
            // (the handle that the caller makes now: charge_solver_handle counts it among the live handles with these
            // bytes, which destroy_solver_handle gives back)
            pending_solver_charge() = next_solver_handle_bytes(device);
            call_code_loaded()[device].fetch_add(pending_solver_charge());
        }
        return;
    }
    const uint64_t images = solver_image_need(device, torch);
    // (stated here itself: the first cuSOLVER use, and the image of cuBLAS when it loads with it)
    clear_pending(kPendingSolver, device);
    if (module_loading_eager() && !image_resident(kBlasImage, device))
        take_pending(kPendingBlas, device, blas_eager_image_bytes(device_architecture(device)));
    throw tenex_memory::DeviceRefusal(tenex_memory::refusal(
        what, need, static_cast<int64_t>(free_bytes), device,
        " for a handle of cuSOLVER and two pages beside it (" +
            tenex_memory::grouped(need - 2 * kCodePage - images) +
            " bytes, which the handle takes outside the allocator of PyTorch when it is made: a handle that fails part "
            "way for lack of memory breaks the solves of the process" +
            (images > 0 ? "; and " + tenex_memory::grouped(images) +
                              " bytes of the images of the libraries that CUDA_MODULE_LOADING=EAGER loads with it, "
                              "counted again when a call outside the package loaded them"
                        : "") +
            ")"));
}

// The devices on which the calling thread has the cuSOLVER handle of PyTorch (at::cuda::getCurrentCUDASolverDnHandle),
// as far as this shared object made sure of it (bit d).
TENEX_KERNEL_CODE_HIDDEN inline uint64_t& torch_solver_handle_devices() {
    thread_local uint64_t devices = 0;
    return devices;
}

// require_solver_handle_room before the first use of the handle of PyTorch by the calling thread on the current device
// (PyTorch makes it then, and keeps it for the thread); nothing once note_torch_solver_handle noted it.
inline void require_torch_solver_handle_room(const std::string& what) {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    if (device >= 0 && device < 64 && ((torch_solver_handle_devices() >> device) & 1u) != 0) return;
    require_solver_handle_room(what, true);
}

// Notes that the calling thread has the handle of PyTorch on the current device (after a call that made or used it).
// The first note of a thread on a device counts the handle for the running call, as memory that it holds
// (kernel_code.h call_code_loaded): a fresh process makes it again, so a refusal of the call states it.
inline void note_torch_solver_handle() {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    if (device < 0 || device >= 64 || ((torch_solver_handle_devices() >> device) & 1u) != 0) return;
    torch_solver_handle_devices() |= uint64_t{1} << device;
    // (once in the process: the pool of PyTorch gives a later thread the handle that an earlier thread left)
    if (!image_resident(kTorchSolverMade, device)) {
        call_code_loaded()[device].fetch_add(next_solver_handle_bytes(device));
        add_live_library_handle(device, 1);     // (the handle of PyTorch lives as long as the process)
    }
    mark_image_resident(kTorchSolverMade, device);
}

// cusolverDnDestroy of a handle of the package that was made on the current device after require_solver_handle_room:
// the running call no longer holds it.
inline void destroy_solver_handle(cusolverDnHandle_t handle) {
    if (handle == nullptr) return;
    (void)cusolverDnDestroy(handle);
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    uint64_t charged = solver_handle_bytes(device_architecture(device));
    {
        const std::lock_guard<std::mutex> lock(charged_solver_mutex());
        const auto it = charged_solver_handles().find(handle);
        if (it != charged_solver_handles().end()) {
            charged = it->second;
            charged_solver_handles().erase(it);
        }
    }
    add_live_library_handle(device, -1);
    release_call_held(device, charged);
}

}  // namespace tenex_code
