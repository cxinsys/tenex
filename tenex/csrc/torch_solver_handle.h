#pragma once

// The cuSOLVER handle of PyTorch for the current device and stream (at::cuda::getCurrentCUDASolverDnHandle, the handle
// that torch.linalg uses), so that no other handle is made. It lives in the linear algebra library of PyTorch
// (libtorch_cuda_linalg), which PyTorch loads at its first CUDA linear algebra call; when it has not been loaded yet it
// is loaded here from the directory of libtorch_cuda, as PyTorch loads it. Make it after
// tenex_code::require_torch_solver_handle_room (solver_handle_room.h).
#include <ATen/cuda/CUDAContext.h>
#include <c10/util/Exception.h>
#include <cusolverDn.h>
#if !defined(_WIN32)
#include <dlfcn.h>
#endif

#include <string>

namespace tenex_code {

inline cusolverDnHandle_t torch_solver_handle() {
#if defined(_WIN32)
    // (Windows: the linear algebra of PyTorch is part of torch_cuda.dll, which the extension links)
    return at::cuda::getCurrentCUDASolverDnHandle();
#else
    using Getter = cusolverDnHandle_t (*)();
    static const Getter getter = [] {
        const char* symbol = "_ZN2at4cuda28getCurrentCUDASolverDnHandleEv";
        void* found = dlsym(RTLD_DEFAULT, symbol);
        if (found == nullptr) {
            Dl_info info{};
            if (dladdr(reinterpret_cast<void*>(&at::cuda::getCurrentCUDABlasHandle), &info) != 0 &&
                info.dli_fname != nullptr) {
                std::string path(info.dli_fname);
                path = path.substr(0, path.rfind('/') + 1) + "libtorch_cuda_linalg.so";
                if (void* library = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL)) found = dlsym(library, symbol);
            }
        }
        TORCH_CHECK(found != nullptr, "the cuSOLVER handle of PyTorch (at::cuda::getCurrentCUDASolverDnHandle in "
                    "libtorch_cuda_linalg) is not available");
        return reinterpret_cast<Getter>(found);
    }();
    return getter();
#endif
}

}  // namespace tenex_code
