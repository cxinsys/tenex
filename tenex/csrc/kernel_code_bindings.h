#pragma once

// The bindings of the preload of the code of the kernels of an extension of PyTorch (kernel_code.h), the same in every
// CUDA extension:
//   - _tenex_preload_code(device): loads the code of the registered modules of the extension on CUDA device `device`,
//     or refuses with MemoryRefusalError (tenex_memory::DeviceRefusal) before anything loads; tenex.kernels._loader
//     calls it before the first call of an extension on each device whose plans live in Python;
//   - kernel_code_size(device): the bytes of code of the extension for the architecture of the device (from its
//     fatbins); kernel_code_need(device): what its preload takes of the free memory of the device (the code in whole
//     pages; 0 once the code there is loaded);
//   - _tenex_begin_call_code(), _tenex_end_call_code() and _tenex_call_code(device): the code of the running call of
//     the calling thread (kernel_code.h call_loaded_code_bytes), which tenex._kernel_code begins and ends around a
//     public call and its refusals state as memory that the call holds;
//   - _tenex_set_call_words(address) and _tenex_add_call_code(device, bytes): the words of the process for the code and
//     the handles of the running call (kernel_code.h call_code_words), which tenex._kernel_code hands to every
//     extension, and a count on them;
//   - _tenex_set_image_words(address): the words of the process for the images of the libraries that eager loading
//     loaded on each device (kernel_code.h image_words), which tenex._kernel_code hands to every extension;
//   - _tenex_kernel_frames(device): every function of the registered modules on the device (loaded first) with its
//     frame from the cubins of the file (kernel_frames.h; -1 when they do not show it) and from the driver (for the
//     tests);
//   - the release of the cached blocks of PyTorch before the preload refuses (c10 emptyCache).
// `register_refusal`: whether these bindings register MemoryRefusalError for tenex_memory::DeviceRefusal (false in an
// extension that registers it already). `in_plans`: whether the plans of the extension preload the code themselves
// (through the launch reserve, kernel_stack.h); otherwise tenex._kernel_code.guard_code wraps every function of the
// module so that it preloads the code on the devices of its CUDA tensors first (_tenex_code_in_plans).
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <pybind11/pybind11.h>

#include <cstdint>

#include "kernel_code.h"
#include "kernel_frames.h"

namespace tenex_code {

template <class Module>
void define_code_bindings(Module& module, bool register_refusal, bool in_plans) {
    code_release_hook() = +[] { c10::cuda::CUDACachingAllocator::emptyCache(); };
    module.attr("_tenex_code_in_plans") = in_plans;
    if (register_refusal) {
        pybind11::register_local_exception<tenex_memory::DeviceRefusal>(module, "MemoryRefusalError",
                                                                         PyExc_ValueError);
    }
    module.def(
        "_tenex_preload_code",
        [](int64_t device) {
            const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
            preload_module_code();
        },
        pybind11::arg("device"),
        "Loads the code of the kernels of this extension on CUDA device `device` (kernel_code.h), once; refuses with "
        "MemoryRefusalError before anything loads when the free memory cannot hold it.");
    module.def(
        "kernel_code_size",
        [](int64_t device) {
            int major = 0, minor = 0;
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, static_cast<int>(device));
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, static_cast<int>(device));
            cudaGetLastError();
            return static_cast<int64_t>(code_bytes(major * 10 + minor));
        },
        pybind11::arg("device"),
        "The bytes of the code of the kernels of this extension for the architecture of CUDA device `device` (the "
        "ELF cubins of its fatbins, decompressed).");
    module.def(
        "kernel_code_need",
        [](int64_t device) { return static_cast<int64_t>(preload_need(static_cast<int>(device))); },
        pybind11::arg("device"),
        "What the preload of the code of this extension takes of the free memory of CUDA device `device`: the code in "
        "whole pages of 2 MiB, 0 once the code there is loaded.");
    module.def(
        "_tenex_try_preload_code",
        [](int64_t device) {
            const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
            return try_preload_module_code();
        },
        pybind11::arg("device"),
        "Loads the code of the kernels of this extension on CUDA device `device` when its free memory holds it; whether "
        "it is loaded there (nothing loads when it does not fit).");
    module.def("_tenex_begin_call_code", [] { begin_call_code(); },
               "Begins the code of a call of the calling thread (kernel_code.h).");
    module.def("_tenex_end_call_code", [] { end_call_code(); }, "Ends the code of a call of the calling thread.");
    module.def(
        "_tenex_set_call_words",
        [](uintptr_t address) { set_call_code_words(reinterpret_cast<uint64_t*>(address)); },
        pybind11::arg("address"),
        "Hands this extension the words of the process for the code and the handles of the running call "
        "(kernel_code.h call_code_words: 64 words at `address`, which tenex._kernel_code owns).");
    module.def(
        "_tenex_add_call_code",
        [](int64_t device, int64_t bytes) {
            if (device >= 0 && device < 64 && bytes > 0)
                call_code_loaded()[device].fetch_add(static_cast<uint64_t>(bytes));
        },
        pybind11::arg("device"), pybind11::arg("bytes"),
        "Counts `bytes` on CUDA device `device` for the running call (kernel_code.h call_code_loaded).");
    module.def(
        "_tenex_add_pending",
        [](int use, int64_t device, int64_t bytes) {
            if (use >= 0 && use <= 3 && device >= 0 && device < 64 && bytes > 0)
                pending_word(static_cast<PendingUse>(use), static_cast<int>(device))
                    .fetch_add(static_cast<uint64_t>(bytes));
        },
        pybind11::arg("use"), pybind11::arg("device"), pybind11::arg("bytes"),
        "Adds `bytes` to the first use `use` that the running call declares on CUDA device `device`.");
    module.def(
        "_tenex_take_pending",
        [](int use, int64_t device, int64_t bytes) {
            if (use >= 0 && use <= 3 && bytes > 0)
                take_pending(static_cast<PendingUse>(use), static_cast<int>(device), static_cast<uint64_t>(bytes));
        },
        pybind11::arg("use"), pybind11::arg("device"), pybind11::arg("bytes"),
        "Takes `bytes` off the first use `use` (0 code, 1 cuBLAS, 2 cuSOLVER, 3 stack) that the running call declared on CUDA "
        "device `device` (kernel_code.h pending_first_use).");
    module.def(
        "_tenex_set_image_words",
        [](uintptr_t address) { set_image_words(reinterpret_cast<uint64_t*>(address)); },
        pybind11::arg("address"),
        "Hands this extension the words of the process for the images of the libraries that eager loading loaded "
        "(kernel_code.h image_words: kImageWords (73) 64-bit words at `address`, which tenex._kernel_code owns).");
    module.def(
        "_tenex_call_code", [](int64_t device) { return static_cast<int64_t>(call_loaded_code_bytes(static_cast<int>(device))); },
        pybind11::arg("device"),
        "The code that the running call of the calling thread loaded on CUDA device `device`, in whole pages.");
    module.def(
        "_tenex_unusable_free_bytes",
        [](int64_t free_bytes, int64_t architecture) {
            const uint64_t free = static_cast<uint64_t>(std::max<int64_t>(0, free_bytes));
            return static_cast<int64_t>(free - page_rule_free(free, static_cast<int>(architecture)));
        },
        pybind11::arg("free_bytes"), pybind11::arg("architecture"),
        "(tests) The part of `free_bytes` of free memory that cudaMalloc never takes on a device of architecture "
        "`architecture` (75 for sm_75; the page rule, kernel_code.h page_rule_free).");
    module.def(
        "_tenex_refusal_text",
        [](int64_t need, int64_t available, int64_t device) {
            return tenex_memory::refusal("a unit", static_cast<uint64_t>(need), available, static_cast<int>(device));
        },
        pybind11::arg("need"), pybind11::arg("available"), pybind11::arg("device"),
        "(tests) A refusal of this extension in the one wording for a unit of `need` bytes beside `available` bytes on "
        "CUDA device `device` (memory_refusal.h: with the code of the kernels that the running call loaded).");
    module.def(
        "_tenex_cubin_frames",
        [](int64_t architecture) {
            const ModuleFrames& frames = architecture_frames(static_cast<int>(architecture));
            pybind11::list modules;
            for (const auto& each : frames.modules) {
                pybind11::dict functions;
                for (const auto& function : each) functions[pybind11::str(function.first)] = function.second;
                modules.append(functions);
            }
            return pybind11::make_tuple(modules, frames.complete);
        },
        pybind11::arg("architecture"),
        "(tests) The frames of the functions of the cubins of architecture `architecture` (75 for sm_75) in the file "
        "of this extension, one dict for each cubin (kernel_frames.h), and whether every cubin of it was read.");
    module.def(
        "_tenex_kernel_frames",
        [](int64_t device) {
            const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
            preload_module_code();
            int major = 0, minor = 0;
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, static_cast<int>(device));
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, static_cast<int>(device));
            const ModuleFrames& frames = architecture_frames(major * 10 + minor);
            using GetName = int (*)(const char**, void*);
            using GetAttribute = int (*)(int*, int, void*);
            const auto get_name = reinterpret_cast<GetName>(driver_entry("cuFuncGetName", 12030));
            const auto get_attribute = reinterpret_cast<GetAttribute>(driver_entry("cuFuncGetAttribute", 2020));
            const CodeFunctions& driver = code_functions();
            pybind11::list out;
            std::vector<void*> modules;
            for (const void* kernel : code_kernels()) {
                cudaFunction_t function = nullptr;
                void* module = nullptr;
                if (cudaGetFuncBySymbol(&function, kernel) != cudaSuccess ||
                    driver.function_module(&module, function) != 0) {
                    cudaGetLastError();
                    continue;
                }
                if (std::find(modules.begin(), modules.end(), module) != modules.end()) continue;
                modules.push_back(module);
                unsigned int count = 0;
                if (driver.function_count(&count, module) != 0 || count == 0) continue;
                std::vector<void*> functions(count);
                if (driver.enumerate(functions.data(), count, module) != 0) continue;
                for (void* each : functions) {
                    const char* name = nullptr;
                    int local = -1;
                    if (get_name == nullptr || get_name(&name, each) != 0 || name == nullptr) continue;
                    if (get_attribute != nullptr) get_attribute(&local, 3, each);     // (LOCAL_SIZE_BYTES)
                    int64_t parsed = -1;
                    for (const auto& map : frames.modules) {
                        const auto found = map.find(name);
                        if (found != map.end()) parsed = std::max<int64_t>(parsed, found->second);
                    }
                    out.append(pybind11::make_tuple(std::string(name), parsed, local));
                }
            }
            cudaGetLastError();
            return pybind11::make_tuple(out, frames.complete);
        },
        pybind11::arg("device"),
        "(tests) Every function of the registered modules of this extension on CUDA device `device` (their code loaded "
        "first): (name, frame from the cubins of the file or -1, frame from the driver), and whether every cubin of the "
        "architecture was read.");
}

}  // namespace tenex_code
