#pragma once

// The per-thread stack of the kernels of a CUDA module and the memory plans.
//
// The driver reserves the stack of every thread that can be resident on the device (the stack limit times the resident
// threads; the limit is 1,024 bytes by default, in units of 16 bytes) when it makes the context, out of the memory that
// cudaMemGetInfo then reports as used. When a kernel whose stack frame exceeds the limit launches, the driver raises the
// limit to that frame and reserves the difference then: measured with cudaMemGetInfo, 152 MiB for a frame of 1,568
// bytes and 740 MiB for one of 3,696 bytes on the RTX PRO 6000 (188 x 1,536 resident threads), 34 MiB for 1,520 bytes
// and 172 MiB for 3,600 bytes on the RTX 2080 Ti (68 x 1,024); the reservation stays until the limit is lowered. So a plan that reads the free memory before such a launch counts what that launch may
// still add (kernel_stack_growth), and nothing for the stack of the limit, which the free memory already lacks.
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

#include "kernel_code.h"
#include "kernel_frames.h"
#include "kernel_stack_stage.h"

namespace tenex_stack {

inline void* entry_point(const char* symbol, unsigned int version) {
    void* function = nullptr;
    cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
#if CUDART_VERSION >= 12050
    const cudaError_t error = cudaGetDriverEntryPointByVersion(symbol, &function, version, cudaEnableDefault, &status);
#else
    (void)version;
    const cudaError_t error = cudaGetDriverEntryPoint(symbol, &function, cudaEnableDefault, &status);
#endif
    if (error != cudaSuccess || status != cudaDriverEntryPointSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    return function;
}

// The functions of the driver that enumerate and load the kernels of a module (CUDA 12.4).
struct ModuleFunctions {
    int (*function_module)(void**, void*) = nullptr;             // cuFuncGetModule
    int (*function_count)(unsigned int*, void*) = nullptr;       // cuModuleGetFunctionCount
    int (*enumerate)(void**, unsigned int, void*) = nullptr;     // cuModuleEnumerateFunctions
    int (*load)(void*) = nullptr;                                // cuFuncLoad
    int (*attribute)(int*, int, void*) = nullptr;                // cuFuncGetAttribute
    bool complete() const {
        return function_module != nullptr && function_count != nullptr && enumerate != nullptr && load != nullptr &&
               attribute != nullptr;
    }
};

inline const ModuleFunctions& module_functions() {
    static const ModuleFunctions functions = [] {
        ModuleFunctions found;
        found.function_module = reinterpret_cast<int (*)(void**, void*)>(entry_point("cuFuncGetModule", 11000));
        found.function_count =
            reinterpret_cast<int (*)(unsigned int*, void*)>(entry_point("cuModuleGetFunctionCount", 12040));
        found.enumerate =
            reinterpret_cast<int (*)(void**, unsigned int, void*)>(entry_point("cuModuleEnumerateFunctions", 12040));
        found.load = reinterpret_cast<int (*)(void*)>(entry_point("cuFuncLoad", 12040));
        found.attribute = reinterpret_cast<int (*)(int*, int, void*)>(entry_point("cuFuncGetAttribute", 2020));
        return found;
    }();
    return functions;
}

constexpr int kLocalSizeBytes = 3;          // CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES

// The kernels of the groups registered by the translation units of this shared object (TENEX_KERNEL_STACK_GROUP), with
// their group. Hidden, so that every shared object that includes this header keeps its own list.
struct GroupedKernel {
    const void* kernel;
    unsigned group;
};
#if defined(__GNUC__)
__attribute__((visibility("hidden")))
#endif
inline std::vector<GroupedKernel>& grouped_kernels() {
    static std::vector<GroupedKernel> kernels;
    return kernels;
}

// The stack frame of one kernel on the current device (cudaFuncGetAttributes; 0 when the attribute is not given).
inline size_t kernel_frame_bytes(const void* kernel) {
    cudaFuncAttributes attributes{};
    if (cudaFuncGetAttributes(&attributes, kernel) == cudaSuccess) return attributes.localSizeBytes;
    cudaGetLastError();
    return 0;
}

// The largest stack frame of a thread (the local memory of CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, as cuobjdump -res-usage
// shows it) of the kernels of the CUDA module of `kernel` (a __global__ function of that module) on the current
// device that belong to no group (grouped_kernels), each of them loaded (a lazily loaded module loads a kernel, and
// takes device memory for its code, at its first launch: loading them here takes that memory before a plan reads the
// free memory); the frame of `kernel` alone (cudaFuncGetAttributes) when the driver does not enumerate the module.
// Kept for each device and kernel.
inline size_t module_frame_bytes(const void* kernel) {
    static std::mutex mutex;
    static std::map<std::pair<int, const void*>, size_t> frames;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    const std::lock_guard<std::mutex> lock(mutex);
    const auto known = frames.find({device, kernel});
    if (known != frames.end()) return known->second;
    size_t largest = kernel_frame_bytes(kernel);
    const ModuleFunctions& driver = module_functions();
    cudaFunction_t function = nullptr;
    void* module = nullptr;
    unsigned int count = 0;
    if (driver.complete() && cudaGetFuncBySymbol(&function, kernel) == cudaSuccess &&
        driver.function_module(&module, function) == 0 && driver.function_count(&count, module) == 0) {
        // (the functions of the kernels of the groups on this device, which the enumeration leaves out)
        std::vector<void*> grouped;
        for (const GroupedKernel& each : grouped_kernels()) {
            cudaFunction_t handle = nullptr;
            if (cudaGetFuncBySymbol(&handle, each.kernel) == cudaSuccess) grouped.push_back(handle);
        }
        std::vector<void*> functions(count);
        if (count > 0 && driver.enumerate(functions.data(), count, module) == 0) {
            largest = 0;
            for (void* each : functions) {
                int bytes = 0;
                if (driver.load(each) == 0 && driver.attribute(&bytes, kLocalSizeBytes, each) == 0 && bytes > 0 &&
                    std::find(grouped.begin(), grouped.end(), each) == grouped.end()) {
                    largest = std::max(largest, static_cast<size_t>(bytes));
                }
            }
        }
    }
    cudaGetLastError();
    frames[{device, kernel}] = largest;
    return largest;
}

// The device memory that a launch of a kernel with a stack frame of `frame` bytes may still take on the current device:
// the growth of the reservation of the driver when the frame exceeds the stack limit, (frame - limit) x resident threads
// in whole pages of 2 MiB and two pages more (the reservation differs from that product by -1.3 to +4.2 MiB on the RTX
// PRO 6000 and by -0.1 to +0.9 MiB on the RTX 2080 Ti, measured for limits of 1,025 to 8,192 bytes); 0 when the limit
// holds the frame.
inline size_t stack_growth_bytes(size_t frame) {
    size_t limit = 0;
    if (cudaDeviceGetLimit(&limit, cudaLimitStackSize) != cudaSuccess) {
        cudaGetLastError();
        limit = 0;
    }
    const size_t rounded = (frame + 15) / 16 * 16;
    if (rounded <= limit) return 0;
    int device = 0;
    int multiprocessors = 0;
    int threads = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&threads, cudaDevAttrMaxThreadsPerMultiProcessor, device) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    constexpr size_t kPage = size_t{2} << 20;
    const size_t growth = (rounded - limit) * static_cast<size_t>(multiprocessors) * static_cast<size_t>(threads);
    return (growth + kPage - 1) / kPage * kPage + 2 * kPage;
}

// The free memory that cudaMalloc never takes: the part of the free memory below a page (cudaMalloc takes whole pages
// of 2 MiB) and one page more, or what the driver keeps beside the context of another process when that is more, in
// whole pages (kernel_code.h page_rule_free, driver_keep_bytes: 2.5625 MiB on the RTX PRO 6000, so that with less than
// 0.5625 MiB below a page the room is one page less). A plan that reads the free memory counts it out with the launch
// reserve.
constexpr size_t kFreePageBytes = size_t{2} << 20;
inline size_t unusable_free_bytes(size_t free_bytes, int architecture) {
    return free_bytes - static_cast<size_t>(tenex_code::page_rule_free(free_bytes, architecture));
}
inline size_t unusable_free_bytes(size_t free_bytes) {
    return unusable_free_bytes(free_bytes, tenex_code::current_architecture());
}

// The kernels registered by the translation units of this shared object: one kernel of each CUDA module whose kernels
// its stages launch (TENEX_KERNEL_STACK_MODULE, at the load of the shared object). Hidden, so that every shared object
// that includes this header keeps its own list.
#if defined(__GNUC__)
__attribute__((visibility("hidden")))
#endif
inline std::vector<const void*>& registered_kernels() {
    static std::vector<const void*> kernels;
    return kernels;
}

inline bool register_kernel(const void* kernel) {
    registered_kernels().push_back(kernel);
    return true;
}

inline bool register_grouped_kernel(const void* kernel, unsigned group) {
    grouped_kernels().push_back(GroupedKernel{kernel, group});
    return true;
}

#define TENEX_KERNEL_STACK_JOIN_(a, b) a##b
#define TENEX_KERNEL_STACK_JOIN(a, b) TENEX_KERNEL_STACK_JOIN_(a, b)

// Registers the CUDA module of the translation unit through one of its kernels (at namespace scope, after the kernel),
// also for the preload of its code (kernel_code.h).
#define TENEX_KERNEL_STACK_MODULE(kernel)                                                                           \
    [[maybe_unused]] static const bool tenex_kernel_stack_module_registered =                                      \
        tenex_stack::register_kernel(reinterpret_cast<const void*>(&kernel)) &&                                    \
        tenex_code::register_code_kernel(reinterpret_cast<const void*>(&kernel))

// Registers a kernel of a registered module as one of the kernels of `group` (kernel_stack_stage.h: their stack is
// counted only by the plans of the stages that launch them), at namespace scope after the kernel.
#define TENEX_KERNEL_STACK_GROUP(kernel, group)                                                                     \
    [[maybe_unused]] static const bool TENEX_KERNEL_STACK_JOIN(tenex_kernel_stack_grouped_, __COUNTER__) =         \
        tenex_stack::register_grouped_kernel(reinterpret_cast<const void*>(&kernel), group)

// registered_frame_bytes of the kernels of `groups`, read from the cubins of the file without loading any code
// (kernel_frames.h): the frames of the functions of the module of each registered kernel that belong to no group, and
// those of the grouped kernels of `groups`. A kernel whose module the cubins do not show (no symbol table, or a
// compressed cubin without the zstd library) counts the largest frame of the architecture.
inline size_t unloaded_frame_bytes(unsigned groups, int architecture) {
    const tenex_code::ModuleFrames& frames = tenex_code::architecture_frames(architecture);
    std::set<std::string> grouped;
    size_t frame = 0;
    for (const GroupedKernel& each : grouped_kernels()) {
        const std::string name = tenex_code::host_kernel_name(each.kernel);
        grouped.insert(name);
        if ((each.group & groups) == 0) continue;
        bool found = false;
        for (const auto& module : frames.modules) {
            const auto known = module.find(name);
            if (!name.empty() && known != module.end()) {
                frame = std::max<size_t>(frame, known->second);
                found = true;
            }
        }
        if (!found) frame = std::max<size_t>(frame, frames.largest);
    }
    for (const void* kernel : registered_kernels()) {
        const std::string name = tenex_code::host_kernel_name(kernel);
        bool found = false;
        for (const auto& module : frames.modules) {
            if (name.empty() || module.find(name) == module.end()) continue;
            found = true;
            for (const auto& each : module)
                if (grouped.count(each.first) == 0) frame = std::max<size_t>(frame, each.second);
        }
        if (!found) frame = std::max<size_t>(frame, frames.largest);
    }
    return frame;
}

inline size_t stack_growth_bytes(size_t frame);

// The code of the registered modules on the current device, loaded before a plan reads the frames of their kernels
// (the attributes of a kernel load its code, which must not fail for lack of memory: kernel_code.h). When the free
// memory cannot hold the code, nothing loads and the call is refused (tenex_memory::DeviceRefusal) with what a first
// call takes beside its unit: the code and the stack of the launches of the stage (`groups`), whose frames are read
// from the cubins of the file (unloaded_frame_bytes); the memory available is the free memory by the page rule.
inline void require_registered_code(unsigned groups) {
    if (tenex_code::try_preload_module_code()) return;
    int device = 0;
    cudaGetDevice(&device);
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
    size_t free_bytes = 0, total = 0;
    if (cudaMemGetInfo(&free_bytes, &total) != cudaSuccess) free_bytes = 0;
    cudaGetLastError();
    const uint64_t code = tenex_code::pending_code_bytes(device);
    const uint64_t stack = stack_growth_bytes(unloaded_frame_bytes(groups, major * 10 + minor));
    tenex_code::take_pending(tenex_code::kPendingCode, device, code);   // (stated here itself)
    throw tenex_memory::DeviceRefusal(tenex_memory::refusal(
        "the first call of " + tenex_code::own_name() + " on the device", code + stack,
        static_cast<int64_t>(tenex_code::page_rule_free(free_bytes)), device,
        " (at least: " + tenex_memory::grouped(code) + " of them for the code of its kernels, " +
            tenex_memory::grouped(stack) + " for the stack) beside the memory of its unit, which a call sizes once the "
            "code is loaded" + tenex_code::code_detail(device)));
}

// The largest stack frame on the current device of the kernels of the registered modules that belong to no group
// (module_frame_bytes) and of the kernels of the groups in `groups`. The code of the registered modules is loaded first
// (require_registered_code): the attributes of a kernel load its code, which must not fail for lack of memory.
inline size_t registered_frame_bytes(unsigned groups) {
    require_registered_code(groups);
    size_t frame = 0;
    for (const void* kernel : registered_kernels()) frame = std::max(frame, module_frame_bytes(kernel));
    for (const GroupedKernel& each : grouped_kernels())
        if ((each.group & groups) != 0) frame = std::max(frame, kernel_frame_bytes(each.kernel));
    return frame;
}

// The largest stack frame of every kernel of the registered modules on the current device.
inline size_t registered_frame_bytes() { return registered_frame_bytes(groups::kAll); }

// What a launch of a kernel of the registered modules may still add to the stack reservation of the current device
// (stack_growth_bytes of the largest frame of every kernel): the launch reserve of a plan that reads the free memory now.
inline size_t kernel_stack_growth(unsigned groups);
inline size_t kernel_stack_growth() { return kernel_stack_growth(groups::kAll); }

// The launch reserve of a stage that launches the kernels of `groups` (for the tests).
// (a plan that counts the stack of its stage states it itself: the stack that the call declared is no longer to come,
// kernel_code.h pending_first_use)
inline size_t kernel_stack_growth(unsigned groups) {
    const size_t growth = stack_growth_bytes(registered_frame_bytes(groups));
    int device = 0;
    if (cudaGetDevice(&device) == cudaSuccess) tenex_code::clear_pending(tenex_code::kPendingStack, device);
    cudaGetLastError();
    return growth;
}

// Writes the stack frame of the kernels of each group of this shared object on device `device` into the registry of
// the stages (kernel_stack_stage.h), once for each device, so that the plans of the other extensions count the growth
// of the stages of this one by their groups.
#if defined(__GNUC__)
__attribute__((visibility("hidden")))
#endif
inline std::atomic<uint64_t>& published_frame_devices() {
    static std::atomic<uint64_t> published{0};
    return published;
}

inline void publish_group_frames(int device) {
    if (device < 0 || device >= kStageDevices) return;
    require_registered_code(stage_groups());    // (the attributes of the grouped kernels load their code)
    std::atomic<uint64_t>& published = published_frame_devices();
    const uint64_t bit = uint64_t{1} << device;
    if ((published.load() & bit) != 0) return;
    for (const GroupedKernel& each : grouped_kernels())
        publish_group_frame(device, each.group, static_cast<uint32_t>(kernel_frame_bytes(each.kernel)));
    published.fetch_or(bit);
}

// The launch reserve of the stage of the calling thread on the current device (kernel_stack_stage.h): the kernels of
// this shared object that belong to no group, those of the groups that the stage launches, and the kernels of the
// groups that the stages of every thread of every extension count on this device (they read the reserve there and have
// not ended), whose launches raise the stack limit of this device too; every kernel of this shared object outside a
// stage. For the plans of the extensions that define the stage state (TENEX_KERNEL_STACK_STAGE_DEFINE).
inline size_t stage_kernel_stack_growth() {
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) {
        cudaGetLastError();
        device = -1;
    }
    // (the frames of the groups of this shared object on the device, then the groups of this stage there, before the
    // groups of the others are read: of two stages that plan on the device at once, at least one counts both)
    publish_group_frames(device);
    note_reserve_read(device);
    const size_t frame = std::max(registered_frame_bytes(stage_groups()),
                                  static_cast<size_t>(stage_device_frame(device)));
    // (the plan states this stack itself: the stack that the call declared is no longer to come)
    tenex_code::clear_pending(tenex_code::kPendingStack, device);
    return stack_growth_bytes(frame);
}

}  // namespace tenex_stack
