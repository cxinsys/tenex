// The one wording of a refusal for device memory, as tenex._memory_plan.memory_refusal writes it in Python: "<what>
// needs N bytes of device memory<detail>, and M bytes are available on GPU d", with the numbers in groups of three
// digits. `available` is the memory that the plan reads (the free memory of the device with the cached blocks of PyTorch
// that hold no tensor, less the reserves of the plans). tests/test_memory_edge_retry.py matches this wording.
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace tenex_memory {

inline std::string grouped(uint64_t value) {
    std::string digits = std::to_string(value);
    for (int at = static_cast<int>(digits.size()) - 3; at > 0; at -= 3) digits.insert(static_cast<size_t>(at), ",");
    return digits;
}

// The code of the kernels that the running call loaded on a device and the library handles that it made there
// (kernel_code.h call_loaded_code_bytes, which sets this hook in the shared objects that load kernel code; none
// elsewhere). Hidden: each shared object keeps its own.
#if defined(__GNUC__)
__attribute__((visibility("hidden")))
#endif
inline uint64_t (*&refusal_code_hook())(int) {
    static uint64_t (*hook)(int) = nullptr;
    return hook;
}

// The first uses that the running call declared and has not reached yet on a device (kernel_code.h pending_first_use),
// in the need only: memory that the call takes later. Hidden: each shared object keeps its own.
#if defined(__GNUC__)
__attribute__((visibility("hidden")))
#endif
inline uint64_t (*&refusal_pending_hook())(int) {
    static uint64_t (*hook)(int) = nullptr;
    return hook;
}

// Whether the declared first uses may hold the images of the libraries under eager loading (kernel_code.h
// module_loading_eager), which the text then names with the rule of an image that a call outside the package loaded.
#if defined(__GNUC__)
__attribute__((visibility("hidden")))
#endif
inline bool (*&refusal_pending_images_hook())() {
    static bool (*hook)() = nullptr;
    return hook;
}

// (device < 0: the text names no device) On a device, the code of the kernels that the running call loaded there
// (refusal_code_hook) is in both figures, as memory that the call holds: a fresh process loads it again, so a refusal of
// a first call states the need of a first call.
inline std::string refusal(const std::string& what, uint64_t need, int64_t available, int device = -1,
                           const std::string& detail = std::string()) {
    const uint64_t code = device >= 0 && refusal_code_hook() != nullptr ? refusal_code_hook()(device) : 0;
    if (code > 0) {
        need += code;
        available = (available > 0 ? available : 0) + static_cast<int64_t>(code);
    }
    const uint64_t later = device >= 0 && refusal_pending_hook() != nullptr ? refusal_pending_hook()(device) : 0;
    need += later;
    std::string text = what + " needs " + grouped(need) + " bytes of device memory" +
                       (code > 0 ? " (" + grouped(code) + " of them held by the call: the kernel code and the library "
                                   "handles that it made)" : std::string()) +
                       (later > 0 ? " (" + grouped(later) + " of them for the code and the libraries that the call "
                                    "loads later" +
                                    (refusal_pending_images_hook() != nullptr && refusal_pending_images_hook()()
                                         ? std::string(", with the images that eager loading loads with them, counted "
                                                       "again when a call outside the package loaded them")
                                         : std::string()) +
                                    ")" : std::string()) + detail + ", and " +
                       grouped(static_cast<uint64_t>(available > 0 ? available : 0)) + " bytes are available";
    if (device >= 0) text += " on GPU " + std::to_string(device);
    return text;
}

// The typed refusal of an extension that has no refusal type of its own (the pseudotime stages): a ValueError in Python
// that the extension registers as MemoryRefusalError and tenex.pseudotime._ext marks with
// tenex._memory_plan.register_refusal_type, so that the retry of a stage tells it from other ValueErrors.
struct DeviceRefusal : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

// The PyTorch caching allocator runs with settings whose segments the plans do not model (backend:cudaMallocAsync): a
// tenex._memory_plan.UnsupportedAllocatorSettings in Python (each extension registers it with that class as its base),
// raised before a plan counts on segments that the allocator does not make.
struct UnsupportedAllocatorSettings : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// A shortage of host memory (page-locked or pageable) of a stage on a device: a MemoryError in Python (registered by
// the pseudotime extension as HostMemoryError), which the retry of a stage passes to the caller at once without
// lowering the plans of a device.
struct HostRefusal : std::runtime_error {
    using std::runtime_error::runtime_error;
};

}  // namespace tenex_memory
