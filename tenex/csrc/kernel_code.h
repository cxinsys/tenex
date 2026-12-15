#pragma once

// The code of the kernels of the CUDA modules of a shared object, loaded on a device before the first launch of any of
// them there.
//
// With lazy loading (CUDA_MODULE_LOADING=LAZY, the default) the driver loads the code of a kernel at its first launch,
// out of the free memory of the device. A load that finds too little free memory fails, and the kernel stays unusable
// for the process: a later launch of it returns cudaErrorUnknown even after the memory is free again, and a cuFuncLoad
// that succeeds afterwards does not repair it (measured on the RTX 2080 Ti, driver 590). So the first plan of a call on
// a device (kernel_stack.h stage_kernel_stack_growth), or the entry of an extension whose plans live in Python
// (kernel_code_bindings.h), loads the code of every function of the registered modules of the shared object first
// (preload_module_code): when the free memory of the device cannot hold that code and two pages, it refuses with the
// typed refusal of the device before anything loads or launches, and a later call with room loads the code and runs.
// A load that fails anyway (another process took the memory in between) is never marked as done, and the call is
// refused. The size of the code is that of the ELF cubins of the architecture of the device in the .nv_fatbin section
// of the file of the shared object (decompressed; read once), an upper bound of the code that the driver loads.
//
// A module is registered with TENEX_KERNEL_CODE_MODULE(kernel) (or TENEX_KERNEL_STACK_MODULE/_GROUP of kernel_stack.h,
// which register its module too), at namespace scope after one of its kernels; every translation unit with kernels
// registers its module (tests/test_kernel_code_preload.py scans the sources).
#include <cuda_runtime.h>
#include <cuda/atomic>

#if defined(_WIN32)
// (Windows: the one Win32 function of this header, as kernel32 declares it; <windows.h> stays out of the translation
// units that include this header, since its macros, such as near, far and OUT, would replace names of their sources)
extern "C" __declspec(dllimport) unsigned long __stdcall GetCurrentThreadId(void);
#else
#include <dlfcn.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "memory_refusal.h"

#if defined(__GNUC__)
#define TENEX_KERNEL_CODE_HIDDEN __attribute__((visibility("hidden")))
#else
#define TENEX_KERNEL_CODE_HIDDEN
#endif

namespace tenex_code {

// One kernel of each registered module of this shared object. Hidden: each shared object keeps its own list.
TENEX_KERNEL_CODE_HIDDEN inline std::vector<const void*>& code_kernels() {
    static std::vector<const void*> kernels;
    return kernels;
}

inline bool register_code_kernel(const void* kernel) {
    code_kernels().push_back(kernel);
    return true;
}

#define TENEX_KERNEL_CODE_JOIN_(a, b) a##b
#define TENEX_KERNEL_CODE_JOIN(a, b) TENEX_KERNEL_CODE_JOIN_(a, b)
// Registers the CUDA module of the translation unit for the preload of its code (at namespace scope, after the kernel).
#define TENEX_KERNEL_CODE_MODULE(kernel)                                                                            \
    [[maybe_unused]] static const bool TENEX_KERNEL_CODE_JOIN(tenex_kernel_code_module_, __COUNTER__) =            \
        tenex_code::register_code_kernel(reinterpret_cast<const void*>(&kernel))

// The functions of the driver that this header calls (through the runtime, so that no library of the driver is linked).
struct CodeFunctions {
    int (*function_module)(void**, void*) = nullptr;             // cuFuncGetModule
    int (*function_count)(unsigned int*, void*) = nullptr;       // cuModuleGetFunctionCount
    int (*enumerate)(void**, unsigned int, void*) = nullptr;     // cuModuleEnumerateFunctions
    int (*load)(void*) = nullptr;                                // cuFuncLoad
    int (*is_loaded)(int*, void*) = nullptr;                     // cuFuncIsLoaded
    bool complete() const {
        return function_module != nullptr && function_count != nullptr && enumerate != nullptr && load != nullptr &&
               is_loaded != nullptr;
    }
};

inline void* driver_entry(const char* symbol, unsigned int version) {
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

inline const CodeFunctions& code_functions() {
    static const CodeFunctions functions = [] {
        CodeFunctions found;
        found.function_module = reinterpret_cast<int (*)(void**, void*)>(driver_entry("cuFuncGetModule", 11000));
        found.function_count =
            reinterpret_cast<int (*)(unsigned int*, void*)>(driver_entry("cuModuleGetFunctionCount", 12040));
        found.enumerate =
            reinterpret_cast<int (*)(void**, unsigned int, void*)>(driver_entry("cuModuleEnumerateFunctions", 12040));
        found.load = reinterpret_cast<int (*)(void*)>(driver_entry("cuFuncLoad", 12040));
        found.is_loaded = reinterpret_cast<int (*)(int*, void*)>(driver_entry("cuFuncIsLoaded", 12040));
        return found;
    }();
    return functions;
}

// Whether the driver loads the modules of this process eagerly (CUDA_MODULE_LOADING=EAGER, fixed when the process
// starts CUDA): cuModuleGetLoadingMode (CU_MODULE_EAGER_LOADING, 1), or the variable itself when the driver has no such
// query. Under eager loading the driver loads the code of a shared object into every context when the shared object
// loads (tenex._kernel_code.check_eager_import), and the first call of a library in a context loads all the modules of
// the library (blas_eager_image_bytes, solver_eager_image_bytes).
inline bool module_loading_eager() {
    static const bool eager = [] {
        const auto query = reinterpret_cast<int (*)(int*)>(driver_entry("cuModuleGetLoadingMode", 11070));
        int mode = 0;
        if (query != nullptr && query(&mode) == 0) return mode == 1;
        const char* value = std::getenv("CUDA_MODULE_LOADING");
        std::string text = value == nullptr ? "" : value;
        text.erase(0, text.find_first_not_of(" \t"));
        text.erase(text.find_last_not_of(" \t") + 1);
        for (char& c : text) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        return text == "EAGER";
    }();
    return eager;
}

// The images of the libraries that eager loading has loaded on the devices of the process, bit d of a word for device
// d: the modules of cuBLAS with cuBLASLt (kBlasImage), of cuSOLVER (kSolverImage), and the modules that the first
// solver call of PyTorch loads beyond them (kTorchSolverImage). The words are those of the process, which
// tenex._kernel_code owns and hands to every extension when it loads (_tenex_set_image_words), so that an image that
// one extension loaded counts for all; until then each shared object has words of its own. An image that a library
// call outside the package loaded (a handle that the package never saw) is not in the words, and a plan counts it once
// more.
// (words 3 and 4: the devices on which the cuBLAS and the cuSOLVER handle of PyTorch were made, which a declared first
// use no longer counts; words 5 to 68: for each device the cuBLAS and cuSOLVER handles of the process that live there
// as far as the package knows them, blas_handle_room.h live_library_handles; words 69 to 72: the modules of cuBLAS that
// eager loading loads only at the first product of a kind, int8, float32, float64 and float16, beyond the image of
// cublasCreate, blas_handle_room.h blas_eager_product_bytes)
enum LibraryImage : int {
    kBlasImage = 0, kSolverImage = 1, kTorchSolverImage = 2, kTorchBlasMade = 3, kTorchSolverMade = 4,
    kLiveLibraryHandles = 5, kBlasInt8Image = 5 + 64, kBlasFloat32Image = 6 + 64, kBlasFloat64Image = 7 + 64,
    kBlasFloat16Image = 8 + 64, kImageWords = 9 + 64
};
TENEX_KERNEL_CODE_HIDDEN inline uint64_t*& image_words() {
    static uint64_t own[kImageWords] = {};
    static uint64_t* words = own;
    return words;
}
// The same process-owned 64-bit words are shared across extensions. Use
// system-scope references for host atomics on both MSVC and GNU toolchains.
using ImageWord = cuda::atomic_ref<uint64_t, cuda::thread_scope_system>;
inline uint64_t load_image_word(int index) {
    return ImageWord(image_words()[index]).load(cuda::std::memory_order_acquire);
}
inline bool image_resident(LibraryImage image, int device) {
    if (device < 0 || device >= 64) return false;
    return ((load_image_word(image) >> device) & 1u) != 0;
}
inline void mark_image_resident(LibraryImage image, int device) {
    if (device >= 0 && device < 64)
        ImageWord(image_words()[image]).fetch_or(uint64_t{1} << device, cuda::std::memory_order_acq_rel);
}
// The cuBLAS and cuSOLVER handles that live on `device` as far as the package knows them (made by create_blas_handle,
// after require_solver_handle_room, and the handles of PyTorch once made through the package; a handle that a library
// made outside the package is not counted).
inline uint64_t live_library_handles(int device) {
    if (device < 0 || device >= 64) return 0;
    return load_image_word(kLiveLibraryHandles + device);
}
// Counts a handle made (+1) or destroyed (-1) on `device`; returns the count after it.
inline uint64_t add_live_library_handle(int device, int delta) {
    if (device < 0 || device >= 64) return 0;
    ImageWord word(image_words()[kLiveLibraryHandles + device]);
    if (delta > 0) {
        const uint64_t increment = static_cast<uint64_t>(delta);
        return word.fetch_add(increment, cuda::std::memory_order_acq_rel) + increment;
    }
    uint64_t now = word.load(cuda::std::memory_order_acquire);
    while (now > 0 && !word.compare_exchange_weak(now, now - 1, cuda::std::memory_order_acq_rel,
                                                 cuda::std::memory_order_acquire)) {
    }
    return now > 0 ? now - 1 : 0;
}
// Hands the words of the process to this shared object (the bits that it marked on its own words go there too, and the
// handles that it counted).
inline void set_image_words(uint64_t* words) {
    if (words == nullptr || words == image_words()) return;
    for (int image = 0; image < kLiveLibraryHandles; ++image)
        ImageWord(words[image]).fetch_or(load_image_word(image), cuda::std::memory_order_acq_rel);
    for (int word = kLiveLibraryHandles; word < kLiveLibraryHandles + 64; ++word)
        ImageWord(words[word]).fetch_add(load_image_word(word), cuda::std::memory_order_acq_rel);
    for (int image = kLiveLibraryHandles + 64; image < kImageWords; ++image)
        ImageWord(words[image]).fetch_or(load_image_word(image), cuda::std::memory_order_acq_rel);
    image_words() = words;
}

// --- the size of the code, from the fatbins of the file of the shared object -----------------------------------------

template <class T>
inline T read_at(const std::string& data, size_t at) {
    T value{};
    if (at + sizeof(T) <= data.size()) std::memcpy(&value, data.data() + at, sizeof(T));
    return value;
}

// The .nv_fatbin section of the ELF file `path` (empty when the file has none or cannot be read).
inline std::string fatbin_section(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) return {};
    std::string header(64, '\0');
    if (!file.read(&header[0], 64) || header.compare(0, 4, "\x7f" "ELF") != 0 || header[4] != 2) return {};
    const uint64_t shoff = read_at<uint64_t>(header, 0x28);
    const uint16_t shentsize = read_at<uint16_t>(header, 0x3A);
    const uint16_t shnum = read_at<uint16_t>(header, 0x3C);
    const uint16_t shstrndx = read_at<uint16_t>(header, 0x3E);
    if (shentsize < 64 || shnum == 0 || shstrndx >= shnum) return {};
    std::string sections(static_cast<size_t>(shentsize) * shnum, '\0');
    file.seekg(static_cast<std::streamoff>(shoff));
    if (!file.read(&sections[0], static_cast<std::streamsize>(sections.size()))) return {};
    const auto offset = [&](uint16_t index) { return read_at<uint64_t>(sections, index * shentsize + 0x18); };
    const auto size = [&](uint16_t index) { return read_at<uint64_t>(sections, index * shentsize + 0x20); };
    std::string names(static_cast<size_t>(size(shstrndx)), '\0');
    file.seekg(static_cast<std::streamoff>(offset(shstrndx)));
    if (!file.read(&names[0], static_cast<std::streamsize>(names.size()))) return {};
    for (uint16_t index = 0; index < shnum; ++index) {
        const uint32_t name = read_at<uint32_t>(sections, index * shentsize);
        if (name < names.size() && std::strcmp(names.c_str() + name, ".nv_fatbin") == 0) {
            std::string fatbin(static_cast<size_t>(size(index)), '\0');
            file.seekg(static_cast<std::streamoff>(offset(index)));
            if (!file.read(&fatbin[0], static_cast<std::streamsize>(fatbin.size()))) return {};
            return fatbin;
        }
    }
    return {};
}

// The sizes of the ELF cubins of a fatbin section by architecture (sm_XY as 10 X + Y; a compressed cubin by its
// decompressed size). A fatbin: a header (magic 0xBA55ED50, 16 bytes with its own size at 6 and that of its entries at 8)
// and entries, each with its kind at 0 (2: ELF), the size of its header at 4, that of its payload at 8, its
// architecture at 28, its flags at 40 and, in a header of 64 bytes or more, the decompressed size at 56.
inline std::map<int, uint64_t> cubin_bytes_by_architecture(const std::string& fatbin) {
    std::map<int, uint64_t> sizes;
    size_t at = 0;
    while (at + 16 <= fatbin.size()) {
        if (read_at<uint32_t>(fatbin, at) != 0xBA55ED50u) {
            at += 8;
            continue;
        }
        const uint16_t header = read_at<uint16_t>(fatbin, at + 6);
        const uint64_t length = read_at<uint64_t>(fatbin, at + 8);
        size_t entry = at + header;
        const size_t end = std::min<size_t>(fatbin.size(), at + header + length);
        while (entry + 64 <= end) {
            const uint16_t kind = read_at<uint16_t>(fatbin, entry);
            const uint32_t entry_header = read_at<uint32_t>(fatbin, entry + 4);
            const uint64_t payload = read_at<uint64_t>(fatbin, entry + 8);
            const int architecture = static_cast<int>(read_at<uint32_t>(fatbin, entry + 28));
            if (entry_header == 0) break;
            const bool zstd = entry + entry_header + 4 <= fatbin.size() &&
                              std::memcmp(fatbin.data() + entry + entry_header, "\x28\xb5\x2f\xfd", 4) == 0;
            const uint64_t flags = read_at<uint64_t>(fatbin, entry + 40);
            const uint64_t decompressed = entry_header >= 64 ? read_at<uint64_t>(fatbin, entry + 56) : 0;
            if (kind == 2) {
                const bool compressed = zstd || (flags & 0x2000u) != 0 || (flags & 0x8000u) != 0;
                sizes[architecture] += compressed && decompressed > 0 ? decompressed : payload;
            }
            entry += entry_header + payload;
        }
        at = (at + header + length + 7) / 8 * 8;
    }
    return sizes;
}

// The file of this shared object (dladdr of one of its hidden objects).
inline std::string own_file() {
#if defined(_WIN32)
    // (Windows: the file of a module is a PE image, of which fatbin_section reads no section; no file, no sizes)
    return {};
#else
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(&code_kernels), &info) == 0 || info.dli_fname == nullptr) return {};
    return info.dli_fname;
#endif
}

// The code of the kernels of this shared object for architecture `architecture`: the sizes of its ELF cubins for it;
// the largest set of any architecture when it has none (the driver then compiles the PTX). Read once.
TENEX_KERNEL_CODE_HIDDEN inline uint64_t code_bytes(int architecture) {
    static std::mutex mutex;
    static bool read = false;
    static std::map<int, uint64_t> sizes;
    const std::lock_guard<std::mutex> lock(mutex);
    if (!read) {
        sizes = cubin_bytes_by_architecture(fatbin_section(own_file()));
        read = true;
    }
    const auto found = sizes.find(architecture);
    if (found != sizes.end()) return found->second;
    uint64_t largest = 0;
    for (const auto& each : sizes) largest = std::max(largest, each.second);
    return largest;
}

// --- the preload -----------------------------------------------------------------------------------------------------

// The release of the cached blocks of the allocator of the extension before the preload refuses (set by the bindings of
// an extension of PyTorch, kernel_code_bindings.h: c10 emptyCache; none in other shared objects).
TENEX_KERNEL_CODE_HIDDEN inline void (*&code_release_hook())() {
    static void (*hook)() = nullptr;
    return hook;
}

constexpr uint64_t kCodePage = uint64_t{2} << 20;

// The devices on which the code of every registered module of this shared object is loaded (bit d).
TENEX_KERNEL_CODE_HIDDEN inline std::atomic<uint64_t>& loaded_devices() {
    static std::atomic<uint64_t> devices{0};
    return devices;
}

// The code of the kernels of this shared object for the architecture of `device` in whole pages: what loading it takes
// of the free memory of the device (the driver takes it in pages of 2 MiB, as cudaMalloc takes an allocation).
inline uint64_t code_page_bytes(int device) {
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    const uint64_t code = code_bytes(major * 10 + minor);
    return (code + kCodePage - 1) / kCodePage * kCodePage;
}

// The code that is still to load on `device` (code_page_bytes; 0 once it is loaded there, and under eager loading,
// which loaded it with the shared object: module_loading_eager).
TENEX_KERNEL_CODE_HIDDEN inline uint64_t pending_code_bytes(int device) {
    if (module_loading_eager()) return 0;
    if (device >= 0 && device < 64 && ((loaded_devices().load() >> device) & 1u) != 0) return 0;
    return code_page_bytes(device);
}

// (the name of the bindings, kernel_code_bindings.h)
TENEX_KERNEL_CODE_HIDDEN inline uint64_t preload_need(int device) { return pending_code_bytes(device); }

// The free memory that the driver keeps beside the context of another process on a device of architecture
// `architecture`: the free memory left when pieces from 1 GiB down to 4 KiB no longer fit
// (benchmarks/kernel_code/driver_keep.py, readings in benchmarks/kernel_code/readings):
//   - RTX 2080 Ti (driver 590): 2.0625 MiB, alone and beside the context of another process;
//   - RTX A5000 (driver 580): 1.25 MiB alone, 2.125 MiB beside another context;
//   - RTX PRO 6000 (driver 615): 1.875 MiB alone, 2.5625 MiB beside another context.
inline uint64_t driver_keep_bytes(int architecture) {
    switch (architecture) {
        case 75:
            return 2162688;     // RTX 2080 Ti
        case 86:
            return 2228224;     // RTX A5000
        case 120:
            return 2686976;     // RTX PRO 6000
        case 89:
            return 2686976;     // RTX 4090: the largest reading until the 4090 is measured
        default:
            return 2686976;     // (an architecture without a reading: the largest reading)
    }
}

// The architecture of the current device (sm_XY as 10 X + Y; 0 when it cannot be read).
inline int current_architecture() {
    int device = 0, major = 0, minor = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return major * 10 + minor;
}

// The part of `free_bytes` of free device memory that whole pages of 2 MiB can take on a device of architecture
// `architecture` (the page rule of the plans): the free memory less the part below a page and one page more, and less
// what the driver keeps beside another context when that is more (driver_keep_bytes), in whole pages.
inline uint64_t page_rule_free(uint64_t free_bytes, int architecture) {
    const uint64_t keep = std::max<uint64_t>(free_bytes % kCodePage + kCodePage, driver_keep_bytes(architecture));
    return free_bytes > keep ? (free_bytes - keep) / kCodePage * kCodePage : 0;
}
inline uint64_t page_rule_free(uint64_t free_bytes) { return page_rule_free(free_bytes, current_architecture()); }

// --- the code of the running call ------------------------------------------------------------------------------------
//
// The plans of a call count the code that is still to load in the launch reserve (kernel_stack.h), so that a refusal
// states it in its need. Code that an earlier step of the same call loaded has left the free memory, and a refusal of
// a later step states it too, in its need and in the memory it states as available, as memory that the call holds:
// the need of a refused first call is then that of a first call (a fresh process at that capacity loads the code and
// runs), and the stated room is the free memory of the device by the page rule. Every refusal of the one wording
// states it (tenex_memory::refusal, through refusal_code_hook). The code counts for the process, since the worker
// threads of a call load it too, from the start of the running call:
//   - begin_call_code, which the Python entry of a public call runs on every extension (tenex._kernel_code, around the
//     retries of its stages, so that a later attempt of the call states the code that an earlier one loaded), until
//     end_call_code;
//   - else the start of an attempt of an entry of the extension (attempt_call_code, where the extension begins the
//     memory of an attempt: native_pipeline_cuda.cu, pseudotime_memory.h), on a thread that runs no Python call.
// (64 words, one for each device, and a 65th with the thread (its Linux thread id) that opened the running call in
// Python: those of the process, which tenex._kernel_code owns and hands to every extension when it loads,
// _tenex_set_call_words, so that the code and the handles that any extension or a Python plan of the call loaded count
// in every refusal, also of an extension that loaded inside the call; until then each shared object has words of its
// own)
// Words 65 to 320: the first uses that the running call declared and has not reached yet on each device
// (pending_first_use: the code of its extensions, its first cuBLAS use, its first cuSOLVER use), which every refusal of
// the call states in its need, so that a call refused before it reaches them states the need of the whole call.
TENEX_KERNEL_CODE_HIDDEN inline std::atomic<uint64_t>*& call_code_words() {
    static std::atomic<uint64_t> own[321] = {};
    static std::atomic<uint64_t>* words = own;
    return words;
}
TENEX_KERNEL_CODE_HIDDEN inline std::atomic<uint64_t>* call_code_loaded() { return call_code_words(); }
// Hands the words of the process to this shared object (what it counted on its own words goes there too).
inline void set_call_code_words(uint64_t* address) {
    static_assert(sizeof(std::atomic<uint64_t>) == sizeof(uint64_t), "the words of the process are plain words");
    auto* words = reinterpret_cast<std::atomic<uint64_t>*>(address);
    if (words == nullptr || words == call_code_words()) return;
    for (int device = 0; device < 64; ++device) words[device].fetch_add(call_code_words()[device].load());
    for (int word = 65; word < 321; ++word) words[word].fetch_add(call_code_words()[word].load());
    call_code_words() = words;
}

// The first uses that a call declares before it reaches them (tenex._kernel_code.declare_first_use), by device: the
// code of its extensions that is not loaded, its first cuBLAS use (the handle, its workspace for the handle of PyTorch,
// the image under eager loading), its first cuSOLVER use (the handle and the images that it loads) and the stack that
// the kernels of its stages reserve. Each is taken
// off when the call reaches it (the step that loads it states it then itself, or holds it after it).
enum PendingUse : int { kPendingCode = 0, kPendingBlas = 1, kPendingSolver = 2, kPendingStack = 3 };
inline std::atomic<uint64_t>& pending_word(PendingUse use, int device) {
    return call_code_words()[65 + 64 * static_cast<int>(use) + device];
}
inline uint64_t pending_first_use(int device) {
    if (device < 0 || device >= 64) return 0;
    return pending_word(kPendingCode, device).load() + pending_word(kPendingBlas, device).load() +
           pending_word(kPendingSolver, device).load() + pending_word(kPendingStack, device).load();
}
// Takes `bytes` of the pending use `use` on `device` off (at most what is pending).
inline void take_pending(PendingUse use, int device, uint64_t bytes) {
    if (device < 0 || device >= 64 || bytes == 0) return;
    std::atomic<uint64_t>& word = pending_word(use, device);
    uint64_t now = word.load();
    while (!word.compare_exchange_weak(now, now > bytes ? now - bytes : 0)) {
    }
}
inline void clear_pending(PendingUse use, int device) {
    if (device >= 0 && device < 64) pending_word(use, device).store(0);
}
TENEX_KERNEL_CODE_HIDDEN inline bool& call_code_open() {
    thread_local bool open = false;
    return open;
}
inline void clear_call_code() {
    for (int device = 0; device < 64; ++device) call_code_loaded()[device].store(0);
    for (int word = 65; word < 321; ++word) call_code_words()[word].store(0);
}
// Whether the calling thread runs a call that it opened (begin_call_code here, or tenex._kernel_code.begin_call_code,
// which marks the thread in the 65th word of the process).
inline bool call_open_here() {
    if (call_code_open()) return true;
    const uint64_t opener = call_code_words()[64].load();
#if defined(_WIN32)
    // (threading.get_native_id on Windows: GetCurrentThreadId)
    return opener != 0 && opener == static_cast<uint64_t>(GetCurrentThreadId());
#else
    return opener != 0 && opener == static_cast<uint64_t>(::syscall(SYS_gettid));
#endif
}
inline void begin_call_code() {
    clear_call_code();
    call_code_open() = true;
}
inline void end_call_code() {
    clear_call_code();
    call_code_open() = false;
}
inline void attempt_call_code() {
    if (!call_open_here()) clear_call_code();
}
// Takes `bytes` off the memory that the running call holds on `device` (a handle that it destroyed; at most what it
// holds).
inline void release_call_held(int device, uint64_t bytes) {
    if (device < 0 || device >= 64 || bytes == 0) return;
    std::atomic<uint64_t>& word = call_code_loaded()[device];
    uint64_t now = word.load();
    while (!word.compare_exchange_weak(now, now > bytes ? now - bytes : 0)) {
    }
}
// The code that the running call loaded on `device`, in whole pages.
inline uint64_t call_loaded_code_bytes(int device) {
    return device >= 0 && device < 64 ? call_code_loaded()[device].load() : 0;
}
// (the code of the call in the refusals of this shared object, memory_refusal.h)
TENEX_KERNEL_CODE_HIDDEN inline bool install_refusal_code_hook() {
    tenex_memory::refusal_code_hook() = +[](int device) -> uint64_t { return call_loaded_code_bytes(device); };
    tenex_memory::refusal_pending_hook() = +[](int device) -> uint64_t { return pending_first_use(device); };
    tenex_memory::refusal_pending_images_hook() = +[]() -> bool { return module_loading_eager(); };
    return true;
}
[[maybe_unused]] TENEX_KERNEL_CODE_HIDDEN inline const bool refusal_code_hook_installed = install_refusal_code_hook();

// The name of this shared object for a refusal (its file name up to the first dot).
inline std::string own_name() {
    std::string file = own_file();
    const size_t slash = file.find_last_of('/');
    if (slash != std::string::npos) file = file.substr(slash + 1);
    const size_t dot = file.find('.');
    return dot == std::string::npos ? file : file.substr(0, dot);
}

// The detail of a refusal for the code of this shared object on `device`.
inline std::string code_detail(int device) {
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
    cudaGetLastError();
    return " (" + tenex_memory::grouped(code_bytes(major * 10 + minor)) + " bytes of code for sm_" +
           std::to_string(major * 10 + minor) + ", which its first call on the device loads)";
}

// Loads the code of every function of the registered modules of this shared object on the current device, once for
// each device, when the free memory of the device holds it by the page rule (page_rule_free, after the cached blocks of
// the allocator that hold no tensor were released, code_release_hook). Returns whether the code is loaded there; when
// it does not fit, nothing loads and it stays to load (pending_code_bytes, which the plans count). The pages that it
// loads count for the running call (call_loaded_code_bytes). A load that fails anyway (another process took the memory
// in between) is not marked as done, and refuses (tenex_memory::DeviceRefusal).
TENEX_KERNEL_CODE_HIDDEN inline bool try_preload_module_code() {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        cudaGetLastError();
        return true;
    }
    const uint64_t bit = device >= 0 && device < 64 ? uint64_t{1} << device : 0;
    if (bit != 0 && (loaded_devices().load() & bit) != 0) return true;
    // (under eager loading the code loaded with the shared object, into every context: nothing to fit or to load)
    if (module_loading_eager()) {
        if (bit != 0) loaded_devices().fetch_or(bit);
        return true;
    }
    static std::mutex mutex;
    const std::lock_guard<std::mutex> lock(mutex);
    if (bit != 0 && (loaded_devices().load() & bit) != 0) return true;
    const CodeFunctions& driver = code_functions();
    if (!driver.complete() || code_kernels().empty()) {
        if (bit != 0) loaded_devices().fetch_or(bit);
        return true;
    }
    // (the fit first, from the size of the code in the file: cudaGetFuncBySymbol already loads the function that it
    // finds, and a load that fails for lack of memory leaves that function unusable)
    const uint64_t need = code_page_bytes(device);
    size_t free_bytes = 0, total = 0;
    if (cudaMemGetInfo(&free_bytes, &total) != cudaSuccess) {
        cudaGetLastError();
        free_bytes = 0;
    }
    if (page_rule_free(free_bytes) < need && code_release_hook() != nullptr) {
        // (the cached blocks of PyTorch that hold no tensor go back to the driver, which loads the code there)
        code_release_hook()();
        if (cudaMemGetInfo(&free_bytes, &total) != cudaSuccess) {
            cudaGetLastError();
            free_bytes = 0;
        }
    }
    if (page_rule_free(free_bytes) < need) return false;
    // (the functions of the registered modules that are not loaded on this device)
    std::vector<void*> modules, pending;
    for (const void* kernel : code_kernels()) {
        cudaFunction_t function = nullptr;
        void* module = nullptr;
        if (cudaGetFuncBySymbol(&function, kernel) != cudaSuccess || driver.function_module(&module, function) != 0) {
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
            int state = 0;
            if (driver.is_loaded(&state, each) != 0 || state != 1) pending.push_back(each);   // (1: loaded)
        }
    }
    cudaGetLastError();
    size_t failed = 0;
    for (void* each : pending)
        if (driver.load(each) != 0) ++failed;
    cudaGetLastError();
    if (failed > 0) {
        if (cudaMemGetInfo(&free_bytes, &total) != cudaSuccess) {
            cudaGetLastError();
            free_bytes = 0;
        }
        throw tenex_memory::DeviceRefusal(tenex_memory::refusal(
            "the code of the kernels of " + own_name(), need, static_cast<int64_t>(page_rule_free(free_bytes)),
            device,
            code_detail(device) + "; " + std::to_string(failed) + " of " + std::to_string(pending.size()) +
                " functions did not load, the memory of the device was taken meanwhile"));
    }
    if (bit != 0) loaded_devices().fetch_or(bit);
    if (!pending.empty() && device >= 0 && device < 64) call_code_loaded()[device].fetch_add(need);
    take_pending(kPendingCode, device, need);
    return true;
}

// try_preload_module_code for an entry whose plans do not count the code (the extensions whose plans live in Python,
// tenex._kernel_code.guard_code): refuses (tenex_memory::DeviceRefusal) when the code does not fit, before anything
// loads, with the code in whole pages as its need and the free memory by the page rule as the memory available.
TENEX_KERNEL_CODE_HIDDEN inline void preload_module_code() {
    if (try_preload_module_code()) return;
    int device = 0;
    cudaGetDevice(&device);
    size_t free_bytes = 0, total = 0;
    if (cudaMemGetInfo(&free_bytes, &total) != cudaSuccess) free_bytes = 0;
    cudaGetLastError();
    take_pending(kPendingCode, device, pending_code_bytes(device));   // (stated here itself)
    throw tenex_memory::DeviceRefusal(tenex_memory::refusal(
        "the code of the kernels of " + own_name(), pending_code_bytes(device),
        static_cast<int64_t>(page_rule_free(free_bytes)), device, code_detail(device)));
}

}  // namespace tenex_code
