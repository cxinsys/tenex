// mt19937_uniform: the uniform draws of the NumPy legacy RandomState of the k-means discretizer (the 53-bit uniform
// of random_sample, NumPy, BSD-3-Clause, THIRD_PARTY_NOTICES entry 5) on the MT19937 generator of mt19937.h.
#include "memory_refusal.h"
#include "native_pipeline.h"
#include "kernel_stack.h"
#include "thread_group.h"
#include "numpy_discretizer.h"
#include "pseudotime_common.h"  // exp_f64 for the CUDA FDR path
#include "fdr_select.h"
#include "gaussian_te_fixed_math.h"
#include "test_hooks.h"

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>
#include "mt19937.h"
#include "philox4x32.h"
#include "portable_int128.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include <atomic>
#include <functional>
#include <condition_variable>
#include <set>
#include <unordered_map>
#include <exception>
#include <fstream>
#include <mutex>
#include <thread>
#if defined(_WIN32)
#include <malloc.h>
#include <optional>
// The thread support of the CUDA C++ library (included by CUB) includes <windows.h> in the host pass, which defines
// far as an empty macro. The series offsets kernel names a variable far.
#undef far
#else
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>
#if defined(__linux__)
#include <sched.h>
#endif
#endif

namespace tenex_native {

// Set by the Python module: releases the unused device memory cached by PyTorch in this process.
void (*release_cached_device_memory)(int device) = nullptr;

// The list plan of the last class execution of this thread.
thread_local ClassPlanStats last_class_plan;

ClassPlanStats last_class_plan_stats() { return last_class_plan; }

// The input chunks of the last chunked discretizer of this thread.
thread_local BinningPlanStats last_binning_plan;

BinningPlanStats last_binning_plan_stats() { return last_binning_plan; }

namespace {

// (an error for memory, such as a launch whose local memory the driver cannot give, is a DeviceOutOfMemory, which
// retry_device_memory answers with smaller plans)
#define TENEX_CUDA_CHECK(expr)                                                   \
    do {                                                                         \
        cudaError_t status_ = (expr);                                             \
        if (status_ != cudaSuccess) {                                             \
            std::ostringstream message_;                                         \
            message_ << #expr << " failed: " << cudaGetErrorString(status_);     \
            if (status_ == cudaErrorMemoryAllocation) {                          \
                cudaGetLastError();                                              \
                throw DeviceOutOfMemory(message_.str(), current_device_or_none()); \
            }                                                                    \
            throw std::runtime_error(message_.str());                            \
        }                                                                        \
    } while (false)

constexpr int kBlock = 256;
constexpr int kMaximumBlock = 1024;

enum BinningMode : int {
    kFsbwL = 0,
    kFsbw = 1,
    kFsbwR = 2,
    kFsbn = 3,
    kLog = 4,
    kFsbq = 5,
    kKMeans = 6,
    kMedian = 7,
    kQuantile = 8,
    kFsbwB = 9,
    kFsbwI = 10,
    kFsbwT = 11,
    // FSBQ under pandas before 3.0, whose Series.quantile passes the qcut
    // probabilities to np.percentile as percentages.
    kFsbqPercentages = 12,
};
static_assert(kKMeans == kKMeansBinningMode, "the k-means mode of native_pipeline.h");

enum BinarizationMode : int {
    kBinaryNonzero = 0,
    kBinaryMean = 1,
    kBinaryMedian = 2,
    kBinaryQuantile = 3,
};

// FastTENET computes floor/ceil after NumPy's float32 log10 ufunc.  CUDA's
// log10f has different rounding at (and within a few ulps of) decimal powers.
// These monotone float-bit transition points reproduce the NumPy 2.x SIMD
// ufunc decisions for every finite positive float32 input, while keeping the
// native path entirely device resident.  Index i in the floor table is the
// first value whose floor(log10(x)) is -44+i; index i in the ceil table is the
// first value whose ceil(log10(x)) is -43+i.
__device__ __constant__ uint32_t kNumpyLog10FloorTransitions[83] = {
    0x00000008U, 0x00000048U, 0x000002caU, 0x00001be1U, 0x000116c3U, 0x000ae396U, 0x006ce408U, 0x02081cecU,
    0x03aa2402U, 0x0554acedU, 0x0704ec44U, 0x08a62730U, 0x0a4fb124U, 0x0c01ceadU, 0x0da24263U, 0x0f4ad2e8U,
    0x10fd87b4U, 0x129e74dcU, 0x144611ffU, 0x15f79690U, 0x179abe25U, 0x19416d9bU, 0x1af1c913U, 0x1c971db6U,
    0x1e3ce4fbU, 0x1fec1e66U, 0x219392e0U, 0x233877a4U, 0x24e69598U, 0x26901d7fU, 0x283424ebU, 0x29e12e0fU,
    0x2b8cbcd4U, 0x2d2febfbU, 0x2edbe704U, 0x30897059U, 0x322bcc7bU, 0x33d6bf9bU, 0x358637c1U, 0x3727c5b1U,
    0x38d1b717U, 0x3a831271U, 0x3c23d70dU, 0x3dccccccU, 0x3f800000U, 0x41200000U, 0x42c7fff9U, 0x4479fff4U,
    0x461c3ff9U, 0x47c34feeU, 0x497423e9U, 0x4b189671U, 0x4cbebc0dU, 0x4e6e6b13U, 0x501502e1U, 0x51ba43a6U,
    0x5368d478U, 0x551184d5U, 0x56b5e5fdU, 0x58635f87U, 0x5a0e1baaU, 0x5bb1a27aU, 0x5d5e0b43U, 0x5f0ac6ecU,
    0x60ad78b3U, 0x6258d6caU, 0x64078648U, 0x65a967e6U, 0x6753c1caU, 0x69045928U, 0x6aa56f7dU, 0x6c4ecb48U,
    0x6e013f16U, 0x6fa18ee7U, 0x7149f28dU, 0x72fc6f41U, 0x749dc567U, 0x764536c9U, 0x77f68445U, 0x799a12e3U,
    0x7b409788U, 0x7cf0bd36U, 0x7e967621U,
};

__device__ __constant__ uint32_t kNumpyLog10CeilTransitions[83] = {
    0x00000008U, 0x00000048U, 0x000002caU, 0x00001be1U, 0x000116c3U, 0x000ae39cU, 0x006ce446U, 0x02081d3aU,
    0x03aa2464U, 0x0554ad67U, 0x0704ec90U, 0x08a62790U, 0x0a4fb17eU, 0x0c01ced2U, 0x0da24292U, 0x0f4ad322U,
    0x10fd87fdU, 0x129e7509U, 0x14461238U, 0x15f796d7U, 0x179abe52U, 0x19416dd3U, 0x1af1c958U, 0x1c971de2U,
    0x1e3ce531U, 0x1fec1eaaU, 0x2193930aU, 0x233877daU, 0x24e695caU, 0x26901d93U, 0x28342505U, 0x29e12e30U,
    0x2b8cbce8U, 0x2d2fec15U, 0x2edbe724U, 0x3089706cU, 0x322bcc8dU, 0x33d6bfabU, 0x358637cbU, 0x3727c5bdU,
    0x38d1b722U, 0x3a831275U, 0x3c23d711U, 0x3dcccccfU, 0x3f800001U, 0x41200002U, 0x42c7fffeU, 0x4479fffdU,
    0x461c4001U, 0x47c34ffcU, 0x497423faU, 0x4b18967cU, 0x4cbebc22U, 0x4e6e6b35U, 0x501502f6U, 0x51ba43c1U,
    0x5368d49aU, 0x551184eaU, 0x56b5e617U, 0x58635fa8U, 0x5a0e1bc9U, 0x5bb1a2aeU, 0x5d5e0b83U, 0x5f0ac714U,
    0x60ad78e5U, 0x6258d708U, 0x6407866fU, 0x65a96816U, 0x6753c207U, 0x6904594eU, 0x6aa56fadU, 0x6c4ecb83U,
    0x6e013f3bU, 0x6fa18f15U, 0x7149f2c7U, 0x72fc6f8aU, 0x749dc5abU, 0x7645373bU, 0x77f684d3U, 0x799a133bU,
    0x7b4097f7U, 0x7cf0bdc0U, 0x7e967678U,
};


__device__ __forceinline__ int numpy_log10_floor(float value) {
    const uint32_t bits = __float_as_uint(value);
    int result = -45;
    #pragma unroll 1
    for (int index = 0; index < 83; ++index) {
        if (bits < kNumpyLog10FloorTransitions[index]) break;
        result = -44 + index;
    }
    return result;
}

__device__ __forceinline__ int numpy_log10_ceil(float value) {
    const uint32_t bits = __float_as_uint(value);
    int result = -44;
    #pragma unroll 1
    for (int index = 0; index < 83; ++index) {
        if (bits < kNumpyLog10CeilTransitions[index]) break;
        result = -43 + index;
    }
    return result;
}

// The current CUDA context of the calling thread and the primary context of a device (functions of the driver,
// through the entry points of the runtime). A thread without a current context has none, and its runtime makes the
// context of its own current device on its next work, so a context is given back with these functions, and the
// runtime's own current device is left as it is.
struct DriverContextFunctions {
    int (*get_current)(void**) = nullptr;
    int (*set_current)(void*) = nullptr;
    int (*device_get)(int*, int) = nullptr;
    int (*retain_primary)(void**, int) = nullptr;
    int (*release_primary)(int) = nullptr;
    bool complete() const {
        return get_current != nullptr && set_current != nullptr && device_get != nullptr &&
               retain_primary != nullptr && release_primary != nullptr;
    }
};

void* driver_entry_point(const char* symbol, unsigned int version) {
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

const DriverContextFunctions& driver_context_functions() {
    static const DriverContextFunctions functions = [] {
        DriverContextFunctions found;
        found.get_current = reinterpret_cast<int (*)(void**)>(driver_entry_point("cuCtxGetCurrent", 4000));
        found.set_current = reinterpret_cast<int (*)(void*)>(driver_entry_point("cuCtxSetCurrent", 4000));
        found.device_get = reinterpret_cast<int (*)(int*, int)>(driver_entry_point("cuDeviceGet", 2000));
        found.retain_primary =
            reinterpret_cast<int (*)(void**, int)>(driver_entry_point("cuDevicePrimaryCtxRetain", 7000));
        found.release_primary =
            reinterpret_cast<int (*)(int)>(driver_entry_point("cuDevicePrimaryCtxRelease", 11000));
        return found;
    }();
    return functions;
}

// The current device, or -1 when the runtime does not tell.
int current_device_or_none() {
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) {
        cudaGetLastError();
        return -1;
    }
    return device;
}

// The device allocations of the extension in this process (allocation_count) and the one that the test setter
// fail_allocation_at makes fail.
std::atomic<int64_t> device_allocations{0};

std::atomic<int64_t>& failing_allocation() {
    static std::atomic<int64_t> failing{0};
    return failing;
}

// (fail_allocation_at with every: the allocations from that number on fail)
std::atomic<bool> failing_every{false};

// (fail_allocation_at with error: the allocation of that number fails with another error than one for memory, as a
// CUDA error does)
std::atomic<int64_t> erring_allocation{0};

// 0: the allocation goes on; 1: it fails for memory; 2: it fails with another error.
int injected_allocation_failure() {
    const int64_t index = ++device_allocations;
    const int64_t erring = erring_allocation.load();
    if (erring > 0 && index == erring) return 2;
    const int64_t failing = failing_allocation().load();
    return failing > 0 && (index == failing || (failing_every.load() && index > failing)) ? 1 : 0;
}

// The device bytes that the buffers of the running attempt of the call of this thread hold (CallBytes: the
// allocations of DeviceBuffer since begin_call_memory, less those released since then), which bound the memory that a
// refusal states as held by the call (call_held_bytes), so that the memory that other processes take meanwhile is not
// counted as the call's: the whole pages of the allocations above a page, and every page of 2 MiB that holds an
// allocation of at most a page (cudaMalloc gives such allocations parts of pages of 2 MiB, and a page that holds one
// is not free memory for an allocation that needs whole pages, whatever the rest of the page holds).
struct CallBytes {
    uint64_t attempt = 0;
    int64_t bytes = 0;                                   // (the pages of the large buffers and the bytes of the small)
    int64_t large = 0;                                   // (the pages of the large buffers)
    std::unordered_map<uintptr_t, int64_t> small_pages;  // (page -> the bytes of the small buffers in it)
    int64_t pages() const { return large + static_cast<int64_t>(small_pages.size()) * (int64_t{2} << 20); }
};
thread_local CallBytes call_bytes;
std::atomic<uint64_t> call_attempts{0};
// The page of 2 MiB of a device address (the pages of cudaMalloc are aligned to 2 MiB).
inline uintptr_t page_of(const void* pointer) { return reinterpret_cast<uintptr_t>(pointer) >> 21; }
inline int64_t buffer_pages(size_t requested) {
    constexpr int64_t page = int64_t{2} << 20, unit = 512;
    const auto size = static_cast<int64_t>(requested);
    return size > page ? (size + page - 1) / page * page : (size + unit - 1) / unit * unit;
}

template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t count) { reset(count); }
    ~DeviceBuffer() { release(); }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr_(other.ptr_), count_(other.count_), owned_(other.owned_), attempt_(other.attempt_),
          counted_(other.counted_) {
        other.ptr_ = nullptr;
        other.count_ = 0;
        other.owned_ = true;
        other.counted_ = 0;
    }
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            release();
            ptr_ = other.ptr_;
            count_ = other.count_;
            owned_ = other.owned_;
            attempt_ = other.attempt_;
            counted_ = other.counted_;
            other.ptr_ = nullptr;
            other.count_ = 0;
            other.owned_ = true;
            other.counted_ = 0;
        }
        return *this;
    }

    void reset(size_t count) {
        release();
        count_ = count;
        if (count_ != 0) {
            const size_t requested = count_ * sizeof(T);
            const int injected = injected_allocation_failure();
            if (injected == 2) {
                count_ = 0;
                throw std::runtime_error("cudaMalloc failed for " + std::to_string(requested) +
                                         " bytes: an illegal memory access was encountered (fail_allocation_at)");
            }
            if (injected == 1) {
                count_ = 0;
                throw DeviceOutOfMemory("cudaMalloc failed for " + std::to_string(requested) +
                                            " bytes: out of memory (fail_allocation_at)",
                                        current_device_or_none());
            }
            const cudaError_t status =
                cudaMalloc(reinterpret_cast<void**>(&ptr_), requested);
            if (status != cudaSuccess) {
                size_t free_bytes = 0;
                size_t total_bytes = 0;
                cudaGetLastError();
                cudaMemGetInfo(&free_bytes, &total_bytes);
                ptr_ = nullptr;
                count_ = 0;
                std::ostringstream message;
                message << "cudaMalloc failed for " << requested
                        << " bytes with " << free_bytes
                        << " bytes free: " << cudaGetErrorString(status);
                if (status == cudaErrorMemoryAllocation) {
                    throw DeviceOutOfMemory(message.str(), current_device_or_none());
                }
                throw std::runtime_error(message.str());
            }
            // (the pages of the buffer count for the running attempt of the call of this thread)
            counted_ = buffer_pages(requested);
            attempt_ = call_bytes.attempt;
            call_bytes.bytes += counted_;
            if (requested > (size_t{2} << 20)) call_bytes.large += counted_;
            else call_bytes.small_pages[page_of(ptr_)] += counted_;
        }
    }
    void release() {
        if (counted_ > 0 && attempt_ == call_bytes.attempt) {
            call_bytes.bytes -= counted_;
            if (count_ * sizeof(T) > (size_t{2} << 20)) {
                call_bytes.large -= counted_;
            } else {
                const auto page = call_bytes.small_pages.find(page_of(ptr_));
                if (page != call_bytes.small_pages.end() && (page->second -= counted_) <= 0)
                    call_bytes.small_pages.erase(page);
            }
        }
        if (ptr_ != nullptr && owned_) cudaFree(ptr_);
        counted_ = 0;
        ptr_ = nullptr;
        count_ = 0;
        owned_ = true;
    }
    // Takes ownership of `count` elements allocated with cudaMalloc.
    void adopt(T* pointer, size_t count) {
        release();
        ptr_ = pointer;
        count_ = count;
        owned_ = true;
    }
    // A view of `count` elements of memory owned by the caller (not freed here).
    void borrow(T* pointer, size_t count) {
        release();
        ptr_ = pointer;
        count_ = count;
        owned_ = false;
    }
    bool borrowed() const { return !owned_; }
    T* get() { return ptr_; }
    const T* get() const { return ptr_; }
    size_t size() const { return count_; }

    // Moves the memory into a result-owned array, freed on `device` when the
    // last reference goes away. The buffer is empty afterwards.
    DeviceArray share(int device) {
        if (!owned_) throw std::logic_error("a borrowed device buffer cannot be shared");
        DeviceArray array;
        array.count = static_cast<int64_t>(count_);
        array.element_size = static_cast<int>(sizeof(T));
        array.data = std::shared_ptr<void>(ptr_, [device](void* pointer) {
            if (pointer == nullptr) return;
            // freed in the primary context of `device`, made current through the driver and then replaced by the
            // context of the calling thread again (none when none was current): the free makes no context, leaves
            // no other one current and leaves the runtime's own current device as it is
            const DriverContextFunctions& driver = driver_context_functions();
            void* previous_context = nullptr;
            void* primary = nullptr;
            int handle = 0;
            if (driver.complete() && driver.get_current(&previous_context) == 0 &&
                driver.device_get(&handle, device) == 0 && driver.retain_primary(&primary, handle) == 0) {
                driver.set_current(primary);
                cudaFree(pointer);
                driver.set_current(previous_context);
                driver.release_primary(handle);
                return;
            }
            int previous = 0;
            if (cudaGetDevice(&previous) != cudaSuccess) previous = device;
            cudaSetDevice(device);
            cudaFree(pointer);
            cudaSetDevice(previous);
        });
        // (the result stays held by the call: its pages stay in call_bytes until the attempt ends)
        counted_ = 0;
        ptr_ = nullptr;
        count_ = 0;
        return array;
    }

private:
    T* ptr_ = nullptr;
    size_t count_ = 0;
    bool owned_ = true;
    uint64_t attempt_ = 0;     // (the attempt whose call_bytes count the buffer)
    int64_t counted_ = 0;      // (its pages in call_bytes, 0 when not counted)
};

// Device memory that a plan of the calling stage may count on now: the free memory of the current device less the
// local memory that a kernel launch may still reserve (the growth of the stack of the kernels of this extension:
// free_device_bytes_for).
// The native code allocates with cudaMalloc, which cannot use memory that the PyTorch allocator of the process keeps
// cached. A plan takes what its stage needs when that fits beside the allocations of the stage still to come, and
// splits its work only when it does not; the values never depend on the plan. When less than `needed` (the whole
// need of the stage) is free, the unused memory that PyTorch keeps cached in this process is released first.
// (The test hook native_plan_bytes bounds the bytes of these plans, so that the tests reach the split
// plans.)
size_t free_device_bytes_for(size_t needed);

// The share of the memory that the plans count on while retry_device_memory runs a call again (planned_share).
size_t planned_share(size_t room);

// The share of a room that a test bound (the hook native_plan_bytes or native_device_bytes, named by `hook`) bounds:
// the share of the bounded room, or with a share above the whole one (the hook plan_share) the scaled room within the
// bound, which stays the emulated device.
size_t bounded_share(size_t room, const char* hook) {
    const char* configured = tenex_hooks::get(hook);
    const size_t bound = configured != nullptr && configured[0] != '\0'
        ? static_cast<size_t>(std::max<long long>(0, std::atoll(configured))) : std::numeric_limits<size_t>::max();
    if (plan_share(current_device_or_none()) > kPlanShareOne) return std::min(planned_share(room), bound);
    return planned_share(std::min(room, bound));
}

size_t plannable_device_bytes(size_t needed) {
    return bounded_share(free_device_bytes_for(needed), "native_plan_bytes");
}

// The device memory of plannable_device_bytes without the test-only bound of the plans: what the device holds now
// for a stage that cannot run in less (the binning of all genes). The test hook native_device_bytes
// emulates a smaller device for that decision.
size_t device_room_bytes(size_t needed) {
    return bounded_share(free_device_bytes_for(needed), "native_device_bytes");
}

// The free memory of the current device less the launch reserve (see plannable_device_bytes): what a launch of a
// kernel of this extension may still add to the stack reservation of the driver, the growth to their largest frame
// beyond the stack limit (kernel_stack.h; 0 once the limit holds it), and the free memory that cudaMalloc never takes
// (unusable_free_bytes: the part below a page and one page). The stack of the limit is reserved with the context and
// is not in the free memory.
// The free memory of the device of the running call at the first plan of the attempt, and the launch reserve of the
// stage then (call_held_bytes).
struct CallMemory {
    int device = -1;
    size_t first_free = 0;
    size_t first_growth = 0;
};
thread_local CallMemory call_memory;

size_t free_device_bytes_for(size_t needed) {
    const size_t growth = tenex_stack::stage_kernel_stack_growth();
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    TENEX_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    if (call_memory.device < 0) call_memory = CallMemory{current_device_or_none(), free_bytes, growth};
    size_t launch = growth + tenex_stack::unusable_free_bytes(free_bytes);
    if ((needed > free_bytes || free_bytes - needed < launch) && release_cached_device_memory != nullptr) {
        release_cached_device_memory(current_device_or_none());
        TENEX_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        launch = growth + tenex_stack::unusable_free_bytes(free_bytes);
    }
    return free_bytes > launch ? free_bytes - launch : 0;
}

std::atomic<int> plan_share_of_device[64];

}  // namespace

size_t device_room_for(size_t needed) { return device_room_bytes(needed); }

// The share that the plans start from: all of the room (kPlanShareOne), or that of the test hook
// plan_share, as the Python module and the pseudotime extension read it. A share above kPlanShareOne makes every
// plan and every capacity check of a device count on more room than the device has (so that a test reaches the device
// with a unit that the plans would refuse); the hook native_device_bytes then still bounds the room it scales.
int starting_plan_share() {
    const char* configured = tenex_hooks::get("plan_share");
    if (configured == nullptr || configured[0] == '\0') return kPlanShareOne;
    return static_cast<int>(std::clamp<long long>(std::atoll(configured), 1, 1 << 20));
}

int plan_share(int device) {
    if (device < 0 || device >= 64) return starting_plan_share();
    const int share = plan_share_of_device[device].load();
    return share > 0 ? share : starting_plan_share();   // (0: never set)
}

void set_plan_share(int device, int share) {
    if (device >= 0 && device < 64)
        plan_share_of_device[device].store(std::clamp(share, 1, std::max(kPlanShareOne, starting_plan_share())));
}

int64_t allocation_count() { return device_allocations.load(); }

int refusal_device() { return current_device_or_none(); }

void fail_allocation_at(int64_t index, bool every) {
    failing_every.store(every);
    failing_allocation().store(index);
}

void fail_allocation_with_error_at(int64_t index) { erring_allocation.store(index); }

std::atomic<int64_t> memory_retries{0};

void count_memory_retry() { ++memory_retries; }

int64_t memory_retry_count() { return memory_retries.load(); }

void begin_call_memory() {
    call_memory = CallMemory{};
    tenex_code::attempt_call_code();    // (the code that the call loads: kernel_code.h)
    call_bytes = CallBytes{};
    call_bytes.attempt = ++call_attempts;
}

size_t call_held_bytes() {
    // (an emulated device, the hook native_device_bytes, is the whole room of the call: nothing beside it is held)
    const char* emulated = tenex_hooks::get("native_device_bytes");
    if (emulated != nullptr && emulated[0] != '\0') return 0;
    if (call_memory.device < 0 || call_memory.device != current_device_or_none()) return 0;
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    // (the drop of the free memory since the first plan of the attempt, less the stack that the launches of the call
    // took meanwhile (the reserve of the stage that has gone since then), and at most the pages of the buffers that the
    // attempt holds now on this thread (call_bytes, a page for each page with a small buffer): memory that other
    // processes take meanwhile is not the call's)
    const size_t drop = call_memory.first_free > free_bytes ? call_memory.first_free - free_bytes : 0;
    const size_t growth_now = tenex_stack::stage_kernel_stack_growth();
    const size_t stack = call_memory.first_growth > growth_now ? call_memory.first_growth - growth_now : 0;
    const size_t freed = drop > stack ? drop - stack : 0;
    // (the code of the kernels that the call loaded, a fresh process loads it again: every refusal states it,
    // memory_refusal.h)
    return std::min<size_t>(freed, static_cast<size_t>(std::max<int64_t>(0, call_bytes.pages())));
}

namespace {
// (tests) the buffer of call_held_probe_begin, held until call_held_probe_read
std::unique_ptr<DeviceBuffer<uint8_t>> held_probe_buffer;
}  // namespace

void call_held_probe_begin(size_t own_bytes) {
    begin_call_memory();
    (void)free_device_bytes_for(0);            // (the first plan of the attempt reads the free memory)
    held_probe_buffer = std::make_unique<DeviceBuffer<uint8_t>>(own_bytes);
}

size_t call_held_probe_read() {
    const size_t held = call_held_bytes();
    held_probe_buffer.reset();
    return held;
}

std::string call_refusal(const std::string& what, size_t need, size_t room, const std::string& detail) {
    const size_t held = call_held_bytes();
    return tenex_memory::refusal(
        what, static_cast<uint64_t>(need + held), static_cast<int64_t>(room + held), current_device_or_none(),
        (held > 0 ? " (" + tenex_memory::grouped(static_cast<uint64_t>(held)) + " of them held by the call)"
                  : std::string()) + detail);
}

namespace {

// The share of `room` that the plans of the current device count on (plan_share: all of it but while
// retry_device_memory runs a call again after its device ran out of memory).
size_t planned_share(size_t room) {
    const int share = plan_share(current_device_or_none());
    if (share == kPlanShareOne) return room;
    // (below kPlanShareOne after a retry; above it only under the test hook plan_share)
    return room / kPlanShareOne * static_cast<size_t>(share) +
           room % kPlanShareOne * static_cast<size_t>(share) / kPlanShareOne;
}

// The memory that the plans of the split routes (blocks of genes, tiles of the TE) count on: within the device room
// of the route decision and within the bound of the plans.
size_t split_room_bytes(size_t needed) {
    return std::min(device_room_bytes(needed), plannable_device_bytes(needed));
}

// The memory of the plans. Every plan of a native stage lists the device allocations that it makes (cudaMalloc, in the
// order of the stage), counts them with allocated_bytes and asks for its room with that count (plannable_for,
// device_room_for); a plan that splits its work takes the most items whose allocations fit (fitting_items).

// Items of `item_bytes` each that a buffer of host memory holds: all `count` when they fit in `room` bytes, else as
// many as fit (at least `minimum`, at most `limit`). (The device plans count their allocations, fitting_items.)
int64_t planned_items(int64_t count, size_t item_bytes, size_t room, int64_t limit, int64_t minimum = 1) {
    const int64_t fit = static_cast<int64_t>(std::min<size_t>(room / std::max<size_t>(item_bytes, 1),
                                                              static_cast<size_t>(std::numeric_limits<int64_t>::max())));
    return std::max<int64_t>(std::min<int64_t>(minimum, count), std::min<int64_t>({count, limit, fit}));
}

// The device pages of cudaMalloc: 2 MiB.
constexpr size_t kDevicePageBytes = size_t{2} << 20;

// The device bytes that cudaMalloc takes for allocations of `sizes` bytes made in this order in a context that holds
// no page yet: an allocation of at most 2 MiB takes whole 512-byte units in the page of such allocations with the
// least room that holds it, the earliest of pages with equal room (never split across pages), else in a new page of
// 2 MiB; a larger one takes whole pages of its own. (The drop of cudaMemGetInfo after each allocation follows it
// exactly on the RTX PRO 6000, sm_120, driver 615, the RTX A5000, sm_86, driver 580, and the RTX 2080 Ti, sm_75, driver
// 590: allocations of 4 bytes to 2 MiB alone and in mixes, in their orders, with and without allocations above 2 MiB,
// and lists on which the first page with room would take a page more or less; tests/test_allocation_bytes.py.) The
// pages that a running process holds with room take some of these allocations, which only lowers what they take.
size_t allocated_bytes(const std::vector<size_t>& sizes) {
    constexpr size_t kUnit = 512;
    size_t large = 0;
    std::vector<size_t> rooms;      // the room of each page of the small allocations, in the order the pages were taken
    for (size_t size : sizes) {
        if (size == 0) continue;
        if (size > kDevicePageBytes) {
            large += (size + kDevicePageBytes - 1) / kDevicePageBytes * kDevicePageBytes;
            continue;
        }
        const size_t units = (size + kUnit - 1) / kUnit * kUnit;
        auto page = rooms.end();
        for (auto each = rooms.begin(); each != rooms.end(); ++each) {
            if (*each >= units && (page == rooms.end() || *each < *page)) page = each;
        }
        if (page != rooms.end()) {
            *page -= units;
        } else {
            rooms.push_back(kDevicePageBytes - units);
        }
    }
    return large + rooms.size() * kDevicePageBytes;
}

// `sizes` followed by `more`.
std::vector<size_t> joined(std::vector<size_t> sizes, const std::vector<size_t>& more) {
    sizes.insert(sizes.end(), more.begin(), more.end());
    return sizes;
}

// The memory that a plan of allocations `sizes` may count on now: plannable_device_bytes of what cudaMalloc takes for
// them (which releases the PyTorch cache first when that much is not free).
size_t plannable_for(const std::vector<size_t>& sizes) { return plannable_device_bytes(allocated_bytes(sizes)); }

// The device memory of the route decisions for allocations `sizes` (device_room_bytes of what cudaMalloc takes).
size_t device_room_for(const std::vector<size_t>& sizes) { return device_room_bytes(allocated_bytes(sizes)); }

// The most items that a stage takes at once: all `count` when their allocations `sizes(items)` (a list that grows
// with the items, in the order of the stage) fit in `room` bytes as cudaMalloc takes them, else as many as fit; at
// least min(minimum, count), at most `limit` (a bound of correctness such as the grid size of a launch).
int64_t fitting_items(int64_t count, int64_t limit, size_t room,
                      const std::function<std::vector<size_t>(int64_t)>& sizes, int64_t minimum = 1) {
    const int64_t least = std::max<int64_t>(0, std::min<int64_t>(minimum, count));
    int64_t fits = least;
    int64_t above = std::max<int64_t>(least, std::min<int64_t>(count, limit));
    if (allocated_bytes(sizes(above)) <= room) return above;
    while (above - fits > 1) {
        const int64_t middle = fits + (above - fits) / 2;
        if (allocated_bytes(sizes(middle)) <= room) {
            fits = middle;
        } else {
            above = middle;
        }
    }
    return fits;
}

// The values of a chunk of the narrowing of `total` int32 bins to uint16 (one uint16 buffer for a chunk), all at once
// when they fit.
int64_t narrowing_chunk(int64_t total) {
    const auto sizes = [](int64_t values) {
        return std::vector<size_t>{static_cast<size_t>(values) * sizeof(uint16_t)};
    };
    return fitting_items(total, std::numeric_limits<int64_t>::max(), plannable_for(sizes(total)), sizes);
}

// A private non-blocking stream of one call. The destructor waits for the work queued on it before the stream is
// destroyed, on every path out of the scope (an exception too): memory of the caller that the stream reads or
// writes (borrowed bins, outputs in caller tensors) is free for reuse on another stream once the call is left.
class StreamGuard {
public:
    StreamGuard() {
        TENEX_CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    }
    ~StreamGuard() {
        if (stream_ != nullptr) {
            cudaStreamSynchronize(stream_);
            cudaStreamDestroy(stream_);
        }
    }
    StreamGuard(const StreamGuard&) = delete;
    StreamGuard& operator=(const StreamGuard&) = delete;
    cudaStream_t get() const { return stream_; }
    // Ends the stream before the scope does (it takes device memory of its own: a page of 2 MiB on an RTX PRO 6000).
    void end() {
        if (stream_ == nullptr) return;
        cudaStreamSynchronize(stream_);
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }

private:
    cudaStream_t stream_ = nullptr;
};

class EventTimer {
public:
    EventTimer() = default;
    ~EventTimer() {
        if (active_ != nullptr) cudaEventDestroy(active_);
        for (const Entry& entry : entries_) {
            cudaEventDestroy(entry.start);
            cudaEventDestroy(entry.stop);
        }
    }
    void start(cudaStream_t stream) {
        if (active_ != nullptr) {
            throw std::logic_error("a CUDA timing phase is already active");
        }
        TENEX_CUDA_CHECK(cudaEventCreate(&active_));
        TENEX_CUDA_CHECK(cudaEventRecord(active_, stream));
    }
    void stop(cudaStream_t stream, std::string name) {
        if (active_ == nullptr) {
            throw std::logic_error("no CUDA timing phase is active");
        }
        cudaEvent_t stop{};
        TENEX_CUDA_CHECK(cudaEventCreate(&stop));
        TENEX_CUDA_CHECK(cudaEventRecord(stop, stream));
        entries_.push_back(Entry{std::move(name), active_, stop});
        active_ = nullptr;
    }
    void collect(std::unordered_map<std::string, double>& timings) const {
        for (const Entry& entry : entries_) {
            float milliseconds = 0.0f;
            TENEX_CUDA_CHECK(cudaEventElapsedTime(
                &milliseconds, entry.start, entry.stop));
            timings[entry.name] = static_cast<double>(milliseconds) / 1000.0;
        }
    }

private:
    struct Entry {
        std::string name;
        cudaEvent_t start;
        cudaEvent_t stop;
    };
    cudaEvent_t active_ = nullptr;
    std::vector<Entry> entries_;
};

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return value;
}

__global__ void fsbw_l_stats_kernel(
    const float* __restrict__ input,
    float* __restrict__ means,
    float* __restrict__ stds,
    float* __restrict__ mins,
    float* __restrict__ maxs,
    float* __restrict__ widths,
    int32_t* __restrict__ n_bins,
    int32_t* __restrict__ raw_spans,
    int n_vars,
    int64_t n_time,
    float kp) {
    const int gene = blockIdx.x;
    if (gene >= n_vars || threadIdx.x != 0) return;
    const float* row = input + static_cast<int64_t>(gene) * n_time;
    const tenex_numpy::RowStatistics statistics =
        tenex_numpy::row_statistics(row, n_time);
    const tenex_numpy::FsbwLGeometry geometry =
        tenex_numpy::fsbw_l_geometry(statistics, kp);
    means[gene] = statistics.mean;
    stds[gene] = statistics.standard_deviation;
    mins[gene] = statistics.minimum;
    maxs[gene] = statistics.maximum;
    widths[gene] = geometry.width;
    n_bins[gene] = geometry.formula_bins;
    raw_spans[gene] = geometry.raw_span;
}

// The same statistics for 32 genes per block of one warp: the rows are read in coalesced tiles into shared
// memory, and each thread then runs the two sequential reductions of tenex_numpy::row_statistics for its gene in
// the same order (no fused multiply-add in this unit), so every statistic equals that of fsbw_l_stats_kernel bit for
// bit. One thread per gene reading its row alone left the reductions waiting on memory.
constexpr int kStatsGenes = 32;
constexpr int kStatsTile = 128;

__global__ void fsbw_l_stats_tiled_kernel(
    const float* __restrict__ input,
    float* __restrict__ means,
    float* __restrict__ stds,
    float* __restrict__ mins,
    float* __restrict__ maxs,
    float* __restrict__ widths,
    int32_t* __restrict__ n_bins,
    int32_t* __restrict__ raw_spans,
    int n_vars,
    int64_t n_time,
    float kp) {
    __shared__ float tile[kStatsGenes][kStatsTile + 1];
    const int lane = threadIdx.x;
    const int first = blockIdx.x * kStatsGenes;
    const int genes = min(kStatsGenes, n_vars - first);
    float sum = -0.0f;
    float minimum = FLT_MAX;
    float maximum = -FLT_MAX;
    for (int64_t t0 = 0; t0 < n_time; t0 += kStatsTile) {
        const int width = static_cast<int>(n_time - t0 < kStatsTile ? n_time - t0 : kStatsTile);
        for (int g = 0; g < genes; ++g) {
            const float* row = input + static_cast<int64_t>(first + g) * n_time + t0;
            for (int j = lane; j < width; j += 32) tile[g][j] = row[j];
        }
        __syncwarp();
        if (lane < genes) {
            for (int j = 0; j < width; ++j) {
                const float value = tile[lane][j];
                sum += value;
                minimum = value < minimum ? value : minimum;
                maximum = value > maximum ? value : maximum;
            }
        }
        __syncwarp();
    }
    const float mean = sum / static_cast<float>(n_time);
    float squares = -0.0f;
    for (int64_t t0 = 0; t0 < n_time; t0 += kStatsTile) {
        const int width = static_cast<int>(n_time - t0 < kStatsTile ? n_time - t0 : kStatsTile);
        for (int g = 0; g < genes; ++g) {
            const float* row = input + static_cast<int64_t>(first + g) * n_time + t0;
            for (int j = lane; j < width; j += 32) tile[g][j] = row[j];
        }
        __syncwarp();
        if (lane < genes) {
            for (int j = 0; j < width; ++j) {
                float deviation = tile[lane][j] - mean;
                deviation *= deviation;
                squares += deviation;
            }
        }
        __syncwarp();
    }
    if (lane >= genes) return;
    const tenex_numpy::RowStatistics statistics = tenex_numpy::checked_statistics(
        input + static_cast<int64_t>(first + lane) * n_time, n_time, mean, squares, minimum, maximum);
    const tenex_numpy::FsbwLGeometry geometry = tenex_numpy::fsbw_l_geometry(statistics, kp);
    const int gene = first + lane;
    means[gene] = statistics.mean;
    stds[gene] = statistics.standard_deviation;
    mins[gene] = statistics.minimum;
    maxs[gene] = statistics.maximum;
    widths[gene] = geometry.width;
    n_bins[gene] = geometry.formula_bins;
    raw_spans[gene] = geometry.raw_span;
}

// Genes from which launch_fsbw_l_stats runs the tiled kernel (32 genes to a block).
constexpr int kStatsTiledGenes = 8192;

// Genes of one wave of the statistics of the chunked discretizer: the genes that launch_fsbw_l_stats keeps resident on
// the device at once (one block of one thread per gene: the multiprocessors times the blocks each holds; the tiled
// kernel for waves of kStatsTiledGenes genes or more). A chunk of the input needs no more genes than one wave: the
// input transfer bounds the stage, so more genes per chunk only add waves to a launch and leave fewer chunks to overlap
// the transfer of the next chunk with the kernels of this one, and fewer genes leave multiprocessors without work.
int fsbw_l_stats_wave_genes() {
    int device = 0;
    int multiprocessors = 0;
    TENEX_CUDA_CHECK(cudaGetDevice(&device));
    TENEX_CUDA_CHECK(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device));
    int blocks = 0;
    TENEX_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fsbw_l_stats_kernel, 1, 0));
    int64_t wave = static_cast<int64_t>(std::max(blocks, 1)) * std::max(multiprocessors, 1);
    if (wave >= kStatsTiledGenes) {
        TENEX_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fsbw_l_stats_tiled_kernel, 32, 0));
        wave = std::max<int64_t>(kStatsTiledGenes, static_cast<int64_t>(std::max(blocks, 1)) * multiprocessors *
                                                        kStatsGenes);
    }
    return static_cast<int>(std::min<int64_t>(wave, std::numeric_limits<int>::max()));
}

void launch_fsbw_l_stats(
    const float* input, float* means, float* stds, float* mins, float* maxs, float* widths, int32_t* n_bins,
    int32_t* raw_spans, int n_vars, int64_t n_time, float kp, cudaStream_t stream) {
    if (n_vars <= 0) return;
    // Few genes (a chunk of the chunked discretizer) keep one gene per block, which spreads them over the SMs;
    // many genes go 32 to a block. The test hook fsbw_stats_one_thread selects the first form always (checks).
    if (n_vars < kStatsTiledGenes || tenex_hooks::get("fsbw_stats_one_thread") != nullptr) {
        fsbw_l_stats_kernel<<<n_vars, 1, 0, stream>>>(
            input, means, stds, mins, maxs, widths, n_bins, raw_spans, n_vars, n_time, kp);
        return;
    }
    fsbw_l_stats_tiled_kernel<<<(n_vars + kStatsGenes - 1) / kStatsGenes, 32, 0, stream>>>(
        input, means, stds, mins, maxs, widths, n_bins, raw_spans, n_vars, n_time, kp);
}

// Widens the FSBW-L bins of every gene whose bins occupy more than bin_limit
// values.  The other genes keep their widths.
__global__ void fsbw_l_limit_kernel(
    const float* __restrict__ mins,
    const float* __restrict__ maxs,
    const int32_t* __restrict__ n_per_var,
    float* __restrict__ widths,
    int32_t* __restrict__ n_bins,
    int32_t* __restrict__ raw_spans,
    int n_vars,
    float kp,
    int bin_limit) {
    for (int gene = blockIdx.x * blockDim.x + threadIdx.x;
         gene < n_vars;
         gene += gridDim.x * blockDim.x) {
        if (n_per_var[gene] <= bin_limit) continue;
        const tenex_numpy::FsbwLGeometry geometry =
            tenex_numpy::fsbw_l_limited_geometry(
                mins[gene], maxs[gene], kp, bin_limit);
        widths[gene] = geometry.width;
        n_bins[gene] = geometry.formula_bins;
        raw_spans[gene] = geometry.raw_span;
    }
}

__global__ void binary_metadata_kernel(
    int32_t* __restrict__ n_bins,
    int32_t* __restrict__ raw_spans,
    int n_vars) {
    for (int gene = blockIdx.x * blockDim.x + threadIdx.x;
         gene < n_vars;
         gene += gridDim.x * blockDim.x) {
        n_bins[gene] = 2;
        raw_spans[gene] = 2;
    }
}

// 'mean' is 1[x > S / T] with the exact sum S of the T values of a row, whatever the order of a summation. A finite
// float32 value is an integer multiple of 2^-149 below 2^128 in magnitude, so K = S 2^149 is an integer. The threads
// sum the values as integers in limbs of 16 bits (limb k counts multiples of 2^(16 k)): a value adds three pieces
// below 2^16 to three neighboring limbs, so no int64 sum overflows. The threshold is the largest float32 value v at
// most S / T: a float32 value exceeds S / T exactly when it exceeds v. The same rule as tenex.binarize.
constexpr int kMeanLimbs = 18;
constexpr int kMeanDigits = 24;     // 384 bits hold K of every row of fewer than 2^47 values

__device__ __forceinline__ void add_mean_limbs(long long* limbs, float value) {
    const unsigned int bits = __float_as_uint(value);
    const unsigned int exponent = (bits >> 23) & 0xffu;
    const unsigned long long significand = exponent != 0u ? ((bits & 0x7fffffu) | 0x800000u) : (bits & 0x7fffffu);
    const unsigned int shift = exponent != 0u ? exponent - 1u : 0u;     // value = +-significand 2^(shift - 149)
    const unsigned long long scaled = significand << (shift & 15u);
    const int limb = static_cast<int>(shift >> 4);
    const bool negative = (bits >> 31) != 0u;
    for (int piece = 0; piece < 3; ++piece) {
        const long long part = static_cast<long long>((scaled >> (16 * piece)) & 0xffffull);
        limbs[limb + piece] += negative ? -part : part;
    }
}

// The largest float32 value at most K 2^-149 / count, K = the sum of limbs[k] 2^(16 k), as a double.
__device__ double mean_floor_threshold(const long long* limbs, long long count) {
    unsigned int digit[kMeanDigits];
    // Digits of 16 bits of K in two's complement: the carry out of the top digit is 0 or -1 (the sign of K). A
    // negative K takes the digits of -K.
    bool negative = false;
    for (int pass = 0; pass < 2; ++pass) {
        long long carry = 0;
        for (int k = 0; k < kMeanDigits; ++k) {
            const long long limb = k < kMeanLimbs ? limbs[k] : 0;
            const long long value = (negative ? -limb : limb) + carry;
            digit[k] = static_cast<unsigned int>(value & 0xffff);
            carry = (value - static_cast<long long>(digit[k])) / 65536;
        }
        if (carry >= 0) break;
        negative = true;
    }
    // |K| / count, digit by digit from the top: the quotient replaces the digits.
    const unsigned long long divisor = static_cast<unsigned long long>(count);
    unsigned long long remainder = 0;
    for (int k = kMeanDigits - 1; k >= 0; --k) {
        const unsigned long long current = (remainder << 16) | digit[k];
        digit[k] = static_cast<unsigned int>(current / divisor);
        remainder = current % divisor;
    }
    // The floor of a negative K / count is minus the ceiling of |K| / count.
    if (negative && remainder != 0) {
        for (int k = 0; k < kMeanDigits; ++k) {
            if (++digit[k] <= 0xffffu) break;
            digit[k] = 0;
        }
    }
    int top = kMeanDigits - 1;
    while (top >= 0 && digit[top] == 0) --top;
    if (top < 0) return 0.0;
    int length = 16 * top;
    for (unsigned int value = digit[top]; value != 0; value >>= 1) ++length;
    // The 24 significant bits of a float32 value: the quotient keeps them (rounded down for a positive K, up for
    // the magnitude of a negative K).
    const int drop = length > 24 ? length - 24 : 0;
    const int first = drop >> 4;
    unsigned long long window = 0;
    for (int k = 0; k < 3 && first + k < kMeanDigits; ++k) {
        window |= static_cast<unsigned long long>(digit[first + k]) << (16 * k);
    }
    unsigned long long kept = (window >> (drop & 15)) & 0xffffffull;
    bool below = (window & ((1ull << (drop & 15)) - 1ull)) != 0ull;
    for (int k = 0; k < first; ++k) below = below || digit[k] != 0u;
    if (negative && below) ++kept;
    const double magnitude = ldexp(static_cast<double>(kept), drop - 149);
    return negative ? -magnitude : magnitude;
}

// The threshold of 'mean' of each row (one block of kBlock threads for each row).
__global__ void mean_threshold_kernel(
    const float* __restrict__ input,
    double* __restrict__ thresholds,
    int n_vars,
    int64_t n_time) {
    const int gene = blockIdx.x;
    if (gene >= n_vars) return;
    const float* row = input + static_cast<int64_t>(gene) * n_time;
    long long limbs[kMeanLimbs] = {};
    for (int64_t t = threadIdx.x; t < n_time; t += blockDim.x) add_mean_limbs(limbs, row[t]);
    __shared__ long long warp_limbs[kBlock / 32][kMeanLimbs];
    __shared__ long long row_limbs[kMeanLimbs];
    for (int k = 0; k < kMeanLimbs; ++k) {
        long long sum = limbs[k];
        for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_down_sync(0xffffffff, sum, offset);
        if ((threadIdx.x & 31) == 0) warp_limbs[threadIdx.x >> 5][k] = sum;
    }
    __syncthreads();
    if (threadIdx.x < kMeanLimbs) {
        long long sum = 0;
        for (int warp = 0; warp < static_cast<int>(blockDim.x >> 5); ++warp) sum += warp_limbs[warp][threadIdx.x];
        row_limbs[threadIdx.x] = sum;
    }
    __syncthreads();
    if (threadIdx.x == 0) thresholds[gene] = mean_floor_threshold(row_limbs, static_cast<long long>(n_time));
}

__global__ void binary_assign_kernel(
    const float* __restrict__ input,
    const double* __restrict__ thresholds,
    int32_t* __restrict__ output,
    int64_t total,
    int64_t n_time,
    int mode) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int gene = static_cast<int>(index / n_time);
        const double threshold = mode == kBinaryNonzero ? 0.0 : thresholds[gene];
        output[index] = static_cast<double>(input[index]) > threshold ? 1 : 0;
    }
}

// The FSBW-L raw bin of a value of a gene: its distance above the shifted minimum in widths, inside [0, raw_span).
// Every kernel that needs a raw bin computes it here, so all of them give the same bin (no fused multiply-add in this
// unit).
__device__ __forceinline__ int fsbw_l_raw_bin(float value, float width, float minimum, int raw_span, float kp) {
    const float shifted_min = minimum - kp * width;
    const int raw = static_cast<int>(floorf((value - shifted_min) / width));
    return max(0, min(raw, raw_span - 1));
}

template <typename BinT>
__global__ void fsbw_l_assign_kernel(
    const float* __restrict__ input,
    const float* __restrict__ widths,
    const float* __restrict__ mins,
    const int32_t* __restrict__ raw_spans,
    BinT* __restrict__ raw_bins,
    int n_vars,
    int64_t n_time,
    float kp) {
    const int64_t total = static_cast<int64_t>(n_vars) * n_time;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int gene = static_cast<int>(index / n_time);
        raw_bins[index] = static_cast<BinT>(fsbw_l_raw_bin(input[index], widths[gene], mins[gene], raw_spans[gene], kp));
    }
}

// The occupied FSBW-L raw bins of `n_vars` genes (mapping row of a gene: `span` flags), from their values.
__global__ void fsbw_l_mark_kernel(
    const float* __restrict__ input,
    const float* __restrict__ widths,
    const float* __restrict__ mins,
    const int32_t* __restrict__ raw_spans,
    int32_t* __restrict__ mapping,
    int n_vars,
    int64_t n_time,
    int span,
    float kp) {
    const int64_t total = static_cast<int64_t>(n_vars) * n_time;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int gene = static_cast<int>(index / n_time);
        const int raw = fsbw_l_raw_bin(input[index], widths[gene], mins[gene], raw_spans[gene], kp);
        // Every writer stores the same flag, so a plain store after a read suffices (no atomic serializes the many
        // values of a gene in its most frequent bin).
        int32_t* flag = &mapping[static_cast<int64_t>(gene) * span + raw];
        if (*flag == 0) *flag = 1;
    }
}

// The dense bins of `n_vars` genes (the rank of the raw bin of a value among the occupied raw bins of its gene, from
// the mapping that prefix_occupancy_kernel made), from their values.
template <typename BinT>
__global__ void fsbw_l_dense_assign_kernel(
    const float* __restrict__ input,
    const float* __restrict__ widths,
    const float* __restrict__ mins,
    const int32_t* __restrict__ raw_spans,
    const int32_t* __restrict__ mapping,
    BinT* __restrict__ bins,
    int n_vars,
    int64_t n_time,
    int span,
    float kp) {
    const int64_t total = static_cast<int64_t>(n_vars) * n_time;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int gene = static_cast<int>(index / n_time);
        const int raw = fsbw_l_raw_bin(input[index], widths[gene], mins[gene], raw_spans[gene], kp);
        bins[index] = static_cast<BinT>(mapping[static_cast<int64_t>(gene) * span + raw]);
    }
}

// Input in compressed sparse rows (HostCsr): the cells without an entry hold +0.
//
// The first cell without an entry of a gene with `count` entries in increasing cells: cells[k] - k does not decrease,
// so it is the first k with cells[k] > k (binary search), or count. The cells before it all have entries; a cell
// without an entry exists when it is below n_time.
__device__ __forceinline__ int first_zero_cell(const int32_t* __restrict__ cells, int count) {
    int low = 0;
    int high = count;
    while (low < high) {
        const int middle = (low + high) >> 1;
        if (cells[middle] > middle) high = middle; else low = middle + 1;
    }
    return low;
}

// Keeps the first in order of the smallest (largest) values: strict comparisons in increasing order keep the first
// of equal values (-0 and +0 compare equal), and the pairs (value, order key) combine in any order with the earlier
// key on a tie.
__device__ __forceinline__ void keep_minimum(float& value, int& key, float other, int other_key) {
    if (other < value || (!(value < other) && other_key < key)) {
        value = other;
        key = other_key;
    }
}

__device__ __forceinline__ void keep_maximum(float& value, int& key, float other, int other_key) {
    if (other > value || (!(value > other) && other_key < key)) {
        value = other;
        key = other_key;
    }
}

// FSBW-L statistics of the rows, bit for bit those of tenex_numpy::row_statistics over the dense rows, one warp per
// gene. The dense rows hold +0 in the cells without an entry; their contributions follow.
//  - Sum, first pass: s + (+0) = s for every s except -0 (it becomes +0), and in round to nearest a sum becomes -0
//    only when both terms are -0, so after the first +0 the sum never is -0 again. The serial sum of the dense row is
//    therefore the serial sum of the entries in order with one +0 added at the first cell without an entry.
//  - Extrema: the serial scan with strict comparisons from FLT_MAX (-FLT_MAX) keeps the first of the cells with the
//    smallest (largest) value. The lanes scan their entries and the first +0 cell, and combine with the earlier
//    order key on a tie (keys 2 k + 1 for entry k and 2 z for the first +0 cell z, which follows the z entries of
//    the cells below it).
//  - Squares, second pass: the squared deviation of every cell in cell order (the deviation of +0 is the same float32
//    operations as in the dense pass, computed once). The lanes lay out windows of 256 cells (the term of +0, then
//    the terms of the entries in their cells), and the serial additions run over each window in order.
// O(nonzeros) reads and O(n_time) dependent additions per gene.
constexpr int kCsrWarps = 8;                                  // genes of a block of the CSR kernels
constexpr int kCsrChunk = 256;                                // entries or cells of a gene staged at a time

// Second pass of fsbw_l_stats_csr_kernel: the sum of the squared deviations of the cells of one gene in cell order,
// computed by every lane of the warp. Windows of kCsrChunk cells hold the term of +0, then the terms of the entries
// in their cells (written by the lanes), and the serial additions run over each window in order. The entries of a
// window are the next ones from the pointer (the cells increase), at most kCsrChunk; Ahead groups of 32 are loaded
// one window ahead, and a window that needs more loads the rest at once.
template <int Ahead>
__device__ __forceinline__ float csr_squares(
    const int32_t* __restrict__ cells, const float* __restrict__ row, int count, int length, float mean,
    float zero_deviation, float* __restrict__ terms, int lane) {
    constexpr int kGroups = kCsrChunk / 32;
    float squares = -0.0f;
    int pointer = 0;                                          // first entry at or after the window
    int held_cells[kGroups];
    float held_values[kGroups];
#pragma unroll
    for (int i = 0; i < kGroups; ++i) {
        const int k = lane + 32 * i;
        held_cells[i] = i < Ahead && k < count ? cells[k] : INT_MAX;
        held_values[i] = i < Ahead && k < count ? row[k] : 0.0f;
    }
    for (int window = 0; window < length; window += kCsrChunk) {
        const int end = window + min(kCsrChunk, length - window);
        __syncwarp();
#pragma unroll
        for (int i = 0; i < kGroups; ++i) terms[lane + 32 * i] = zero_deviation;
        __syncwarp();
        int inside_count = 0;
        bool group_full = true;                               // every group so far lies inside the window
#pragma unroll
        for (int i = 0; i < Ahead; ++i) {
            if (group_full) {
                const bool inside = held_cells[i] < end;
                if (inside) {
                    float deviation = held_values[i] - mean;
                    deviation *= deviation;
                    terms[held_cells[i] - window] = deviation;
                }
                const unsigned int inside_lanes = __ballot_sync(0xffffffffu, inside);
                inside_count += __popc(inside_lanes);
                group_full = inside_lanes == 0xffffffffu;
            }
        }
        if (Ahead < kGroups && group_full) {
#pragma unroll
            for (int i = Ahead; i < kGroups; ++i) {
                const int k = pointer + lane + 32 * i;
                held_cells[i] = k < count ? cells[k] : INT_MAX;
                held_values[i] = k < count ? row[k] : 0.0f;
            }
#pragma unroll
            for (int i = Ahead; i < kGroups; ++i) {
                if (group_full) {
                    const bool inside = held_cells[i] < end;
                    if (inside) {
                        float deviation = held_values[i] - mean;
                        deviation *= deviation;
                        terms[held_cells[i] - window] = deviation;
                    }
                    const unsigned int inside_lanes = __ballot_sync(0xffffffffu, inside);
                    inside_count += __popc(inside_lanes);
                    group_full = inside_lanes == 0xffffffffu;
                }
            }
        }
        pointer += inside_count;
#pragma unroll
        for (int i = 0; i < Ahead; ++i) {
            const int k = pointer + lane + 32 * i;
            held_cells[i] = k < count ? cells[k] : INT_MAX;
            held_values[i] = k < count ? row[k] : 0.0f;
        }
        __syncwarp();
        const float4* quads = reinterpret_cast<const float4*>(terms);
        const int quad_count = (end - window) >> 2;
#pragma unroll 16
        for (int q = 0; q < quad_count; ++q) {
            const float4 four = quads[q];
            squares += four.x;
            squares += four.y;
            squares += four.z;
            squares += four.w;
        }
        for (int j = quad_count << 2; j < end - window; ++j) squares += terms[j];
    }
    return squares;
}

// tenex_numpy::float64_standard_deviation of the dense row of a CSR gene (+0 in the cells without an entry), in
// cell order, by one thread: the width of a gene whose float32 statistics cannot be trusted.
__device__ float csr_float64_standard_deviation(
    const int32_t* __restrict__ cells, const float* __restrict__ row, int count, int length, float minimum) {
    const double pivot = static_cast<double>(minimum);
    double sum = 0.0;
    for (int t = 0, k = 0; t < length; ++t) {
        const float value = k < count && cells[k] == t ? row[k++] : 0.0f;
        sum += static_cast<double>(value) - pivot;
    }
    const double center = sum / static_cast<double>(length);
    double squares = 0.0;
    for (int t = 0, k = 0; t < length; ++t) {
        const float value = k < count && cells[k] == t ? row[k++] : 0.0f;
        const double deviation = (static_cast<double>(value) - pivot) - center;
        squares += deviation * deviation;
    }
    return static_cast<float>(sqrt(squares / static_cast<double>(length - 1)));
}

__global__ void __launch_bounds__(kCsrWarps * 32) fsbw_l_stats_csr_kernel(
    const int64_t* __restrict__ indptr,
    const int32_t* __restrict__ indices,
    const float* __restrict__ values,
    float* __restrict__ means,
    float* __restrict__ stds,
    float* __restrict__ mins,
    float* __restrict__ maxs,
    float* __restrict__ widths,
    int32_t* __restrict__ n_bins,
    int32_t* __restrict__ raw_spans,
    int n_vars,
    int64_t n_time,
    float kp) {
    __shared__ __align__(16) float staged_terms[kCsrWarps][kCsrChunk];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int gene = blockIdx.x * kCsrWarps + warp;
    if (gene >= n_vars) return;                               // the whole warp
    float* terms = staged_terms[warp];
    const int64_t begin = indptr[gene];
    const int count = static_cast<int>(indptr[gene + 1] - begin);   // <= n_time < 2^31 (checked)
    const int length = static_cast<int>(n_time);
    const int32_t* cells = indices + begin;
    const float* row = values + begin;
    const int first_zero = first_zero_cell(cells, count);
    const bool has_zero = first_zero < length;

    float sum = -0.0f;
    float minimum = FLT_MAX;
    float maximum = -FLT_MAX;
    int minimum_key = INT_MAX;
    int maximum_key = INT_MAX;
    constexpr int kPerLane = kCsrChunk / 32;
    float held[kPerLane];                                     // the next chunk of entries, loaded ahead
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) held[i] = lane + 32 * i < count ? row[lane + 32 * i] : 0.0f;
    for (int base = 0; base < count; base += kCsrChunk) {
        const int chunk = min(kCsrChunk, count - base);
        __syncwarp();
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            const int j = lane + 32 * i;
            terms[j] = held[i];
            const int key = 2 * (base + j) + 1;
            if (j < chunk && held[i] < minimum) { minimum = held[i]; minimum_key = key; }
            if (j < chunk && held[i] > maximum) { maximum = held[i]; maximum_key = key; }
        }
        __syncwarp();
#pragma unroll
        for (int i = 0; i < kPerLane; ++i) {
            const int k = base + kCsrChunk + lane + 32 * i;
            held[i] = k < count ? row[k] : 0.0f;
        }
        if (first_zero >= base && first_zero < base + chunk) {
            int j = 0;
            for (; j < first_zero - base; ++j) sum += terms[j];
            sum += 0.0f;
            for (; j < chunk; ++j) sum += terms[j];
        } else {
            const float4* quads = reinterpret_cast<const float4*>(terms);
            const int full = chunk >> 2;
#pragma unroll 16
            for (int q = 0; q < full; ++q) {
                const float4 four = quads[q];
                sum += four.x;
                sum += four.y;
                sum += four.z;
                sum += four.w;
            }
            for (int j = full << 2; j < chunk; ++j) sum += terms[j];
        }
    }
    if (has_zero && first_zero == count) sum += 0.0f;
    if (has_zero && lane == 0) {
        keep_minimum(minimum, minimum_key, 0.0f, 2 * first_zero);
        keep_maximum(maximum, maximum_key, 0.0f, 2 * first_zero);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_minimum = __shfl_xor_sync(0xffffffffu, minimum, offset);
        const int other_minimum_key = __shfl_xor_sync(0xffffffffu, minimum_key, offset);
        const float other_maximum = __shfl_xor_sync(0xffffffffu, maximum, offset);
        const int other_maximum_key = __shfl_xor_sync(0xffffffffu, maximum_key, offset);
        keep_minimum(minimum, minimum_key, other_minimum, other_minimum_key);
        keep_maximum(maximum, maximum_key, other_maximum, other_maximum_key);
    }

    const float mean = sum / static_cast<float>(n_time);
    float zero_deviation = 0.0f - mean;
    zero_deviation *= zero_deviation;
    // Genes with at least one entry in 8 cells on average load all groups of a window ahead, the others one.
    const float squares = static_cast<int64_t>(count) * 8 >= length
        ? csr_squares<kCsrChunk / 32>(cells, row, count, length, mean, zero_deviation, terms, lane)
        : csr_squares<1>(cells, row, count, length, mean, zero_deviation, terms, lane);
    if (lane != 0) return;
    const float variance = squares / static_cast<float>(n_time - 1);
    float standard_deviation = sqrtf(variance);
    bool representable = true;
    if (!tenex_numpy::float32_statistics_trusted(n_time, mean, variance, minimum, maximum)) {
        standard_deviation = csr_float64_standard_deviation(cells, row, count, length, minimum);
        representable = tenex_numpy::float32_geometry_exists(standard_deviation, minimum, maximum);
    }
    if (standard_deviation == 0.0f) standard_deviation = 1.0f;
    const tenex_numpy::RowStatistics statistics{mean, standard_deviation, minimum, maximum, representable};
    const tenex_numpy::FsbwLGeometry geometry = tenex_numpy::fsbw_l_geometry(statistics, kp);
    means[gene] = statistics.mean;
    stds[gene] = statistics.standard_deviation;
    mins[gene] = statistics.minimum;
    maxs[gene] = statistics.maximum;
    widths[gene] = geometry.width;
    n_bins[gene] = geometry.formula_bins;
    raw_spans[gene] = geometry.raw_span;
}

// The occupied FSBW-L raw bins of compressed rows of `n_vars` genes (mapping row of a gene: `span` flags): the raw
// bins of the entries and, when a cell without an entry exists, the raw bin of +0 (every such cell holds +0). One warp
// per gene, O(nonzeros); a flag already set is not written again.
__global__ void __launch_bounds__(kCsrWarps * 32) csr_fsbw_l_mark_kernel(
    const int64_t* __restrict__ indptr,
    const int32_t* __restrict__ indices,
    const float* __restrict__ values,
    const float* __restrict__ widths,
    const float* __restrict__ mins,
    const int32_t* __restrict__ raw_spans,
    int32_t* __restrict__ mapping,
    int n_vars,
    int64_t n_time,
    int span,
    float kp) {
    const int lane = threadIdx.x & 31;
    const int gene = blockIdx.x * kCsrWarps + (threadIdx.x >> 5);
    if (gene >= n_vars) return;
    const int64_t begin = indptr[gene];
    const int count = static_cast<int>(indptr[gene + 1] - begin);
    const float width = widths[gene];
    const float minimum = mins[gene];
    const int raw_span = raw_spans[gene];
    int32_t* occupied = mapping + static_cast<int64_t>(gene) * span;
    for (int k = lane; k < count; k += 32) {
        const int raw = fsbw_l_raw_bin(values[begin + k], width, minimum, raw_span, kp);
        if (occupied[raw] == 0) occupied[raw] = 1;
    }
    if (lane == 0 && first_zero_cell(indices + begin, count) < n_time) {
        occupied[fsbw_l_raw_bin(0.0f, width, minimum, raw_span, kp)] = 1;
    }
}

// FSBW-L dense bins of compressed rows (the dense rank of the raw bin of each value, from the mapping that
// prefix_occupancy_kernel made): a block takes a tile of kCsrTile cells of one gene, gives every cell the bin of +0,
// and then the cells of its tile with an entry theirs (the entries of the tile by binary search in the cells of the
// gene).
constexpr int kCsrTile = 8192;

template <typename BinT>
__global__ void csr_fsbw_l_dense_assign_kernel(
    const int64_t* __restrict__ indptr,
    const int32_t* __restrict__ indices,
    const float* __restrict__ values,
    const float* __restrict__ widths,
    const float* __restrict__ mins,
    const int32_t* __restrict__ raw_spans,
    const int32_t* __restrict__ mapping,
    BinT* __restrict__ bins,
    int64_t n_time,
    int tiles,
    int span,
    float kp) {
    const int gene = static_cast<int>(blockIdx.x / static_cast<unsigned int>(tiles));
    const int64_t first = static_cast<int64_t>(blockIdx.x % static_cast<unsigned int>(tiles)) * kCsrTile;
    const int64_t last = first + kCsrTile < n_time ? first + kCsrTile : n_time;
    const float width = widths[gene];
    const float minimum = mins[gene];
    const int raw_span = raw_spans[gene];
    const int32_t* rank = mapping + static_cast<int64_t>(gene) * span;
    BinT* row = bins + static_cast<int64_t>(gene) * n_time;
    {
        const BinT zero_bin = static_cast<BinT>(rank[fsbw_l_raw_bin(0.0f, width, minimum, raw_span, kp)]);
        for (int64_t cell = first + threadIdx.x; cell < last; cell += blockDim.x) row[cell] = zero_bin;
    }
    // The entries of the tile: [lower bound of first, lower bound of last) in the sorted cells of the gene.
    int64_t lo = indptr[gene];
    int64_t hi = indptr[gene + 1];
    int64_t a = lo;
    int64_t b = hi;
    while (a < b) {
        const int64_t middle = a + ((b - a) >> 1);
        if (indices[middle] < first) a = middle + 1; else b = middle;
    }
    lo = a;
    b = hi;
    while (a < b) {
        const int64_t middle = a + ((b - a) >> 1);
        if (indices[middle] < last) a = middle + 1; else b = middle;
    }
    hi = a;
    __syncthreads();                                          // the +0 bins of the tile before its entries
    for (int64_t k = lo + threadIdx.x; k < hi; k += blockDim.x) {
        row[indices[k]] = static_cast<BinT>(rank[fsbw_l_raw_bin(values[k], width, minimum, raw_span, kp)]);
    }
}

// Dense rows from CSR rows (the other discretizers): the rows are cleared to +0 first (cudaMemsetAsync).
__global__ void csr_scatter_kernel(
    const int64_t* __restrict__ indptr,
    const int32_t* __restrict__ indices,
    const float* __restrict__ values,
    float* __restrict__ dense,
    int64_t n_time) {
    const int gene = blockIdx.x;
    float* row = dense + static_cast<int64_t>(gene) * n_time;
    for (int64_t k = indptr[gene] + threadIdx.x; k < indptr[gene + 1]; k += blockDim.x) {
        row[indices[k]] = values[k];
    }
}

// Checks of CSR rows, one warp per gene: cells increasing within each row and inside [0, n_time) (flag 4), and a
// cell without an entry in some row (flag 2, a value <= 0 for the log method).
__global__ void __launch_bounds__(kCsrWarps * 32) csr_check_kernel(
    const int64_t* __restrict__ indptr,
    const int32_t* __restrict__ indices,
    int n_vars,
    int64_t n_time,
    int* __restrict__ flags) {
    const int lane = threadIdx.x & 31;
    const int gene = blockIdx.x * kCsrWarps + (threadIdx.x >> 5);
    if (gene >= n_vars) return;
    const int64_t begin = indptr[gene];
    const int64_t end = indptr[gene + 1];
    int local = 0;
    if (end < begin || end - begin > n_time) {
        local = 4;
    } else {
        for (int64_t k = begin + lane; k < end; k += 32) {
            const int64_t cell = indices[k];
            const int64_t previous = k > begin ? static_cast<int64_t>(indices[k - 1]) : int64_t{-1};
            if (cell <= previous || cell >= n_time) local |= 4;
        }
        if (lane == 0 && end - begin < n_time) local |= 2;
    }
    if (local != 0) atomicOr(flags, local);
}

__global__ void alternative_metadata_kernel(
    const float* __restrict__ stds,
    const float* __restrict__ mins,
    const float* __restrict__ maxs,
    int32_t* __restrict__ n_bins,
    int32_t* __restrict__ raw_spans,
    float* __restrict__ origins,
    float* __restrict__ widths,
    int32_t* __restrict__ raw_minimum,
    int n_vars,
    int mode,
    int requested_bins,
    float kp) {
    for (int gene = blockIdx.x * blockDim.x + threadIdx.x;
         gene < n_vars;
         gene += gridDim.x * blockDim.x) {
        const float range = maxs[gene] - mins[gene];
        if (mode == kFsbw || mode == kFsbwR) {
            const float width = mode == kFsbw ? kp * stds[gene] : stds[gene];
            const float origin = mode == kFsbw
                ? mins[gene]
                : mins[gene] + kp * stds[gene];
            int first = static_cast<int>(floorf((mins[gene] - origin) / width));
            int last = static_cast<int>(floorf((maxs[gene] - origin) / width));
            origins[gene] = origin;
            widths[gene] = width;
            raw_minimum[gene] = first;
            raw_spans[gene] = max(1, last - first + 1);
            n_bins[gene] = mode == kFsbw
                ? static_cast<int32_t>(ceilf(range / width))
                : static_cast<int32_t>(ceilf(range / stds[gene]));
            continue;
        }

        int bins = requested_bins > 0
            ? requested_bins
            : static_cast<int>(ceilf(range / stds[gene]));
        // k-means takes one cluster at least. The formula gives 0 for a gene
        // without spread (a constant gene) and for a standard deviation that
        // is not finite, and such a gene gets one bin.
        if (mode == kKMeans && bins < 1) bins = 1;
        n_bins[gene] = bins;
        if (mode == kMedian || mode == kQuantile) {
            raw_spans[gene] = 2;
        } else if (mode == kFsbn || mode == kLog) {
            // np.digitize over `bins` edge points returns labels in [0, bins].
            raw_spans[gene] = max(1, bins + 1);
        } else {
            raw_spans[gene] = max(1, bins);
        }
        if (mode == kLog) {
            origins[gene] = static_cast<float>(numpy_log10_floor(mins[gene]));
            widths[gene] = static_cast<float>(numpy_log10_ceil(maxs[gene]));
        } else {
            origins[gene] = mins[gene];
            widths[gene] = range;
        }
        raw_minimum[gene] = 0;
    }
}

__global__ void alternative_assign_kernel(
    const float* __restrict__ input,
    const float* __restrict__ mins,
    const float* __restrict__ maxs,
    const float* __restrict__ origins,
    const float* __restrict__ widths,
    const int32_t* __restrict__ raw_minimum,
    const int32_t* __restrict__ n_bins,
    const double* __restrict__ thresholds,
    int32_t* __restrict__ output,
    int n_vars,
    int64_t n_time,
    int mode) {
    const int64_t total = static_cast<int64_t>(n_vars) * n_time;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int gene = static_cast<int>(index / n_time);
        const float value = input[index];
        if (mode == kFsbw || mode == kFsbwR) {
            int raw = static_cast<int32_t>(
                floorf((value - origins[gene]) / widths[gene]));
            output[index] = raw - raw_minimum[gene];
        } else if (mode == kFsbn) {
            // np.digitize(row, np.linspace(min, max, bins)) of a float32 row. NumPy evaluates these edges in
            // float32 with one rounding per operation: step = (max - min) / (bins - 1), edge = i * step + min
            // (i / (bins - 1) * (max - min) + min when step is zero), and the last edge is max.
            const int bins = n_bins[gene];
            const float minimum = mins[gene];
            const float delta = __fsub_rn(maxs[gene], minimum);
            const float divisor = static_cast<float>(bins - 1);
            const float step = bins > 1 ? __fdiv_rn(delta, divisor) : 0.0f;
            int left = 0;
            int right = bins;
            while (left < right) {
                const int middle = (left + right) >> 1;
                float edge = minimum;
                if (bins > 1) {
                    if (middle == bins - 1) {
                        edge = maxs[gene];
                    } else {
                        const float index_value = static_cast<float>(middle);
                        const float scaled = step == 0.0f
                            ? __fmul_rn(__fdiv_rn(index_value, divisor), delta)
                            : __fmul_rn(index_value, step);
                        edge = __fadd_rn(scaled, minimum);
                    }
                }
                if (edge <= value) left = middle + 1;
                else right = middle;
            }
            output[index] = left;
        } else if (mode == kLog) {
            // np.digitize(row, np.logspace(log_min, log_max, bins)) with the edges of tenex_numpy::log_edge, the
            // edges of every route of the log discretizer.
            const int bins = n_bins[gene];
            const double log_minimum = static_cast<double>(static_cast<int>(origins[gene]));
            const double log_maximum = static_cast<double>(static_cast<int>(widths[gene]));
            int left = 0;
            int right = bins;
            while (left < right) {
                const int middle = (left + right) >> 1;
                const double edge = tenex_numpy::log_edge(log_minimum, log_maximum, bins, middle);
                if (edge <= static_cast<double>(value)) left = middle + 1;
                else right = middle;
            }
            output[index] = left;
        } else if (mode == kMedian || mode == kQuantile) {
            output[index] = static_cast<double>(value) > thresholds[gene] ? 1 : 0;
        }
    }
}

__global__ void row_offsets_kernel(int32_t* offsets, int n_vars, int64_t n_time) {
    for (int gene = blockIdx.x * blockDim.x + threadIdx.x;
         gene <= n_vars;
         gene += gridDim.x * blockDim.x) {
        offsets[gene] = static_cast<int32_t>(gene * n_time);
    }
}

// 'median' and 'quantile' are 1[x > Q] with Q = a + w (b - a), the linear interpolation between the order statistics
// a <= b of a row at its position q (T - 1) in float64 (w is the fractional part of the position). Every value of the
// row lies at or below a or at or above b. When a == b (also when w == 0, where b is a) Q is a and a value is active
// when it exceeds a. Otherwise Q lies strictly between a and b, and a value is active when it is at least b, which for
// a float32 value is when it exceeds the largest double below b. The threshold of each sorted row is a or that value,
// so no rounding of Q decides a state. The same rule as tenex.binarize.
__global__ void quantile_threshold_kernel(
    const float* __restrict__ sorted,
    double* __restrict__ thresholds,
    int n_vars,
    int64_t n_time,
    double quantile) {
    for (int gene = blockIdx.x * blockDim.x + threadIdx.x;
         gene < n_vars;
         gene += gridDim.x * blockDim.x) {
        const double position = quantile * static_cast<double>(n_time - 1);
        const int64_t lower = static_cast<int64_t>(floor(position));
        const int64_t upper = static_cast<int64_t>(ceil(position));
        const float* row = sorted + static_cast<int64_t>(gene) * n_time;
        const double low = static_cast<double>(row[lower]);
        const double high = static_cast<double>(row[upper]);
        thresholds[gene] = low < high ? nextafter(high, -DBL_MAX) : low;
    }
}

__device__ __forceinline__ double row_quantile(
    const float* row,
    int64_t n_time,
    int numerator,
    int denominator,
    bool percentages) {
    // pandas.qcut constructs q with np.linspace(0, 1, bins + 1). pandas 3
    // passes q to np.quantile; earlier pandas passes q * 100.0 to
    // np.percentile, which divides it by 100 before the linear interpolation.
    // Preserve these operation sequences: the linspace step is rounded before
    // multiplication by the numerator, the percentage round trip is rounded
    // twice, and NumPy _lerp forms the endpoint difference in the input
    // (float32) dtype.
    const double quantile_step = __ddiv_rn(1.0, static_cast<double>(denominator));
    const double linspace_value = numerator == denominator
        ? 1.0
        : __dmul_rn(static_cast<double>(numerator), quantile_step);
    const double quantile = percentages
        ? __ddiv_rn(__dmul_rn(linspace_value, 100.0), 100.0)
        : linspace_value;
    const double position = __dmul_rn(static_cast<double>(n_time - 1), quantile);
    const int64_t lower = static_cast<int64_t>(floor(position));
    const int64_t upper = static_cast<int64_t>(ceil(position));
    const double fraction = position - static_cast<double>(lower);
    const float difference = row[upper] - row[lower];
    if (fraction >= 0.5) {
        return static_cast<double>(row[upper]) -
            static_cast<double>(difference) * (1.0 - fraction);
    }
    return static_cast<double>(row[lower]) +
        static_cast<double>(difference) * fraction;
}

__global__ void fsbq_assign_kernel(
    const float* __restrict__ input,
    const float* __restrict__ sorted,
    const int32_t* __restrict__ n_bins,
    int32_t* __restrict__ output,
    int n_vars,
    int64_t n_time,
    bool percentages) {
    const int64_t total = static_cast<int64_t>(n_vars) * n_time;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int gene = static_cast<int>(index / n_time);
        const int bins = n_bins[gene];
        const float value = input[index];
        const float* row = sorted + static_cast<int64_t>(gene) * n_time;
        // pandas.qcut(..., duplicates="drop") first removes repeated
        // quantile edges, then assigns right-closed intervals.  Counting only
        // distinct internal boundaries strictly below the observation exactly
        // reproduces that partition, including a run of tied minima.
        double previous = row_quantile(row, n_time, 0, bins, percentages);
        int label = 0;
        for (int boundary_index = 1; boundary_index < bins; ++boundary_index) {
            const double boundary = row_quantile(
                row, n_time, boundary_index, bins, percentages);
            if (boundary == previous) continue;
            if (boundary >= static_cast<double>(value)) break;
            ++label;
            previous = boundary;
        }
        output[index] = label;
    }
}

__device__ __forceinline__ double mt19937_uniform(
    uint32_t* state,
    int& index) {
    const uint32_t high = tenex_mt19937::next(state, index) >> 5;
    const uint32_t low = tenex_mt19937::next(state, index) >> 6;
    return (static_cast<double>(high) * 67108864.0 + low) /
        9007199254740992.0;
}

__device__ __forceinline__ float openblas_lane_total(const float* lanes) {
    const float first = (lanes[0] + lanes[4]) + (lanes[1] + lanes[5]);
    const float second = (lanes[2] + lanes[6]) + (lanes[3] + lanes[7]);
    return first + second;
}

__device__ __forceinline__ float openblas_four_lane_total(
    const float* lanes) {
    return (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
}

// Reproduce the float32 reduction used by OpenBLAS for a vector dot product
// with an all-ones vector. NumPy uses this operation for the current
// k-means++ potential.
__device__ float openblas_ones_dot(
    const float* values,
    int64_t count) {
    float total = 0.0f;
    const int64_t vectorized = count & ~static_cast<int64_t>(3);
    for (int64_t panel = 0; panel < vectorized; panel += 4096) {
        const int64_t end = min(panel + 4096, vectorized);
        float lanes[8] = {0.0f, 0.0f, 0.0f, 0.0f,
                          0.0f, 0.0f, 0.0f, 0.0f};
        for (int64_t t = panel; t < end; ++t) {
            lanes[(t - panel) & 7] += values[t];
        }
        total += openblas_lane_total(lanes);
    }
    float tail = 0.0f;
    for (int64_t t = vectorized; t < count; ++t) tail += values[t];
    return total + tail;
}

__device__ __forceinline__ float shifted_origin(
    float minimum,
    float std,
    float kp,
    int component) {
    if (component == 1) return minimum + kp * std;
    if (component == 2) return minimum - kp * std;
    return minimum;
}

// (component + 1) 10^ceil(log10(raw_maximum)): the smallest power of ten at or above raw_maximum, by integer steps (0
// for raw_maximum <= 0, the value of 10^ceil(log10(0)) = 10^-inf before the cast)
__device__ __forceinline__ int tag_coefficient(int raw_maximum, int component) {
    if (raw_maximum <= 0) return 0;
    long long scale = 1;
    while (scale < raw_maximum) scale *= 10;
    return (component + 1) * static_cast<int>(scale);
}

__global__ void fsbw_multi_metadata_kernel(
    const float* __restrict__ stds,
    const float* __restrict__ mins,
    const float* __restrict__ maxs,
    int32_t* __restrict__ n_bins,
    int32_t* __restrict__ raw_spans,
    int32_t* __restrict__ raw_minimum,
    int n_vars,
    float kp,
    bool tagged) {
    for (int gene = blockIdx.x * blockDim.x + threadIdx.x;
         gene < n_vars;
         gene += gridDim.x * blockDim.x) {
        int minimum = INT_MAX;
        int maximum = INT_MIN;
        for (int component = 0; component < 3; ++component) {
            const float origin = shifted_origin(
                mins[gene], stds[gene], kp, component);
            int first = static_cast<int>(floorf((mins[gene] - origin) / stds[gene]));
            int last = static_cast<int>(floorf((maxs[gene] - origin) / stds[gene]));
            if (tagged) {
                const int coefficient = tag_coefficient(last, component);
                first += coefficient;
                last += coefficient;
            }
            minimum = min(minimum, first);
            maximum = max(maximum, last);
        }
        n_bins[gene] = static_cast<int32_t>(
            ceilf((maxs[gene] - mins[gene]) / stds[gene]));
        // A gene with the same value in every cell has one bin. Its three shifted origins alone would give two raw
        // bins (0, -1 and 0), so fsbw_multi_assign_kernel writes one raw bin for it.
        const bool constant = mins[gene] == maxs[gene];
        raw_minimum[gene] = constant ? 0 : minimum;
        raw_spans[gene] = constant ? 1 : max(1, maximum - minimum + 1);
    }
}

__global__ void fsbw_multi_assign_kernel(
    const float* __restrict__ input,
    const float* __restrict__ stds,
    const float* __restrict__ mins,
    const float* __restrict__ maxs,
    const int32_t* __restrict__ raw_minimum,
    int32_t* __restrict__ output,
    int n_vars,
    int64_t n_time,
    float kp,
    bool tagged) {
    const int64_t total = static_cast<int64_t>(n_vars) * n_time;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int gene = static_cast<int>(index / n_time);
        const int64_t t = index % n_time;
        const float value = input[index];
        if (mins[gene] == maxs[gene]) {
            // One bin for a gene with the same value in every cell (see fsbw_multi_metadata_kernel).
            for (int component = 0; component < 3; ++component) {
                output[(static_cast<int64_t>(gene) * n_time + t) * 3 + component] = 0;
            }
            continue;
        }
        for (int component = 0; component < 3; ++component) {
            const float origin = shifted_origin(
                mins[gene], stds[gene], kp, component);
            int raw = static_cast<int>(floorf((value - origin) / stds[gene]));
            if (tagged) {
                const int last = static_cast<int>(floorf(
                    (maxs[gene] - origin) / stds[gene]));
                raw += tag_coefficient(last, component);
            }
            output[(static_cast<int64_t>(gene) * n_time + t) * 3 + component] =
                raw - raw_minimum[gene];
        }
    }
}

__global__ void fsbw_interpolation_metadata_kernel(
    const float* __restrict__ stds,
    const float* __restrict__ mins,
    const float* __restrict__ maxs,
    int32_t* __restrict__ n_bins,
    int n_vars) {
    for (int gene = blockIdx.x * blockDim.x + threadIdx.x;
         gene < n_vars;
         gene += gridDim.x * blockDim.x) {
        n_bins[gene] = static_cast<int32_t>(ceilf(
            (maxs[gene] - mins[gene]) / stds[gene]));
    }
}

__global__ void fsbw_interpolation_values_kernel(
    const float* __restrict__ input,
    const float* __restrict__ stds,
    const float* __restrict__ mins,
    float* __restrict__ output,
    int n_vars,
    int64_t n_time) {
    const int64_t output_time = 2 * n_time - 1;
    const int64_t total = static_cast<int64_t>(n_vars) * output_time;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int gene = static_cast<int>(index / output_time);
        const int64_t position = index % output_time;
        const float* row = input + static_cast<int64_t>(gene) * n_time;
        if ((position & 1) == 0) {
            const int64_t t = position / 2;
            output[index] = (row[t] - mins[gene]) / stds[gene];
        } else {
            const int64_t t = position / 2;
            const float left = (row[t] - mins[gene]) / stds[gene];
            const float right = (row[t + 1] - mins[gene]) / stds[gene];
            output[index] = (left + right) / 2.0f;
        }
    }
}

__global__ void interpolation_sorted_ranks_kernel(
    const float* __restrict__ sorted,
    int32_t* __restrict__ ranks,
    int32_t* __restrict__ raw_spans,
    int n_vars,
    int64_t row_length) {
    const int gene = blockIdx.x;
    if (gene >= n_vars || threadIdx.x != 0) return;
    const int64_t offset = static_cast<int64_t>(gene) * row_length;
    int32_t rank = 0;
    ranks[offset] = 0;
    for (int64_t index = 1; index < row_length; ++index) {
        if (sorted[offset + index] != sorted[offset + index - 1]) ++rank;
        ranks[offset + index] = rank;
    }
    raw_spans[gene] = rank + 1;
}

__global__ void interpolation_dense_assign_kernel(
    const float* __restrict__ values,
    const float* __restrict__ sorted,
    const int32_t* __restrict__ ranks,
    int32_t* __restrict__ output,
    int n_vars,
    int64_t row_length) {
    const int64_t total = static_cast<int64_t>(n_vars) * row_length;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int gene = static_cast<int>(index / row_length);
        const int64_t offset = static_cast<int64_t>(gene) * row_length;
        const float value = values[index];
        int64_t left = 0;
        int64_t right = row_length;
        while (left < right) {
            const int64_t middle = (left + right) >> 1;
            if (sorted[offset + middle] < value) left = middle + 1;
            else right = middle;
        }
        output[index] = ranks[offset + left];
    }
}

// np.add.reduce of contiguous float32 values: blocks of at most 128 values
// use eight accumulators and longer ranges split at half their length,
// rounded down to a multiple of eight (NumPy pairwise summation).
__device__ float numpy_float_block_sum(const float* values, int64_t count) {
    if (count < 8) {
        float total = 0.0f;
        for (int64_t i = 0; i < count; ++i) total = __fadd_rn(total, values[i]);
        return total;
    }
    float lanes[8];
    for (int lane = 0; lane < 8; ++lane) lanes[lane] = values[lane];
    int64_t i = 8;
    for (; i < count - (count % 8); i += 8) {
        for (int lane = 0; lane < 8; ++lane) {
            lanes[lane] = __fadd_rn(lanes[lane], values[i + lane]);
        }
    }
    float total = __fadd_rn(
        __fadd_rn(__fadd_rn(lanes[0], lanes[1]), __fadd_rn(lanes[2], lanes[3])),
        __fadd_rn(__fadd_rn(lanes[4], lanes[5]), __fadd_rn(lanes[6], lanes[7])));
    for (; i < count; ++i) total = __fadd_rn(total, values[i]);
    return total;
}

__device__ float numpy_float_pairwise_sum(const float* values, int64_t count) {
    struct Range {
        int64_t offset;
        int64_t length;
        float left;
        int stage;
    };
    Range stack[64];
    int top = 0;
    stack[0] = {0, count, 0.0f, 0};
    float total = 0.0f;
    while (top >= 0) {
        Range& range = stack[top];
        if (range.length <= 128) {
            total = numpy_float_block_sum(values + range.offset, range.length);
            --top;
            continue;
        }
        int64_t half = range.length / 2;
        half -= half % 8;
        if (range.stage == 0) {
            range.stage = 1;
            stack[top + 1] = {range.offset, half, 0.0f, 0};
            ++top;
        } else if (range.stage == 1) {
            range.left = total;
            range.stage = 2;
            stack[top + 1] = {range.offset + half, range.length - half, 0.0f, 0};
            ++top;
        } else {
            total = __fadd_rn(range.left, total);
            --top;
        }
    }
    return total;
}

// np.mean of contiguous float32 values: the reduction starts from 0 and the
// division by the integer count runs in float64.
__device__ float numpy_float_mean(const float* values, int64_t count) {
    const float total = __fadd_rn(0.0f, numpy_float_pairwise_sum(values, count));
    return static_cast<float>(
        __ddiv_rn(static_cast<double>(total), static_cast<double>(count)));
}

// Native one-dimensional k-means implementation. Genes are independent, so
// one CUDA block owns one gene. A single lane deliberately performs the
// order-sensitive float32 accumulations. This preserves the established
// TENEX partitions and keeps every intermediate in native device memory.
__global__ void native_kmeans_kernel(
    const float* __restrict__ input,
    const int32_t* __restrict__ n_bins,
    float* __restrict__ centers,
    float* __restrict__ center_sums,
    int32_t* __restrict__ center_counts,
    float* __restrict__ closest,
    int32_t* __restrict__ labels,
    int n_vars,
    int64_t n_time,
    int maximum_bins) {
    const int gene = blockIdx.x;
    if (gene >= n_vars || threadIdx.x != 0) return;
    constexpr int kMaximumTrials = 32;
    __shared__ uint32_t random_state[tenex_mt19937::kDegree];

    const float* row = input + static_cast<int64_t>(gene) * n_time;
    float* row_centers = centers + static_cast<int64_t>(gene) * maximum_bins;
    float* row_sums = center_sums + static_cast<int64_t>(gene) * maximum_bins;
    int32_t* row_counts = center_counts +
        static_cast<int64_t>(gene) * maximum_bins;
    float* row_closest = closest + static_cast<int64_t>(gene) * n_time;
    int32_t* row_labels = labels + static_cast<int64_t>(gene) * n_time;
    const int clusters = n_bins[gene];

    // KMeans.fit centers each gene with X.mean(axis=0) of its contiguous
    // (n, 1) column, which NumPy sums pairwise. This differs from the
    // sequential reduction of the aligned matrix behind the FSBW statistics.
    // Centering affects float32 distance rounding even though it is
    // translation invariant in exact arithmetic.
    const float mean = numpy_float_mean(row, n_time);

    tenex_mt19937::seed_words(0U, random_state);
    int random_index = tenex_mt19937::kDegree;
    const double first_draw = mt19937_uniform(random_state, random_index);
    const int64_t first_index = min(
        static_cast<int64_t>(first_draw * n_time), n_time - 1);
    row_centers[0] = row[first_index] - mean;

    for (int64_t t = 0; t < n_time; ++t) {
        const double difference =
            static_cast<double>(row[t] - mean) -
            static_cast<double>(row_centers[0]);
        const float distance = static_cast<float>(difference * difference);
        row_closest[t] = distance;
    }
    float current_potential = openblas_ones_dot(row_closest, n_time);

    const int local_trials = min(
        kMaximumTrials, 2 + static_cast<int>(logf(static_cast<float>(clusters))));
    for (int cluster = 1; cluster < clusters; ++cluster) {
        int candidate_ids[kMaximumTrials];
        double random_values[kMaximumTrials];
        for (int trial = 0; trial < local_trials; ++trial) {
            random_values[trial] =
                mt19937_uniform(random_state, random_index) *
                static_cast<double>(current_potential);
            candidate_ids[trial] = -1;
        }
        float cumulative = 0.0f;
        for (int64_t t = 0; t < n_time; ++t) {
            cumulative += row_closest[t];
            for (int trial = 0; trial < local_trials; ++trial) {
                if (candidate_ids[trial] < 0 &&
                    static_cast<double>(cumulative) >= random_values[trial]) {
                    candidate_ids[trial] = static_cast<int>(t);
                }
            }
        }
        float best_potential = FLT_MAX;
        int best_candidate = candidate_ids[0] >= 0
            ? candidate_ids[0]
            : static_cast<int>(n_time - 1);
        for (int trial = 0; trial < local_trials; ++trial) {
            const int candidate_id = candidate_ids[trial] >= 0
                ? candidate_ids[trial]
                : static_cast<int>(n_time - 1);
            const float candidate = row[candidate_id] - mean;
            float potential = 0.0f;
            const int grouped_trials = (local_trials / 4) * 4;
            const bool four_lane_remainder =
                trial >= grouped_trials &&
                trial < grouped_trials + min(2, local_trials - grouped_trials);
            const int64_t vectorized = n_time & ~static_cast<int64_t>(3);
            for (int64_t panel = 0; panel < vectorized; panel += 4096) {
                const int64_t end = min(panel + 4096, vectorized);
                float lanes[8] = {0.0f, 0.0f, 0.0f, 0.0f,
                                  0.0f, 0.0f, 0.0f, 0.0f};
                for (int64_t t = panel; t < end; ++t) {
                    const double difference =
                        static_cast<double>(row[t] - mean) -
                        static_cast<double>(candidate);
                    const float distance = static_cast<float>(difference * difference);
                    const int lane_mask = four_lane_remainder ? 3 : 7;
                    lanes[(t - panel) & lane_mask] +=
                        fminf(row_closest[t], distance);
                }
                potential += four_lane_remainder
                    ? openblas_four_lane_total(lanes)
                    : openblas_lane_total(lanes);
            }
            float tail = 0.0f;
            for (int64_t t = vectorized; t < n_time; ++t) {
                const double difference =
                    static_cast<double>(row[t] - mean) -
                    static_cast<double>(candidate);
                const float distance = static_cast<float>(difference * difference);
                tail += fminf(row_closest[t], distance);
            }
            potential += tail;
            if (potential < best_potential) {
                best_potential = potential;
                best_candidate = candidate_id;
            }
        }
        row_centers[cluster] = row[best_candidate] - mean;
        current_potential = best_potential;
        for (int64_t t = 0; t < n_time; ++t) {
            const double difference =
                static_cast<double>(row[t] - mean) -
                static_cast<double>(row_centers[cluster]);
            const float distance = static_cast<float>(difference * difference);
            row_closest[t] = fminf(row_closest[t], distance);
        }
    }

    // If k-means++ selected every distinct input value, the established
    // Lloyd path retains the first initialized label for each value and
    // leaves later duplicate centers empty. Assign those labels directly.
    // This also avoids architecture-dependent argpartition tie ordering in
    // the empty-cluster relocation step.
    bool initialization_covers_input = true;
    for (int64_t t = 0; t < n_time; ++t) {
        const float value = row[t] - mean;
        int label = -1;
        for (int cluster = 0; cluster < clusters; ++cluster) {
            if (value == row_centers[cluster]) {
                label = cluster;
                break;
            }
        }
        row_labels[t] = label;
        initialization_covers_input =
            initialization_covers_input && label >= 0;
    }
    if (initialization_covers_input) return;

    // KMeans.fit sets tol * np.var(X, axis=0) on the uncentered column:
    // np.var subtracts the same NumPy mean, squares in float32 and averages
    // the squares with another NumPy mean. The distances are recomputed in
    // the first Lloyd iteration, so their buffer holds the squares here.
    for (int64_t t = 0; t < n_time; ++t) {
        const float deviation = __fsub_rn(row[t], mean);
        row_closest[t] = __fmul_rn(deviation, deviation);
    }
    const float tolerance =
        __fmul_rn(numpy_float_mean(row_closest, n_time), 1.0e-4f);

    for (int iteration = 0; iteration < 300; ++iteration) {
        for (int cluster = 0; cluster < clusters; ++cluster) {
            row_sums[cluster] = 0.0f;
            row_counts[cluster] = 0;
        }
        bool labels_changed = iteration == 0;
        for (int64_t t = 0; t < n_time; ++t) {
            const float value = row[t] - mean;
            int best = 0;
            float best_distance = row_centers[0] * row_centers[0] -
                (2.0f * value) * row_centers[0];
            for (int cluster = 1; cluster < clusters; ++cluster) {
                const float distance = row_centers[cluster] * row_centers[cluster] -
                    (2.0f * value) * row_centers[cluster];
                if (distance < best_distance) {
                    best_distance = distance;
                    best = cluster;
                }
            }
            if (iteration > 0 && row_labels[t] != best) labels_changed = true;
            row_labels[t] = best;
        }

        // lloyd_iter_chunked_dense accumulates 256-sample chunks in thread
        // local buffers before reducing those buffers, so its float32 centers
        // follow its thread count. One thread sums every cluster in sample
        // order, as kmeans_row of kmeans_cpu.h does on the CPU, so the
        // centers depend on no thread count.
        const int chunks = static_cast<int>((n_time + 255) / 256);
        const int workers = 1;
        for (int cluster = 0; cluster < clusters; ++cluster) {
            float total_sum = 0.0f;
            int total_count = 0;
            for (int worker = 0; worker < workers; ++worker) {
                float local_sum = 0.0f;
                int local_count = 0;
                for (int chunk = worker; chunk < chunks; chunk += workers) {
                    const int64_t begin = static_cast<int64_t>(chunk) * 256;
                    const int64_t end = min(begin + 256, n_time);
                    for (int64_t t = begin; t < end; ++t) {
                        if (row_labels[t] == cluster) {
                            local_sum += row[t] - mean;
                            ++local_count;
                        }
                    }
                }
                total_sum += local_sum;
                total_count += local_count;
            }
            row_sums[cluster] = total_sum;
            row_counts[cluster] = total_count;
        }

        bool any_nonzero_distance = false;
        for (int64_t t = 0; t < n_time; ++t) {
            const float difference =
                (row[t] - mean) - row_centers[row_labels[t]];
            const float distance = difference * difference;
            row_closest[t] = distance;
            any_nonzero_distance = any_nonzero_distance || distance > 0.0f;
        }
        if (any_nonzero_distance) {
            for (int empty = 0; empty < clusters; ++empty) {
                if (row_counts[empty] != 0) continue;
                int64_t farthest = 0;
                float farthest_distance = -1.0f;
                for (int64_t t = 0; t < n_time; ++t) {
                    if (row_closest[t] > farthest_distance) {
                        farthest_distance = row_closest[t];
                        farthest = t;
                    }
                }
                const int old = row_labels[farthest];
                const float value = row[farthest] - mean;
                row_sums[old] -= value;
                --row_counts[old];
                row_sums[empty] = value;
                row_counts[empty] = 1;
                row_closest[farthest] = -1.0f;
            }
        }

        // _average_centers scales each sum by alpha = 1.0 / weight, which is
        // evaluated in float64 and stored as float32, in cluster order. An
        // empty cluster copies the cluster of largest weight, which still
        // holds its sum when its index is larger. _center_shift stores the
        // float32 square root of each squared shift, and the Lloyd loop sums
        // the squares of those shifts with np.sum.
        int largest = 0;
        for (int cluster = 1; cluster < clusters; ++cluster) {
            if (row_counts[cluster] > row_counts[largest]) largest = cluster;
        }
        for (int cluster = 0; cluster < clusters; ++cluster) {
            const float old_center = row_centers[cluster];
            float center = row_sums[cluster];
            if (row_counts[cluster] > 0) {
                const float alpha = static_cast<float>(__ddiv_rn(
                    1.0, static_cast<double>(row_counts[cluster])));
                center = __fmul_rn(center, alpha);
            } else {
                center = largest < cluster ? row_centers[largest] : row_sums[largest];
            }
            row_centers[cluster] = center;
            const float shift = __fsub_rn(center, old_center);
            const float length = static_cast<float>(sqrt(
                static_cast<double>(__fmul_rn(shift, shift))));
            row_closest[cluster] = __fmul_rn(length, length);
        }
        const float center_shift_total =
            __fadd_rn(0.0f, numpy_float_pairwise_sum(row_closest, clusters));
        if ((iteration > 0 && !labels_changed) ||
            center_shift_total <= tolerance) break;
    }

    // Preserve the established final assignment when convergence was based on
    // center movement rather than an already stable label vector.
    for (int64_t t = 0; t < n_time; ++t) {
        const float value = row[t] - mean;
        int best = 0;
        float best_distance = row_centers[0] * row_centers[0] -
            (2.0f * value) * row_centers[0];
        for (int cluster = 1; cluster < clusters; ++cluster) {
            const float distance = row_centers[cluster] * row_centers[cluster] -
                (2.0f * value) * row_centers[cluster];
            if (distance < best_distance) {
                best_distance = distance;
                best = cluster;
            }
        }
        row_labels[t] = best;
    }
}

template <typename BinT>
__global__ void mark_occupancy_kernel(
    const BinT* __restrict__ raw_bins,
    int32_t* __restrict__ mapping,
    int64_t total,
    int64_t row_length,
    int max_span) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int gene = static_cast<int>(index / row_length);
        // the same flag from every writer: a plain store after a read (see fsbw_l_mark_kernel)
        int32_t* flag = &mapping[static_cast<int64_t>(gene) * max_span + raw_bins[index]];
        if (*flag == 0) *flag = 1;
    }
}

__global__ void prefix_occupancy_kernel(
    int32_t* __restrict__ mapping,
    int32_t* __restrict__ n_per_var,
    int n_vars,
    int max_span) {
    const int gene = blockIdx.x;
    if (gene >= n_vars || threadIdx.x != 0) return;
    int32_t rank = 0;
    int32_t* row = mapping + static_cast<int64_t>(gene) * max_span;
    for (int raw = 0; raw < max_span; ++raw) {
        if (row[raw] != 0) row[raw] = rank++;
    }
    n_per_var[gene] = rank;
}

template <typename BinT>
__global__ void apply_dense_mapping_kernel(
    BinT* __restrict__ bins,
    const int32_t* __restrict__ mapping,
    int64_t total,
    int64_t row_length,
    int max_span) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int gene = static_cast<int>(index / row_length);
        bins[index] = static_cast<BinT>(
            mapping[static_cast<int64_t>(gene) * max_span + bins[index]]);
    }
}

template <typename BinT>
__global__ void coarsen_kernel(
    BinT* __restrict__ bins,
    const int32_t* __restrict__ n_per_var,
    int64_t total,
    int64_t row_length,
    int maximum) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int gene = static_cast<int>(index / row_length);
        const int count = n_per_var[gene];
        if (count > maximum) {
            bins[index] = static_cast<BinT>(
                static_cast<int>(bins[index]) * maximum / count);
        }
    }
}

__global__ void update_bin_counts_kernel(
    int32_t* __restrict__ n_per_var,
    int n_vars,
    int maximum) {
    for (int gene = blockIdx.x * blockDim.x + threadIdx.x;
         gene < n_vars;
         gene += gridDim.x * blockDim.x) {
        if (n_per_var[gene] > maximum) n_per_var[gene] = maximum;
    }
}

template <typename BinT>
__global__ void compact_bins_kernel(
    const BinT* __restrict__ input,
    uint8_t* __restrict__ output,
    int64_t count) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        output[index] = static_cast<uint8_t>(input[index]);
    }
}

__global__ void widen_bins_kernel(
    const uint8_t* __restrict__ input,
    uint16_t* __restrict__ output,
    int64_t count) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        output[index] = static_cast<uint16_t>(input[index]);
    }
}

// Dense bins of `count` elements into a wider type.
template <typename From, typename To>
__global__ void widen_dense_kernel(
    const From* __restrict__ input,
    To* __restrict__ output,
    int64_t count) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        output[index] = static_cast<To>(input[index]);
    }
}

__global__ void narrow_bins_kernel(
    const int32_t* __restrict__ input,
    uint16_t* __restrict__ output,
    int64_t count) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        output[index] = static_cast<uint16_t>(input[index]);
    }
}

__global__ void expand_u16_bins_kernel(
    const uint16_t* __restrict__ input,
    int32_t* __restrict__ output,
    int64_t count) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        output[index] = static_cast<int32_t>(input[index]);
    }
}

__device__ __forceinline__ void pair_to_variables(
    int64_t pair_id,
    int n_vars,
    const int32_t* source_ids,
    int n_sources,
    int& source,
    int& target) {
    const int nm1 = n_vars - 1;
    if (n_sources == 0) {
        target = static_cast<int>(pair_id / nm1);
        source = static_cast<int>(pair_id % nm1);
        if (source >= target) ++source;
    } else {
        const int source_slot = static_cast<int>(pair_id / nm1);
        source = source_ids[source_slot];
        target = static_cast<int>(pair_id % nm1);
        if (target >= source) ++target;
    }
}

template <typename Bin, bool Shifted = false>
__global__ void full_smem_te_kernel(
    const Bin* __restrict__ bins,
    const int32_t* __restrict__ source_ids,
    const int64_t* __restrict__ pair_ids,
    float* __restrict__ output,
    int n_vars,
    int64_t n_time,
    int n_components,
    int tau,
    int n_sources,
    int global_bins,
    int64_t pair_offset,
    int64_t n_pairs_local,
    int source_offset = 0,
    const Bin* __restrict__ shifted_sources = nullptr) {
    // Shifted (the surrogate test only): the source of a pair is read from row source of shifted_sources (the shifted
    // sources of a surrogate, n rows beside the n observed rows of bins). The instantiation of compute() (Shifted =
    // false) does not read source_offset or shifted_sources.
    const int64_t local_pair = blockIdx.x;
    if (local_pair >= n_pairs_local) return;
    const int64_t pair_id = pair_ids == nullptr
        ? pair_offset + local_pair
        : pair_ids[local_pair];
    int source = 0;
    int target = 0;
    pair_to_variables(
        pair_id, n_vars, source_ids, n_sources, source, target);

    const int b2 = global_bins * global_bins;
    const int b3 = b2 * global_bins;
    const int warps = blockDim.x / 32;
    const int64_t effective_time = n_time - tau;
    const int64_t effective = effective_time * n_components;
    const int64_t row_length = n_time * n_components;

    extern __shared__ unsigned char storage[];
    int32_t* count3 = reinterpret_cast<int32_t*>(storage);
    float* count2a = reinterpret_cast<float*>(count3 + b3);
    float* count2b = count2a + b2;
    float* count1 = count2b + b2;
    float* warp_buffer = count1 + global_bins;

    for (int index = threadIdx.x; index < b3; index += blockDim.x) {
        count3[index] = 0;
    }
    __syncthreads();

    const Bin* target_row =
        bins + static_cast<int64_t>(target) * row_length;
    const Bin* source_row = (Shifted ? shifted_sources : bins) + static_cast<int64_t>(source) * row_length;
    if (n_components == 1) {
        for (int64_t t = threadIdx.x; t < effective_time; t += blockDim.x) {
            const int future = __ldg(&target_row[t + tau]);
            const int past = __ldg(&target_row[t]);
            const int other = __ldg(&source_row[t]);
            atomicAdd(
                &count3[future * b2 + past * global_bins + other], 1);
        }
    } else {
        for (int64_t observation = threadIdx.x;
             observation < effective;
             observation += blockDim.x) {
            const int64_t t = observation / n_components;
            const int component = static_cast<int>(observation % n_components);
            const int64_t present = t * n_components + component;
            const int64_t future_index =
                (t + tau) * n_components + component;
            const int future = __ldg(&target_row[future_index]);
            const int past = __ldg(&target_row[present]);
            const int other = __ldg(&source_row[present]);
            atomicAdd(
                &count3[future * b2 + past * global_bins + other], 1);
        }
    }
    __syncthreads();

    for (int past = threadIdx.x; past < global_bins; past += blockDim.x) {
        int value = 0;
        for (int future = 0; future < global_bins; ++future) {
            for (int other = 0; other < global_bins; ++other) {
                value += count3[future * b2 + past * global_bins + other];
            }
        }
        count1[past] = static_cast<float>(value);
    }
    for (int index = threadIdx.x; index < b2; index += blockDim.x) {
        const int future = index / global_bins;
        const int past = index % global_bins;
        int value = 0;
        for (int other = 0; other < global_bins; ++other) {
            value += count3[future * b2 + past * global_bins + other];
        }
        count2a[index] = static_cast<float>(value);
    }
    for (int index = threadIdx.x; index < b2; index += blockDim.x) {
        const int past = index / global_bins;
        const int other = index % global_bins;
        int value = 0;
        for (int future = 0; future < global_bins; ++future) {
            value += count3[future * b2 + past * global_bins + other];
        }
        count2b[index] = static_cast<float>(value);
    }
    __syncthreads();

    float te = 0.0f;
    for (int index = threadIdx.x; index < b3; index += blockDim.x) {
        const int future = index / b2;
        const int past = (index % b2) / global_bins;
        const int other = index % global_bins;
        const float c3 = static_cast<float>(count3[index]);
        const float denominator = count2a[future * global_bins + past] *
            count2b[past * global_bins + other];
        if (c3 > 0.0f && denominator > 0.0f) {
            const float ratio = __fdividef(c3 * count1[past], denominator);
            te = fmaf(c3, __log2f(ratio), te);
        }
    }
    te = warp_sum(te);
    if ((threadIdx.x & 31) == 0) warp_buffer[threadIdx.x >> 5] = te;
    __syncthreads();
    te = threadIdx.x < warps ? warp_buffer[threadIdx.x] : 0.0f;
    if (threadIdx.x < 32) te = warp_sum(te);
    if (threadIdx.x == 0) {
        // A plug-in TE is not negative: a value below 0 is float rounding and is stored as 0.
        const float te_value = __fdividef(te, static_cast<float>(effective));
        output[pair_id] = te_value > 0.0f ? te_value : 0.0f;
    }
}

template <typename Bin, bool Shifted = false>
__global__ void adaptive_te_kernel(
    const Bin* __restrict__ bins,
    const int32_t* __restrict__ n_per_var,
    const int32_t* __restrict__ source_ids,
    const int64_t* __restrict__ pair_ids,
    float* __restrict__ output,
    int n_vars,
    int64_t n_time,
    int n_components,
    int tau,
    int n_sources,
    int64_t pair_offset,
    int64_t n_pairs_local,
    int source_offset = 0,
    const Bin* __restrict__ shifted_sources = nullptr) {
    // source_offset, shifted_sources: as in full_smem_te_kernel.
    const int64_t local_pair = blockIdx.x;
    if (local_pair >= n_pairs_local) return;
    const int64_t pair_id = pair_ids == nullptr
        ? pair_offset + local_pair
        : pair_ids[local_pair];
    int source = 0;
    int target = 0;
    pair_to_variables(
        pair_id, n_vars, source_ids, n_sources, source, target);

    const int b_t = n_per_var[target];
    const int b_s = n_per_var[source];
    const int b_t2 = b_t * b_t;
    const int b_t2s = b_t2 * b_s;
    const int b_ts = b_t * b_s;
    const int warps = blockDim.x / 32;
    const int64_t effective_time = n_time - tau;
    const int64_t effective = effective_time * n_components;
    const int64_t row_length = n_time * n_components;

    extern __shared__ unsigned char storage[];
    int32_t* count3 = reinterpret_cast<int32_t*>(storage);
    float* count2a = reinterpret_cast<float*>(count3 + b_t2s);
    float* count2b = count2a + b_t2;
    float* count1 = count2b + b_ts;
    float* warp_buffer = count1 + b_t;

    for (int index = threadIdx.x; index < b_t2s; index += blockDim.x) count3[index] = 0;
    __syncthreads();

    const Bin* target_row = bins + static_cast<int64_t>(target) * row_length;
    const Bin* source_row = (Shifted ? shifted_sources : bins) + static_cast<int64_t>(source) * row_length;
    if (n_components == 1) {
        for (int64_t t = threadIdx.x; t < effective_time; t += blockDim.x) {
            const int future = __ldg(&target_row[t + tau]);
            const int past = __ldg(&target_row[t]);
            const int other = __ldg(&source_row[t]);
            atomicAdd(&count3[(future * b_t + past) * b_s + other], 1);
        }
    } else {
        for (int64_t observation = threadIdx.x;
             observation < effective;
             observation += blockDim.x) {
            const int64_t t = observation / n_components;
            const int component = static_cast<int>(observation % n_components);
            const int64_t present = t * n_components + component;
            const int64_t future_index = (t + tau) * n_components + component;
            const int future = target_row[future_index];
            const int past = target_row[present];
            const int other = source_row[present];
            atomicAdd(&count3[(future * b_t + past) * b_s + other], 1);
        }
    }
    __syncthreads();

    for (int past = threadIdx.x; past < b_t; past += blockDim.x) {
        int value = 0;
        for (int future = 0; future < b_t; ++future) {
            for (int other = 0; other < b_s; ++other) {
                value += count3[(future * b_t + past) * b_s + other];
            }
        }
        count1[past] = static_cast<float>(value);
    }
    for (int index = threadIdx.x; index < b_t2; index += blockDim.x) {
        const int future = index / b_t;
        const int past = index % b_t;
        int value = 0;
        for (int other = 0; other < b_s; ++other) {
            value += count3[(future * b_t + past) * b_s + other];
        }
        count2a[index] = static_cast<float>(value);
    }
    for (int index = threadIdx.x; index < b_ts; index += blockDim.x) {
        const int past = index / b_s;
        const int other = index % b_s;
        int value = 0;
        for (int future = 0; future < b_t; ++future) {
            value += count3[(future * b_t + past) * b_s + other];
        }
        count2b[index] = static_cast<float>(value);
    }
    __syncthreads();

    float te = 0.0f;
    for (int index = threadIdx.x; index < b_t2s; index += blockDim.x) {
        const int future = index / b_ts;
        const int remainder = index % b_ts;
        const int past = remainder / b_s;
        const int other = remainder % b_s;
        const float c3 = static_cast<float>(count3[index]);
        const float denominator = count2a[future * b_t + past] *
            count2b[past * b_s + other];
        if (c3 > 0.0f && denominator > 0.0f) {
            const float ratio = __fdividef(c3 * count1[past], denominator);
            te = fmaf(c3, __log2f(ratio), te);
        }
    }
    te = warp_sum(te);
    if ((threadIdx.x & 31) == 0) warp_buffer[threadIdx.x >> 5] = te;
    __syncthreads();
    te = threadIdx.x < warps ? warp_buffer[threadIdx.x] : 0.0f;
    if (threadIdx.x < 32) te = warp_sum(te);
    if (threadIdx.x == 0) {
        // A plug-in TE is not negative: a value below 0 is float rounding and is stored as 0.
        const float te_value = __fdividef(te, static_cast<float>(effective));
        output[pair_id] = te_value > 0.0f ? te_value : 0.0f;
    }
}

// Exact fallback for pairs whose complete histogram does not fit in one
// thread block's shared memory. Every intermediate remains device-resident;
// the C++ orchestrator only supplies compact pair IDs and prefix offsets.
// The arithmetic is that of adaptive_te_kernel (and, with FullOrder, of full_smem_te_kernel over the global_bins^3
// layout) for the same block size, so it also runs the pairs of the shared-memory kernels on a GPU whose shared
// memory is below kOrderSharedBytes. Without pair ids the pairs are pair_offset + local; without offsets every pair
// takes uniform_count3 / uniform_marginals elements of the workspaces.
template <typename Bin, bool FullOrder = false, bool Shifted = false>
__global__ __launch_bounds__(kMaximumBlock, 1) void exact_gmem_te_kernel(
    const Bin* __restrict__ bins,
    const int32_t* __restrict__ n_per_var,
    const int32_t* __restrict__ source_ids,
    const int64_t* __restrict__ pair_ids,
    const int64_t* __restrict__ count3_offsets,
    const int64_t* __restrict__ marginal_offsets,
    int32_t* __restrict__ count3_workspace,
    float* __restrict__ marginal_workspace,
    float* __restrict__ output,
    int n_vars,
    int64_t n_time,
    int n_components,
    int tau,
    int n_sources,
    int64_t n_pairs_local,
    int global_bins = 0,
    int64_t pair_offset = 0,
    int64_t uniform_count3 = 0,
    int64_t uniform_marginals = 0,
    int source_offset = 0,
    const Bin* __restrict__ shifted_sources = nullptr) {
    // source_offset, shifted_sources: as in full_smem_te_kernel.
    const int64_t local_pair = blockIdx.x;
    if (local_pair >= n_pairs_local) return;
    const int64_t pair_id = pair_ids != nullptr ? pair_ids[local_pair] : pair_offset + local_pair;
    int source = 0;
    int target = 0;
    pair_to_variables(pair_id, n_vars, source_ids, n_sources, source, target);

    const int b_t = FullOrder ? global_bins : n_per_var[target];
    const int b_s = FullOrder ? global_bins : n_per_var[source];
    const int64_t b_t2 = static_cast<int64_t>(b_t) * b_t;
    const int64_t b_ts = static_cast<int64_t>(b_t) * b_s;
    const int64_t b_t2s = b_t2 * b_s;
    const int64_t effective = (n_time - tau) * n_components;
    const int64_t row_length = n_time * n_components;

    int32_t* count3 = count3_workspace +
        (count3_offsets != nullptr ? count3_offsets[local_pair] : local_pair * uniform_count3);
    float* count2a = marginal_workspace +
        (marginal_offsets != nullptr ? marginal_offsets[local_pair] : local_pair * uniform_marginals);
    float* count2b = count2a + b_t2;
    float* count1 = count2b + b_ts;

    const Bin* target_row = bins + static_cast<int64_t>(target) * row_length;
    const Bin* source_row = (Shifted ? shifted_sources : bins) + static_cast<int64_t>(source) * row_length;
    if (n_components == 1) {
        for (int64_t t = threadIdx.x; t < n_time - tau; t += blockDim.x) {
            const int future = __ldg(&target_row[t + tau]);
            const int past = __ldg(&target_row[t]);
            const int other = __ldg(&source_row[t]);
            atomicAdd(
                &count3[(static_cast<int64_t>(future) * b_t + past) * b_s + other],
                1);
        }
    } else {
        for (int64_t observation = threadIdx.x;
             observation < effective;
             observation += blockDim.x) {
            const int64_t t = observation / n_components;
            const int component = static_cast<int>(observation % n_components);
            const int64_t present = t * n_components + component;
            const int64_t future_index = (t + tau) * n_components + component;
            const int future = target_row[future_index];
            const int past = target_row[present];
            const int other = source_row[present];
            atomicAdd(
                &count3[(static_cast<int64_t>(future) * b_t + past) * b_s + other],
                1);
        }
    }
    __syncthreads();

    for (int past = threadIdx.x; past < b_t; past += blockDim.x) {
        int value = 0;
        for (int future = 0; future < b_t; ++future) {
            for (int other = 0; other < b_s; ++other) {
                value += count3[(static_cast<int64_t>(future) * b_t + past) * b_s + other];
            }
        }
        count1[past] = static_cast<float>(value);
    }
    for (int64_t index = threadIdx.x; index < b_t2; index += blockDim.x) {
        const int future = static_cast<int>(index / b_t);
        const int past = static_cast<int>(index % b_t);
        int value = 0;
        for (int other = 0; other < b_s; ++other) {
            value += count3[(static_cast<int64_t>(future) * b_t + past) * b_s + other];
        }
        count2a[index] = static_cast<float>(value);
    }
    for (int64_t index = threadIdx.x; index < b_ts; index += blockDim.x) {
        const int past = static_cast<int>(index / b_s);
        const int other = static_cast<int>(index % b_s);
        int value = 0;
        for (int future = 0; future < b_t; ++future) {
            value += count3[(static_cast<int64_t>(future) * b_t + past) * b_s + other];
        }
        count2b[index] = static_cast<float>(value);
    }
    __syncthreads();

    float te = 0.0f;
    for (int64_t index = threadIdx.x; index < b_t2s; index += blockDim.x) {
        const int future = static_cast<int>(index / b_ts);
        const int64_t remainder = index % b_ts;
        const int past = static_cast<int>(remainder / b_s);
        const int other = static_cast<int>(remainder % b_s);
        const float c3 = static_cast<float>(count3[index]);
        const float denominator = count2a[static_cast<int64_t>(future) * b_t + past] *
            count2b[static_cast<int64_t>(past) * b_s + other];
        if (c3 > 0.0f && denominator > 0.0f) {
            const float ratio = __fdividef(c3 * count1[past], denominator);
            te = fmaf(c3, __log2f(ratio), te);
        }
    }
    te = warp_sum(te);
    __shared__ float warp_buffer[kMaximumBlock / 32];
    if ((threadIdx.x & 31) == 0) warp_buffer[threadIdx.x >> 5] = te;
    __syncthreads();
    te = threadIdx.x < blockDim.x / 32 ? warp_buffer[threadIdx.x] : 0.0f;
    if (threadIdx.x < 32) te = warp_sum(te);
    if (threadIdx.x == 0) {
        // A plug-in TE is not negative: a value below 0 is float rounding and is stored as 0.
        const float te_value = __fdividef(te, static_cast<float>(effective));
        output[pair_id] = te_value > 0.0f ? te_value : 0.0f;
    }
}

// The pair values from an n x n TE matrix: the inverse of assemble_te_kernel.
__global__ void gather_pair_te_kernel(
    const float* __restrict__ matrix,
    float* __restrict__ pairs,
    const int32_t* __restrict__ source_ids,
    int n_vars,
    int n_sources,
    int64_t n_pairs) {
    for (int64_t pair_id = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pair_id < n_pairs;
         pair_id += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int source = 0;
        int target = 0;
        pair_to_variables(pair_id, n_vars, source_ids, n_sources, source, target);
        pairs[pair_id] = matrix[static_cast<int64_t>(source) * n_vars + target];
    }
}

// The TE of a pair whose source or target has one bin is exactly 0 (its transition counts factorize), while the
// float arithmetic of the TE kernels can leave rounding noise there. Sets output[pair - output_offset] = 0 for
// such pairs among the pairs first_pair .. first_pair + count - 1 with a target in [target_begin, target_end).
__global__ void clear_one_bin_pairs_kernel(
    const int32_t* __restrict__ n_per_var,
    const int32_t* __restrict__ source_ids,
    float* __restrict__ output,
    int n_vars,
    int n_sources,
    int64_t first_pair,
    int64_t count,
    int64_t output_offset,
    int target_begin,
    int target_end) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t pair_id = first_pair + index;
        int source = 0;
        int target = 0;
        pair_to_variables(pair_id, n_vars, source_ids, n_sources, source, target);
        if (target < target_begin || target >= target_end) continue;
        if (n_per_var[source] <= 1 || n_per_var[target] <= 1) output[pair_id - output_offset] = 0.0f;
    }
}

__global__ void assemble_te_kernel(
    const float* __restrict__ pairs,
    float* __restrict__ matrix,
    const int32_t* __restrict__ source_ids,
    int n_vars,
    int n_sources,
    int64_t n_pairs) {
    for (int64_t pair_id = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pair_id < n_pairs;
         pair_id += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int source = 0;
        int target = 0;
        pair_to_variables(pair_id, n_vars, source_ids, n_sources, source, target);
        matrix[static_cast<int64_t>(source) * n_vars + target] = pairs[pair_id];
    }
}

// The 64-bit key of surrogate k (k = 0, 1, ...) of a test with seed u: output k + 1 of a SplitMix64 stream
// started at u (tenex.inference.surrogate_testing._surrogate_key).
uint64_t surrogate_key(uint64_t seed, uint64_t surrogate) {
    uint64_t z = seed + (surrogate + 1) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// The source offsets of a shift of a series of n_time points, as _shift_offset_range: for the circular shift the
// rotations [lo, hi] = [g, T - g] with the guard g = max(1, ceil(T / 10)) in integers (1 to T - 1 for very short
// series); for the mirrored window (mirror) the windows of the mirrored series [x, reversed(x)] at the offsets
// [max(1, ceil(0.1 T)), max(lo, min(2 T - 1, floor(1.9 T)))] in double arithmetic, as NumPy computes them.
void shift_offset_range(int64_t n_time, bool mirror, int64_t& lower, int64_t& upper) {
    if (mirror) {
        const double t = static_cast<double>(n_time);
        lower = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(0.1 * t)));
        upper = std::max<int64_t>(lower, std::min<int64_t>(2 * n_time - 1, static_cast<int64_t>(std::floor(1.9 * t))));
        return;
    }
    const int64_t guard = (n_time + 9) / 10;
    lower = guard > 1 ? guard : 1;
    upper = n_time - lower;
    if (upper < lower) {
        lower = 1;
        upper = n_time - 1 > 1 ? n_time - 1 : 1;
    }
}

// The default shift of the pooled test of one series (Options::mirror_auto): the mirrored window when the series is
// long for its bins, n_time >= kMirrorTimePerBin * bin_max for the series length n_time (the columns of the bins)
// and the largest number of bins of a variable bin_max, else the circular shift
// (tenex.inference.surrogate_testing.default_shuffle; integers, the same choice on every route).
constexpr int64_t kMirrorTimePerBin = 250;

bool default_mirror(int64_t n_time, int bin_max) {
    return n_time >= kMirrorTimePerBin * static_cast<int64_t>(bin_max);
}

// The surrogates of the test: n_surrogates, or the R = hi - lo + 1 offsets when n_surrogates >= R (the exact
// test over every offset once), as _surrogates_used.
int shift_surrogates_used(int n_surrogates, int64_t n_time, bool mirror) {
    int64_t lower = 0;
    int64_t upper = 0;
    shift_offset_range(n_time, mirror, lower, upper);
    return static_cast<int>(std::min<int64_t>(n_surrogates, upper - lower + 1));
}

// An unbiased draw in [0, range) from the SplitMix64 stream started at `key` (Lemire): the next output x (output
// counter + 1, surrogate_key(key, counter)), the high 64 bits of x * range, and a new output while the low 64 bits
// are below 2^64 mod range. As _bounded_draws.
uint64_t stream_bounded(uint64_t key, uint64_t& counter, uint64_t range) {
    tnx_uint128 product = static_cast<tnx_uint128>(surrogate_key(key, counter++)) * range;
    uint64_t low = static_cast<uint64_t>(product);
    if (low < range) {
        const uint64_t threshold = (0 - range) % range;
        while (low < threshold) {
            product = static_cast<tnx_uint128>(surrogate_key(key, counter++)) * range;
            low = static_cast<uint64_t>(product);
        }
    }
    return static_cast<uint64_t>(product >> 64);
}

// The offsets of the sources (rotations, or windows of the mirrored series with mirror) for the surrogates
// [0, n_surrogates) (n_surrogates from shift_surrogates_used), drawn on the host and copied to `offsets` (surrogate s
// of variable v at s * n_vars + v). They are those of the established path (_shift_offsets): the offsets of a variable over the
// surrogates are distinct, lo plus the first n_surrogates values of a Fisher-Yates permutation of R = hi - lo + 1
// values whose step i swaps i and i + (a draw in [0, R - i)) from the SplitMix64 stream of the key of the variable
// (surrogate_key(seed, v)); with n_surrogates = R surrogate s takes the rotation lo + s for every variable (no
// draw). One seed gives the same offsets on every device. Step i fixes position i and later steps never touch it,
// so the first n_surrogates steps give the first n_surrogates values: the swaps are kept in a map of the displaced
// positions, O(n_surrogates) for each variable.
// The symmetric guard of the pooled null of a shift of one series (tenex.inference.surrogate_testing._SymmetricGuard):
// on the circle of the offsets (period T, or 2 T for the mirror) every surrogate lies at least g = min(lo, period - hi)
// from the observed alignment, and surrogate k of a pair is standardized with the alignments at g or more from its own
// offset. For variable v (row v * S): order[r] the surrogate at sorted position r of its offsets, and for surrogate k
// start[k] the sorted position of the first offset of its window W_k (the offsets within less than g of its own on the
// circle, in the order of the offsets) and length[k] = |W_k|. The windows are those of torch.searchsorted on the sorted
// offsets shifted by -period, 0 and +period: the first offset above s - g and the first at s + g or above.
struct GuardTables {
    DeviceBuffer<int32_t> order;
    DeviceBuffer<int32_t> start;
    DeviceBuffer<int32_t> length;
};

void guard_distance(int64_t n_time, bool mirror, int64_t& period, int64_t& distance) {
    int64_t lower = 0;
    int64_t upper = 0;
    shift_offset_range(n_time, mirror, lower, upper);
    period = mirror ? 2 * n_time : n_time;
    distance = std::max<int64_t>(1, std::min<int64_t>(lower, period - upper));
}

void build_guard_tables(const std::vector<int32_t>& host, int n_vars, int n_surrogates, int64_t period,
                        int64_t distance, GuardTables& tables, cudaStream_t stream) {
    const int S = n_surrogates;
    std::vector<int32_t> order(static_cast<size_t>(n_vars) * S), start(order.size()), length(order.size());
    std::vector<int64_t> sorted(static_cast<size_t>(S)), ext(static_cast<size_t>(3) * S);
    std::vector<int32_t> index(static_cast<size_t>(S)), rank(static_cast<size_t>(S));
    for (int v = 0; v < n_vars; ++v) {
        for (int k = 0; k < S; ++k) index[k] = k;
        const auto offset_of = [&](int k) { return static_cast<int64_t>(host[static_cast<size_t>(k) * n_vars + v]); };
        std::stable_sort(index.begin(), index.end(), [&](int a, int b) { return offset_of(a) < offset_of(b); });
        for (int r = 0; r < S; ++r) {
            sorted[r] = offset_of(index[r]);
            rank[index[r]] = r;
            order[static_cast<size_t>(v) * S + r] = index[r];
        }
        for (int r = 0; r < S; ++r) {
            ext[r] = sorted[r] - period;
            ext[S + r] = sorted[r];
            ext[2 * S + r] = sorted[r] + period;
        }
        for (int k = 0; k < S; ++k) {
            const int64_t s_k = offset_of(k);
            const int64_t first = std::upper_bound(ext.begin(), ext.end(), s_k - distance) - ext.begin();
            const int64_t end = std::lower_bound(ext.begin(), ext.end(), s_k + distance) - ext.begin();
            start[static_cast<size_t>(v) * S + k] = static_cast<int32_t>(first % S);
            length[static_cast<size_t>(v) * S + k] = static_cast<int32_t>(end - first);
        }
    }
    tables.order.reset(order.size());
    tables.start.reset(order.size());
    tables.length.reset(order.size());
    TENEX_CUDA_CHECK(cudaMemcpyAsync(tables.order.get(), order.data(), order.size() * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream));
    TENEX_CUDA_CHECK(cudaMemcpyAsync(tables.start.get(), start.data(), start.size() * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream));
    TENEX_CUDA_CHECK(cudaMemcpyAsync(tables.length.get(), length.data(), length.size() * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream));
    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void upload_shift_offsets(
    DeviceBuffer<int32_t>& offsets, int n_vars, int64_t n_time, bool mirror, uint64_t seed, int n_surrogates,
    cudaStream_t stream, GuardTables* guard = nullptr) {
    int64_t lower = 0;
    int64_t upper = 0;
    shift_offset_range(n_time, mirror, lower, upper);
    const uint64_t range = static_cast<uint64_t>(upper - lower + 1);
    std::vector<int32_t> host(static_cast<size_t>(n_surrogates) * n_vars);
    if (static_cast<uint64_t>(n_surrogates) >= range) {
        for (int surrogate = 0; surrogate < n_surrogates; ++surrogate) {
            for (int gene = 0; gene < n_vars; ++gene) {
                host[static_cast<size_t>(surrogate) * n_vars + gene] = static_cast<int32_t>(lower + surrogate);
            }
        }
    } else {
        std::unordered_map<uint64_t, uint64_t> displaced;
        displaced.reserve(2 * static_cast<size_t>(n_surrogates));
        for (int gene = 0; gene < n_vars; ++gene) {
            const uint64_t key = surrogate_key(seed, static_cast<uint64_t>(gene));
            uint64_t counter = 0;
            displaced.clear();
            const auto value_at = [&](uint64_t position) {
                const auto found = displaced.find(position);
                return found == displaced.end() ? position : found->second;
            };
            for (uint64_t i = 0; i < static_cast<uint64_t>(n_surrogates); ++i) {
                const uint64_t j = i + stream_bounded(key, counter, range - i);
                const uint64_t at_i = value_at(i);
                const uint64_t at_j = value_at(j);
                displaced[j] = at_i;                    // position i is final: at_j
                host[static_cast<size_t>(i) * n_vars + gene] = static_cast<int32_t>(lower + static_cast<int64_t>(at_j));
            }
        }
    }
    offsets.reset(host.size());
    TENEX_CUDA_CHECK(cudaMemcpyAsync(offsets.get(), host.data(), host.size() * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream));
    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (guard != nullptr) {
        int64_t period = 0;
        int64_t distance = 0;
        guard_distance(n_time, mirror, period, distance);
        build_guard_tables(host, n_vars, n_surrogates, period, distance, *guard, stream);
    }
}

// Row r of `output` is row r of `input` shifted by offsets[r]: the rotation x'_t = x_{(t + s) mod T}, or with mirror
// the window of length T at offset s of the mirrored series [x, reversed(x)] (period 2 T), whose position
// i = (t + s) mod 2 T reads x_i for i < T and x_{2 T - 1 - i} otherwise (_shift_index).
template <typename Bin>
__global__ void circular_shift_kernel(
    const Bin* __restrict__ input,
    const int32_t* __restrict__ offsets,
    Bin* __restrict__ output,
    int n_vars,
    int64_t n_time,
    int n_components,
    bool mirror) {
    const int64_t row_length = n_time * n_components;
    const int64_t total = static_cast<int64_t>(n_vars) * row_length;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int gene = static_cast<int>(index / row_length);
        const int64_t within_row = index % row_length;
        const int64_t t = within_row / n_components;
        const int component = static_cast<int>(within_row % n_components);
        int64_t shifted;
        if (mirror) {
            const int64_t position = (t + offsets[gene]) % (2 * n_time);
            shifted = position < n_time ? position : 2 * n_time - 1 - position;
        } else {
            shifted = (t + offsets[gene]) % n_time;
        }
        output[index] = input[
            static_cast<int64_t>(gene) * row_length +
            shifted * n_components + component];
    }
}

// ---- the surrogates of several series (the pooled test of run_series_pairs) ----
// Output `draw` of the Philox4x32-10 stream of the key at the subsequence (philox4x32.h), as the Gaussian surrogate
// test draws it: word draw % 4 of the block with the counter (draw / 4, 0, subsequence low, subsequence high).
__device__ __forceinline__ uint32_t philox_draw(uint64_t key, uint64_t subsequence, uint32_t draw) {
    return tenex_philox::stream_output(key, subsequence, draw);
}


// The offsets of variable v = first_row + r (row r of a call) in the series of the surrogate of key `key`: in draw j
// = 0, 1, ... the offset in series g is philox_draw(key, g n_vars + v, j) mod length[g]; the first draw in which at
// least one series that holds a lag pair lies at guard[g] or more from the observed alignment (min(o, length - o)) is
// taken: a uniform draw of the combinations of rotations far from the observed one.
__global__ void series_offsets_kernel(uint64_t key, int rows, int first_row, int n_vars, int n_series,
                                      const int64_t* __restrict__ length, const int64_t* __restrict__ guard,
                                      const int64_t* __restrict__ counted, int32_t* __restrict__ offsets) {
    for (int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; r < rows;
         r += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const uint64_t v = static_cast<uint64_t>(first_row + r);
        int32_t* row = offsets + r * n_series;
        for (uint32_t draw = 0;; ++draw) {
            bool far = false;
            for (int g = 0; g < n_series; ++g) {
                const int64_t n = length[g];
                const int64_t o = static_cast<int64_t>(
                    philox_draw(key, static_cast<uint64_t>(g) * static_cast<uint64_t>(n_vars) + v, draw) %
                    static_cast<uint32_t>(n));
                row[g] = static_cast<int32_t>(o);
                far = far || (counted[g] != 0 && (o < n - o ? o : n - o) >= guard[g]);
            }
            if (far) break;
        }
    }
}

// The rows of the shifted sources in the layout of the pair bins: column i < L of variable v reads the bins of all
// samples at the column of its pair rotated within its series, the columns from L on copy the pair bins (no TE reads
// them for a source).
template <typename Bin>
__global__ void series_shift_kernel(const Bin* __restrict__ samples, int64_t sample_row, const Bin* __restrict__ pairs,
                                    const int32_t* __restrict__ offsets, Bin* __restrict__ out, int n_vars,
                                    int n_series, int64_t L, int n_components, const int64_t* __restrict__ first,
                                    const int64_t* __restrict__ length, const int32_t* __restrict__ pair_series,
                                    const int32_t* __restrict__ pair_position) {
    const int64_t pair_row = 2 * L * n_components;
    const int64_t total = static_cast<int64_t>(n_vars) * pair_row;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < total;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t v = index / pair_row;
        const int64_t within = index % pair_row;
        const int64_t column = within / n_components;
        const int component = static_cast<int>(within % n_components);
        if (column >= L) {
            out[index] = pairs[index];
            continue;
        }
        const int g = pair_series[column];
        const int64_t n = length[g];
        const int64_t position = (pair_position[column] + offsets[v * n_series + g]) % n;
        out[index] = samples[v * sample_row + (first[g] + position) * n_components + component];
    }
}

__global__ void store_surrogate_kernel(
    const float* __restrict__ values,
    float* __restrict__ store,
    int64_t n_pairs,
    int n_surrogates,
    int surrogate_index) {
    for (int64_t pair = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pair < n_pairs;
         pair += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        store[pair * n_surrogates + surrogate_index] = values[pair];
    }
}

template <typename Bin>
__global__ void bin_sparsity_kernel(
    const Bin* __restrict__ bins,
    const int32_t* __restrict__ n_per_var,
    double* __restrict__ sparsity,
    int n_vars,
    int64_t n_time,
    int n_components,
    int b_max) {
    const int gene = blockIdx.x;
    if (gene >= n_vars) return;
    extern __shared__ int32_t counts[];
    for (int bin = threadIdx.x; bin < b_max; bin += blockDim.x) counts[bin] = 0;
    __syncthreads();
    const int64_t row_length = n_time * n_components;
    const Bin* row = bins + static_cast<int64_t>(gene) * row_length;
    for (int64_t t = threadIdx.x; t < n_time; t += blockDim.x) {
        // Match the established surrogate stratification, which defines gene
        // sparsity from the first discretization component only.
        atomicAdd(&counts[row[t * n_components]], 1);
    }
    __syncthreads();
    int local = 0;
    for (int bin = threadIdx.x; bin < n_per_var[gene]; bin += blockDim.x) {
        local = max(local, counts[bin]);
    }
    __shared__ int32_t maxima[kBlock];
    maxima[threadIdx.x] = local;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            maxima[threadIdx.x] = max(maxima[threadIdx.x], maxima[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        sparsity[gene] = 1.0 - static_cast<double>(maxima[0]) /
            static_cast<double>(n_time);
    }
}

__global__ void pair_key_kernel(
    const double* __restrict__ sparsity,
    double* __restrict__ keys,
    const int32_t* __restrict__ source_ids,
    int n_vars,
    int n_sources,
    int64_t n_pairs) {
    for (int64_t pair = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pair < n_pairs;
         pair += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int source = 0;
        int target = 0;
        pair_to_variables(pair, n_vars, source_ids, n_sources, source, target);
        keys[pair] = fmin(sparsity[source], sparsity[target]);
    }
}

// Position of stratum edge `edge` among `count` sorted pair keys, with the operations of
// numpy.quantile(keys, numpy.linspace(0, 1, n_strata + 1)): the probability is edge * (1 / n_strata), 1 for the last
// edge, and the position is (count - 1) * probability.
__host__ __device__ inline double stratum_edge_position(int edge, int64_t count, int n_strata) {
    const double probability = edge == n_strata
        ? 1.0
        : static_cast<double>(edge) * (1.0 / static_cast<double>(n_strata));
    return static_cast<double>(count - 1) * probability;
}

// The linear interpolation of numpy.quantile between the two order statistics of an edge: lower + (upper - lower) *
// fraction below one half, and upper - (upper - lower) * (1 - fraction) from one half on. An edge between two equal
// keys is that key exactly, so that the pairs with this key lie in the stratum that the edge opens.
__device__ __forceinline__ double stratum_edge_value(double lower, double upper, double fraction) {
    const double difference = __dsub_rn(upper, lower);
    if (fraction >= 0.5) return __dsub_rn(upper, __dmul_rn(difference, __dsub_rn(1.0, fraction)));
    return __dadd_rn(lower, __dmul_rn(difference, fraction));
}

__global__ void quantile_edges_kernel(
    const double* __restrict__ sorted,
    double* __restrict__ edges,
    int64_t count,
    int n_strata) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (int edge = 0; edge <= n_strata; ++edge) {
        const double position = stratum_edge_position(edge, count, n_strata);
        const int64_t lower = static_cast<int64_t>(floor(position));
        const int64_t upper = static_cast<int64_t>(ceil(position));
        const double fraction = position - static_cast<double>(lower);
        edges[edge] = stratum_edge_value(sorted[lower], sorted[upper], fraction);
    }
}

__global__ void assign_strata_kernel(
    const double* __restrict__ keys,
    const double* __restrict__ edges,
    int32_t* __restrict__ strata,
    int64_t count,
    int n_strata) {
    for (int64_t pair = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pair < count;
         pair += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int lower = 0;
        int upper = n_strata + 1;
        while (lower < upper) {
            const int middle = (lower + upper) >> 1;
            if (keys[pair] < edges[middle]) upper = middle;
            else lower = middle + 1;
        }
        strata[pair] = max(0, min(n_strata - 1, lower - 1));
    }
}

int next_power_of_two(int value) {
    int result = 1;
    while (result < value) result <<= 1;
    return result;
}

// The largest number of items of a chunk of the pooled sort: the item count of one CUB radix sort.
constexpr uint64_t kPooledSortChunkItems = static_cast<uint64_t>(std::numeric_limits<int>::max());

// The items of a chunk of the pooled sort: kPooledSortChunkItems (the test hook native_pooled_sort_chunk sets a smaller
// size). The sort takes smaller chunks only when its workspace does not fit in the plannable memory.
uint64_t pooled_sort_chunk_size() {
    const char* configured = tenex_hooks::get("native_pooled_sort_chunk");
    if (configured == nullptr || configured[0] == '\0') {
        return kPooledSortChunkItems;
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(configured, &end, 10);
    if (errno != 0 || end == configured || *end != '\0' || parsed == 0 ||
        parsed > static_cast<unsigned long long>(
            std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            "the hook native_pooled_sort_chunk must be an integer in [1, INT_MAX]");
    }
    return static_cast<uint64_t>(parsed);
}

// The tie threshold of a surrogate value v (_count_threshold of tenex.inference.surrogate_testing): v - 2^-19 |v| in
// double, rounded to float. A value at or above the threshold of the next larger value is the same value for the
// distinct count (two values equal in exact arithmetic that float32 rounds apart count once).
__device__ __forceinline__ float tie_threshold(float value) {
    const double wide = static_cast<double>(value);
    return __double2float_rn(wide - 1.9073486328125e-06 * fabs(wide));
}

__global__ void pooled_pair_statistics_kernel(
    const float* __restrict__ observed,
    const float* __restrict__ surrogates,
    float* __restrict__ mean_out,
    float* __restrict__ std_out,
    float* __restrict__ effective_out,
    double* __restrict__ z_observed,
    double* __restrict__ mean_double_out,
    double* __restrict__ ss_out,
    double* __restrict__ z_null,
    uint8_t* __restrict__ valid,
    int64_t n_pairs,
    int n_surrogates,
    int padded,
    int min_distinct,
    int64_t pair_stride,
    int64_t surrogate_stride) {
    // Surrogate s of pair p is surrogates[p * pair_stride + s * surrogate_stride]: the pair-major store
    // (stride n_surrogates, 1) or a surrogate-major tile (1, tile pairs).
    const int64_t pair = blockIdx.x;
    if (pair >= n_pairs) return;
    extern __shared__ unsigned char shared_bytes[];
    float* sorted = reinterpret_cast<float*>(shared_bytes);
    double* sums = reinterpret_cast<double*>(sorted + padded);
    double* squares = sums + padded;
    int32_t* distinct = reinterpret_cast<int32_t*>(squares + padded);
    const int tid = threadIdx.x;
    const float value = tid < n_surrogates
        ? surrogates[pair * pair_stride + tid * surrogate_stride]
        : INFINITY;
    sorted[tid] = value;
    sums[tid] = tid < n_surrogates ? static_cast<double>(value) : 0.0;
    squares[tid] = tid < n_surrogates
        ? static_cast<double>(value) * static_cast<double>(value)
        : 0.0;
    __syncthreads();

    for (int size = 2; size <= padded; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int partner = tid ^ stride;
            if (partner > tid) {
                const bool ascending = (tid & size) == 0;
                const float left = sorted[tid];
                const float right = sorted[partner];
                if ((ascending && left > right) || (!ascending && left < right)) {
                    sorted[tid] = right;
                    sorted[partner] = left;
                }
            }
            __syncthreads();
        }
    }

    distinct[tid] = (tid < n_surrogates &&
                     (tid == 0 || sorted[tid - 1] < tie_threshold(sorted[tid]))) ? 1 : 0;
    __syncthreads();
    for (int stride = padded / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            distinct[tid] += distinct[tid + stride];
        }
        __syncthreads();
    }

    __shared__ double shared_mean;
    __shared__ double shared_ss;
    __shared__ uint8_t shared_valid;
    if (tid == 0) {
        // The float64 moments of the established path, in its order: the
        // surrogates are added in surrogate order (sum and sum of squares),
        // and the sum of squared deviations is a second pass about the mean.
        const float* values = surrogates + pair * pair_stride;
        double sum = 0.0;
        double sum_of_squares = 0.0;
        for (int index = 0; index < n_surrogates; ++index) {
            const double value = static_cast<double>(values[index * surrogate_stride]);
            sum += value;
            sum_of_squares += value * value;
        }
        // The reported mean divides by the count (NumPy); the pooled null
        // multiplies by its reciprocal, as PyTorch divides a CUDA tensor by a
        // host scalar.
        const double mean = sum / static_cast<double>(n_surrogates);
        const double pooled_mean = sum * (1.0 / static_cast<double>(n_surrogates));
        double ss = 0.0;
        for (int index = 0; index < n_surrogates; ++index) {
            const double deviation = static_cast<double>(values[index * surrogate_stride]) - pooled_mean;
            ss += deviation * deviation;
        }
        const double sample_sd = sqrt(ss / static_cast<double>(n_surrogates - 1));
        // a pair with one distinct value has no spread (p = 1), whatever min_distinct
        const bool ok = ss > 0.0 && distinct[0] >= max(min_distinct, 2);
        // all values equal: the reported spread is 0 exactly
        const bool all_equal = sorted[0] == sorted[n_surrogates - 1];
        shared_mean = pooled_mean;
        shared_ss = ss;
        shared_valid = ok ? 1 : 0;
        mean_out[pair] = static_cast<float>(mean);
        // var = E[x^2] - E[x]^2 of the surrogate accumulators; the reported spread is the sample standard
        // deviation (divisor n_surrogates - 1), the spread of the pooled standardization
        const double variance = sum_of_squares / static_cast<double>(n_surrogates) - mean * mean;
        std_out[pair] = n_surrogates > 1 && !all_equal
            ? static_cast<float>(sqrt(fmax(variance, 0.0) *
                (static_cast<double>(n_surrogates) / static_cast<double>(n_surrogates - 1))))
            : 0.0f;
        effective_out[pair] = observed[pair] - static_cast<float>(mean);
        z_observed[pair] = ok
            ? (static_cast<double>(observed[pair]) - pooled_mean) / sample_sd
            : -INFINITY;
        mean_double_out[pair] = pooled_mean;
        ss_out[pair] = ss;
        valid[pair] = shared_valid;
    }
    __syncthreads();

    if (tid < n_surrogates) {
        const double original = static_cast<double>(
            surrogates[pair * pair_stride + tid * surrogate_stride]);
        // The established path divides by the surrogate counts as PyTorch
        // divides a CUDA tensor by a host scalar: a multiplication by the
        // reciprocal.
        const double inverse_n1 = 1.0 / static_cast<double>(n_surrogates - 1);
        const double inverse_n2 = 1.0 / static_cast<double>(n_surrogates - 2);
        const double centered = original - shared_mean;
        const double loo_mean = shared_mean - centered * inverse_n1;
        const double loo_var = fmax(
            shared_ss - centered * centered * static_cast<double>(n_surrogates) *
                inverse_n1,
            0.0) * inverse_n2;
        const double loo_sd = sqrt(loo_var);
        if (z_null != nullptr) {
            z_null[pair * n_surrogates + tid] =
                shared_valid && loo_sd > 0.0
                ? (original - loo_mean) / loo_sd
                : 0.0f;
        }
    }
}

// pooled_pair_statistics_kernel (without z_null) for at most 32 surrogates: `padded` lanes of a warp for each
// pair (32 / padded pairs in a warp instead of one block of `padded` threads per pair). The compare-exchange
// network of the bitonic sort runs in registers with the same comparisons (lane j holds sorted[j]), the
// distinct count is the same integer, and the first lane of each group computes the moments with the same
// operations in surrogate order, so every output is the same.
__global__ void pooled_pair_statistics_warp_kernel(
    const float* __restrict__ observed,
    const float* __restrict__ surrogates,
    float* __restrict__ mean_out,
    float* __restrict__ std_out,
    float* __restrict__ effective_out,
    double* __restrict__ z_observed,
    double* __restrict__ mean_double_out,
    double* __restrict__ ss_out,
    uint8_t* __restrict__ valid,
    int64_t n_pairs,
    int n_surrogates,
    int padded,
    int min_distinct,
    int64_t pair_stride,
    int64_t surrogate_stride) {
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int tid = lane & (padded - 1);
    const unsigned group_mask = padded == 32 ? 0xffffffffu : ((1u << padded) - 1u) << (lane & ~(padded - 1));
    const int64_t pair = static_cast<int64_t>(blockIdx.x) * (blockDim.x / padded) + threadIdx.x / padded;
    const bool active = pair < n_pairs;
    float v = INFINITY;
    if (active && tid < n_surrogates) v = surrogates[pair * pair_stride + tid * surrogate_stride];
    for (int size = 2; size <= padded; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, v, stride);
            const bool lower = (tid & stride) == 0;
            const float left = lower ? v : other;
            const float right = lower ? other : v;
            const bool ascending = (tid & size) == 0;
            if ((ascending && left > right) || (!ascending && left < right)) v = lower ? right : left;
        }
    }
    const float previous = __shfl_up_sync(0xffffffffu, v, 1);
    const bool first = tid < n_surrogates && (tid == 0 || previous < tie_threshold(v));
    const int distinct = __popc(__ballot_sync(0xffffffffu, first) & group_mask);
    // the largest value of the group (lane n_surrogates - 1 of the group after the sort)
    const float largest = __shfl_sync(0xffffffffu, v, (static_cast<int>(threadIdx.x & 31) & ~(padded - 1)) +
                                                      n_surrogates - 1);
    if (!active || tid != 0) return;
    // The float64 moments of the established path, in its order (see pooled_pair_statistics_kernel).
    const float* values = surrogates + pair * pair_stride;
    double sum = 0.0;
    double sum_of_squares = 0.0;
    for (int index = 0; index < n_surrogates; ++index) {
        const double value = static_cast<double>(values[index * surrogate_stride]);
        sum += value;
        sum_of_squares += value * value;
    }
    const double mean = sum / static_cast<double>(n_surrogates);
    const double pooled_mean = sum * (1.0 / static_cast<double>(n_surrogates));
    double ss = 0.0;
    for (int index = 0; index < n_surrogates; ++index) {
        const double deviation = static_cast<double>(values[index * surrogate_stride]) - pooled_mean;
        ss += deviation * deviation;
    }
    const double sample_sd = sqrt(ss / static_cast<double>(n_surrogates - 1));
    const bool ok = ss > 0.0 && distinct >= max(min_distinct, 2);
    mean_out[pair] = static_cast<float>(mean);
    const double variance = sum_of_squares / static_cast<double>(n_surrogates) - mean * mean;
    std_out[pair] = n_surrogates > 1 && v != largest
        ? static_cast<float>(sqrt(fmax(variance, 0.0) *
            (static_cast<double>(n_surrogates) / static_cast<double>(n_surrogates - 1))))
        : 0.0f;
    effective_out[pair] = observed[pair] - static_cast<float>(mean);
    z_observed[pair] = ok
        ? (static_cast<double>(observed[pair]) - pooled_mean) / sample_sd
        : -INFINITY;
    mean_double_out[pair] = pooled_mean;
    ss_out[pair] = ss;
    valid[pair] = ok ? 1 : 0;
}

// The per-pair statistics of the pooled test: the warp kernel up to 32 surrogates, else one block per pair.
void launch_pooled_pair_statistics(
    const float* observed, const float* surrogates, float* mean_out, float* std_out, float* effective_out,
    double* z_observed, double* mean_double_out, double* ss_out, uint8_t* valid, int64_t n_pairs,
    int n_surrogates, int padded, int min_distinct, int64_t pair_stride, int64_t surrogate_stride,
    size_t pooled_shared, cudaStream_t stream) {
    if (n_pairs <= 0) return;
    if (padded <= 32) {
        const int64_t pairs_per_block = kBlock / padded;
        pooled_pair_statistics_warp_kernel<<<static_cast<unsigned int>((n_pairs + pairs_per_block - 1) /
                                                                       pairs_per_block), kBlock, 0, stream>>>(
            observed, surrogates, mean_out, std_out, effective_out, z_observed, mean_double_out, ss_out, valid,
            n_pairs, n_surrogates, padded, min_distinct, pair_stride, surrogate_stride);
        return;
    }
    pooled_pair_statistics_kernel<<<static_cast<unsigned int>(n_pairs), padded, pooled_shared, stream>>>(
        observed, surrogates, mean_out, std_out, effective_out, z_observed, mean_double_out, ss_out, nullptr,
        valid, n_pairs, n_surrogates, padded, min_distinct, pair_stride, surrogate_stride);
}

__global__ void count_stratum_nulls_kernel(
    const int32_t* __restrict__ strata,
    const uint8_t* __restrict__ valid,
    uint64_t* __restrict__ stratum_counts,
    int64_t n_pairs,
    int n_surrogates) {
    for (int64_t pair = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pair < n_pairs;
         pair += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        if (valid[pair] == 0) continue;
        atomicAdd(
            reinterpret_cast<unsigned long long*>(&stratum_counts[strata[pair]]),
            static_cast<unsigned long long>(n_surrogates));
    }
}

__global__ void scatter_stratum_nulls_kernel(
    const float* __restrict__ surrogates,
    const double* __restrict__ means,
    const double* __restrict__ sums_of_squares,
    const int32_t* __restrict__ strata,
    const uint8_t* __restrict__ valid,
    double* __restrict__ output,
    uint64_t* __restrict__ write_offset,
    int64_t n_pairs,
    int n_surrogates,
    int selected_stratum,
    bool pooled_values = false) {
    for (int64_t pair = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pair < n_pairs;
         pair += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        if (valid[pair] == 0 || strata[pair] != selected_stratum) continue;
        const uint64_t begin = atomicAdd(
            reinterpret_cast<unsigned long long*>(write_offset),
            static_cast<unsigned long long>(n_surrogates));
        const double mean = means[pair];
        const double ss = sums_of_squares[pair];
        // Leave-one-out moments with the arithmetic of the established path,
        // where PyTorch divides a CUDA tensor by a host scalar as a
        // multiplication by the reciprocal.
        const double inverse_n1 = 1.0 / static_cast<double>(n_surrogates - 1);
        const double inverse_n2 = 1.0 / static_cast<double>(n_surrogates - 2);
        for (int surrogate = 0; surrogate < n_surrogates; ++surrogate) {
            const double original = static_cast<double>(
                surrogates[pair * n_surrogates + surrogate]);
            if (pooled_values) {                 // the values of the symmetric guard (symmetric_guard_values_kernel)
                output[begin + surrogate] = original;
                continue;
            }
            const double centered = original - mean;
            const double loo_mean = mean - centered * inverse_n1;
            const double loo_var = fmax(
                ss - centered * centered * static_cast<double>(n_surrogates) *
                    inverse_n1,
                0.0) * inverse_n2;
            const double loo_sd = sqrt(loo_var);
            output[begin + surrogate] = loo_sd > 0.0
                ? (original - loo_mean) / loo_sd
                : 0.0;
        }
    }
}

__global__ void pooled_pvalue_stratum_kernel(
    const double* __restrict__ z_observed,
    const int32_t* __restrict__ strata,
    const uint8_t* __restrict__ valid,
    const double* __restrict__ sorted_null_chunks,
    float* __restrict__ pvalues,
    int64_t n_pairs,
    uint64_t null_count,
    uint64_t chunk_size,
    int selected_stratum,
    int32_t* __restrict__ beyond_pairs,
    unsigned long long* __restrict__ beyond_count) {
    // beyond_pairs receives the pairs above every pooled value of the stratum (their p-value is set afterwards from
    // the fitted tail, apply_pool_tail).
    for (int64_t pair = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pair < n_pairs;
         pair += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        if (valid[pair] == 0 || strata[pair] != selected_stratum) continue;
        const double needle = z_observed[pair];
        uint64_t greater_equal = 0;
        for (uint64_t begin = 0; begin < null_count; begin += chunk_size) {
            const uint64_t proposed_end = begin + chunk_size;
            const uint64_t end = proposed_end < null_count
                ? proposed_end
                : null_count;
            uint64_t left = begin;
            uint64_t right = end;
            while (left < right) {
                const uint64_t middle = left + (right - left) / 2;
                if (sorted_null_chunks[middle] < needle) left = middle + 1;
                else right = middle;
            }
            greater_equal += end - left;
        }
        pvalues[pair] = static_cast<float>(
            (1.0 + static_cast<double>(greater_equal)) /
            (1.0 + static_cast<double>(null_count)));
        if (greater_equal == 0) beyond_pairs[atomicAdd(beyond_count, 1ULL)] = static_cast<int32_t>(pair);
    }
}

__global__ void expand_null_strata_kernel(
    const int32_t* __restrict__ strata,
    const uint8_t* __restrict__ valid,
    int32_t* __restrict__ null_strata,
    uint64_t* __restrict__ stratum_counts,
    int64_t n_pairs,
    int n_surrogates,
    int invalid_stratum) {
    for (int64_t pair = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pair < n_pairs;
         pair += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int32_t stratum = valid[pair] != 0
            ? strata[pair]
            : invalid_stratum;
        for (int surrogate = 0; surrogate < n_surrogates; ++surrogate) {
            null_strata[pair * n_surrogates + surrogate] = stratum;
        }
        if (valid[pair] == 0) {
            continue;
        }
        atomicAdd(reinterpret_cast<unsigned long long*>(
                      &stratum_counts[strata[pair]]),
                  static_cast<unsigned long long>(n_surrogates));
    }
}

__global__ void prefix_strata_kernel(
    const uint64_t* __restrict__ counts,
    uint64_t* __restrict__ starts,
    int n_strata) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    uint64_t offset = 0;
    for (int stratum = 0; stratum < n_strata; ++stratum) {
        starts[stratum] = offset;
        offset += counts[stratum];
    }
    starts[n_strata] = offset;
}

__global__ void pooled_pvalue_kernel(
    const double* __restrict__ z_observed,
    const int32_t* __restrict__ strata,
    const uint8_t* __restrict__ valid,
    const double* __restrict__ sorted_null,
    const uint64_t* __restrict__ starts,
    float* __restrict__ pvalues,
    int64_t n_pairs) {
    for (int64_t pair = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pair < n_pairs;
         pair += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        if (valid[pair] == 0) {
            pvalues[pair] = 1.0f;
            continue;
        }
        const int stratum = strata[pair];
        uint64_t lower = starts[stratum];
        const uint64_t upper = starts[stratum + 1];
        const double needle = z_observed[pair];
        uint64_t left = lower;
        uint64_t right = upper;
        while (left < right) {
            const uint64_t middle = left + (right - left) / 2;
            if (sorted_null[middle] < needle) left = middle + 1;
            else right = middle;
        }
        const uint64_t greater_equal = upper - left;
        pvalues[pair] = static_cast<float>(
            (1.0 + static_cast<double>(greater_equal)) /
            (1.0 + static_cast<double>(upper - lower)));
    }
}

// ---------------------------------------------------------------------------
// Streamed pooled surrogate test: the surrogate store lives in host memory and
// is read back in tiles of pairs, so the device holds O(tile x surrogates +
// pairs) values instead of O(pairs x surrogates). Every value, comparison and
// count is that of the in-memory path above.
// ---------------------------------------------------------------------------

// The stratum of pairs [pair_begin, pair_begin + count): pair_key_kernel and
// assign_strata_kernel in one pass, without the pair keys in memory.
__global__ void stratum_range_kernel(
    const double* __restrict__ sparsity,
    const double* __restrict__ edges,
    const int32_t* __restrict__ source_ids,
    int n_vars,
    int n_sources,
    int64_t pair_begin,
    int64_t count,
    int n_strata,
    int32_t* __restrict__ strata) {
    for (int64_t local = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         local < count;
         local += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int source = 0;
        int target = 0;
        pair_to_variables(pair_begin + local, n_vars, source_ids, n_sources, source, target);
        const double key = fmin(sparsity[source], sparsity[target]);
        int lower = 0;
        int upper = n_strata + 1;
        while (lower < upper) {
            const int middle = (lower + upper) >> 1;
            if (key < edges[middle]) upper = middle;
            else lower = middle + 1;
        }
        strata[local] = max(0, min(n_strata - 1, lower - 1));
    }
}

// quantile_edges_kernel from the two order statistics of each edge (found on
// the host by counting), with the same operations.
__global__ void quantile_edges_from_values_kernel(
    const double* __restrict__ lower_values,
    const double* __restrict__ upper_values,
    double* __restrict__ edges,
    int64_t count,
    int n_strata) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (int edge = 0; edge <= n_strata; ++edge) {
        const double position = stratum_edge_position(edge, count, n_strata);
        const int64_t lower = static_cast<int64_t>(floor(position));
        const double fraction = position - static_cast<double>(lower);
        edges[edge] = stratum_edge_value(lower_values[edge], upper_values[edge], fraction);
    }
}

// Appends the observed z of the valid pairs of a tile whose stratum lies in
// [first_stratum, first_stratum + n_group) to the query segment of its
// stratum (any order; the segments are sorted afterwards).
__global__ void gather_queries_kernel(
    const double* __restrict__ z_observed,
    const uint8_t* __restrict__ valid,
    const int32_t* __restrict__ strata,
    int64_t pair_begin,
    int64_t count,
    int first_stratum,
    int n_group,
    const int64_t* __restrict__ segment_starts,
    unsigned long long* __restrict__ cursors,
    double* __restrict__ query_values,
    int32_t* __restrict__ query_pairs) {
    for (int64_t local = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         local < count;
         local += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int group_index = strata[local] - first_stratum;
        if (valid[local] == 0 || group_index < 0 || group_index >= n_group) continue;
        const int64_t slot = segment_starts[group_index] +
            static_cast<int64_t>(atomicAdd(&cursors[group_index], 1ULL));
        query_values[slot] = z_observed[local];
        query_pairs[slot] = static_cast<int32_t>(pair_begin + local);
    }
}

// The valid queries of one stratum among the pairs [pair_begin, pair_begin + count), counted by chunks of `chunk`
// consecutive pairs (counts[pair / chunk]): the windows of a stratum ranked in windows.
__global__ void count_window_queries_kernel(
    const uint8_t* __restrict__ valid,
    const int32_t* __restrict__ strata,
    int64_t pair_begin,
    int64_t count,
    int stratum,
    int64_t chunk,
    int64_t first_chunk,
    unsigned long long* __restrict__ counts) {
    for (int64_t local = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         local < count;
         local += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        if (valid[local] == 0 || strata[local] != stratum) continue;
        atomicAdd(&counts[(pair_begin + local) / chunk - first_chunk], 1ULL);
    }
}

// Bucket of a value in the bucket table of a sorted query segment with smallest value lo and largest value hi:
// 0 up to lo (and for NaN), buckets - 1 from hi on, floor((x - lo) * scale) clamped in between. The function does
// not decrease with x, so every query of a lower bucket is <= x and every query of a higher bucket is > x: the
// number of queries <= x is the start of the bucket of x plus a count within that bucket.
constexpr int kRankBuckets = 65536;
// Spacing of the samples of a sorted query segment for the two-level search of the ranking.
constexpr int64_t kRankSampleSpacing = 256;

__global__ void segment_samples_kernel(
    const double* __restrict__ sorted_queries, int64_t segment_begin, int64_t count, double* __restrict__ samples) {
    const int64_t m = (count + kRankSampleSpacing - 1) / kRankSampleSpacing;
    for (int64_t j = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         j < m;
         j += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        samples[j] = sorted_queries[segment_begin + j * kRankSampleSpacing];
    }
}

// Number of queries <= value in a sorted segment of n queries, with its samples (every kRankSampleSpacing-th query,
// m of them): the samples first, then a window of kRankSampleSpacing queries.
__device__ __forceinline__ int64_t rank_in_segment(
    double value, const double* __restrict__ queries, int64_t n, const double* __restrict__ samples, int64_t m) {
    int64_t a = 0;
    int64_t z = m;
    while (a < z) {
        const int64_t middle = a + (z - a) / 2;
        if (samples[middle] <= value) a = middle + 1;
        else z = middle;
    }
    if (a == 0) return 0;
    int64_t left = (a - 1) * kRankSampleSpacing + 1;
    int64_t right = a * kRankSampleSpacing < n ? a * kRankSampleSpacing : n;
    while (left < right) {
        const int64_t middle = left + (right - left) / 2;
        if (queries[middle] <= value) left = middle + 1;
        else right = middle;
    }
    return left;
}

// The leave-one-out z of surrogate value `original` of a pair (the arithmetic of rank_nulls_kernel).
// The pooled values of the symmetric guard (tenex.inference.surrogate_testing._SymmetricGuard.values), in place: value k
// of a valid pair becomes the float32 of its z (the float64 arithmetic of that function in its order). One block of
// a power of two of threads for each pair; surrogate k of pair p at values[p * pair_stride + k * surrogate_stride]; the
// pair is pair_begin + p of the tested pairs (pair_to_variables gives its source, whose window tables are row
// source * n_surrogates of order, start and length).
__global__ void symmetric_guard_values_kernel(
    float* __restrict__ values, int64_t pair_stride, int64_t surrogate_stride, int64_t n_pairs, int n_surrogates,
    const double* __restrict__ means, const double* __restrict__ sums_of_squares, const float* __restrict__ observed,
    const uint8_t* __restrict__ valid, int n_vars, const int32_t* __restrict__ source_ids, int n_sources,
    int64_t pair_begin, const int32_t* __restrict__ order, const int32_t* __restrict__ start,
    const int32_t* __restrict__ length) {
    extern __shared__ double centered[];
    __shared__ double shared_f;
    __shared__ double shared_g;
    const int64_t pair = blockIdx.x;
    if (pair >= n_pairs || valid[pair] == 0) return;
    const int S = n_surrogates;
    const double mean = means[pair];
    for (int k = threadIdx.x; k < S; k += blockDim.x) {
        centered[k] = static_cast<double>(values[pair * pair_stride + k * surrogate_stride]) - mean;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        double e = centered[0];
        for (int k = 1; k < S; ++k) e += centered[k];
        const double d = static_cast<double>(observed[pair]) - mean;
        shared_f = e + d;
        shared_g = sums_of_squares[pair] + d * d;
    }
    __syncthreads();
    int source = 0;
    int target = 0;
    pair_to_variables(pair_begin + pair, n_vars, source_ids, n_sources, source, target);
    const int64_t row = static_cast<int64_t>(source) * S;
    for (int k = threadIdx.x; k < S; k += blockDim.x) {
        double a = 0.0;
        double b = 0.0;
        const int count = length[row + k];
        const int first = start[row + k];
        for (int t = 0; t < count; ++t) {
            const double c = centered[order[row + (first + t) % S]];
            a = a + c;
            b = b + c * c;
        }
        const double n_k = static_cast<double>(S - count + 1);
        const double s1 = shared_f - a;
        const double s2 = shared_g - b;
        const double m = s1 / n_k;
        double var = (s2 - s1 * m) / (n_k - 1.0);
        var = var < 0.0 ? 0.0 : var;
        const double sd = sqrt(var);
        const double z = (n_k >= 2.0 && sd > 0.0) ? (centered[k] - m) / sd : 0.0;
        values[pair * pair_stride + k * surrogate_stride] = __double2float_rn(z);
    }
}

void launch_symmetric_guard_values(
    float* values, int64_t pair_stride, int64_t surrogate_stride, int64_t n_pairs, int n_surrogates,
    const double* means, const double* sums_of_squares, const float* observed, const uint8_t* valid, int n_vars,
    const int32_t* source_ids, int n_sources, int64_t pair_begin, const GuardTables& tables, cudaStream_t stream) {
    if (n_pairs <= 0) return;
    const int threads = std::min(1024, next_power_of_two(n_surrogates));
    symmetric_guard_values_kernel<<<static_cast<unsigned int>(n_pairs), threads,
                                    static_cast<size_t>(n_surrogates) * sizeof(double), stream>>>(
        values, pair_stride, surrogate_stride, n_pairs, n_surrogates, means, sums_of_squares, observed, valid, n_vars,
        source_ids, n_sources, pair_begin, tables.order.get(), tables.start.get(), tables.length.get());
    TENEX_CUDA_CHECK(cudaGetLastError());
}

__device__ __forceinline__ double leave_one_out_z(double original, double mean, double ss, int n_surrogates) {
    const double inverse_n1 = 1.0 / static_cast<double>(n_surrogates - 1);
    const double inverse_n2 = 1.0 / static_cast<double>(n_surrogates - 2);
    const double centered = original - mean;
    const double loo_mean = mean - centered * inverse_n1;
    const double loo_var = fmax(
        ss - centered * centered * static_cast<double>(n_surrogates) * inverse_n1, 0.0) * inverse_n2;
    const double loo_sd = sqrt(loo_var);
    return loo_sd > 0.0 ? (original - loo_mean) / loo_sd : 0.0;
}

// The extreme tail of the pooled null (tenex.inference.surrogate_testing._tail_counts and _tail_p_values). The pooled
// values from 0 on of every stratum are counted in cells of width 1 / kTailGrid (a power of two, so that every route
// puts every value in the same cell); values from kTailCells / kTailGrid = 256 on share the last cell. A pair above
// every pooled value of its stratum gets the p-value of an exponential tail fitted to the largest pooled values, at
// least kTailExceedances of them (Knijnenburg et al., Bioinformatics 25:i161, 2009, fit 250).
constexpr int kTailGrid = 16;
constexpr int kTailCells = 4096;
constexpr uint64_t kTailExceedances = 250;

// Adds the pooled values (leave-one-out z) of the valid pairs to the tail cells of their stratum (kTailCells + 1
// counters for each stratum). Surrogate s of pair p is surrogates[p * pair_stride + s * surrogate_stride]. Lanes of
// a warp with the same cell add their count once.
__global__ void pool_tail_counts_kernel(
    const float* __restrict__ surrogates,
    const double* __restrict__ means,
    const double* __restrict__ sums_of_squares,
    const uint8_t* __restrict__ valid,
    const int32_t* __restrict__ strata,
    int64_t n_pairs,
    int n_surrogates,
    int64_t pair_stride,
    int64_t surrogate_stride,
    unsigned long long* __restrict__ counts) {
    const int64_t total = n_pairs * n_surrogates;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t start = static_cast<int64_t>(blockIdx.x) * blockDim.x; start < total; start += stride) {
        const int64_t index = start + threadIdx.x;
        long long key = -1;
        if (index < total) {
            const int surrogate = static_cast<int>(index / n_pairs);
            const int64_t pair = index - static_cast<int64_t>(surrogate) * n_pairs;
            if (valid[pair] != 0) {
                const double z = leave_one_out_z(
                    static_cast<double>(surrogates[pair * pair_stride + surrogate * surrogate_stride]),
                    means[pair], sums_of_squares[pair], n_surrogates);
                if (z >= 0.0) {
                    const double cell = floor(z * static_cast<double>(kTailGrid));
                    key = static_cast<long long>(strata[pair]) * (kTailCells + 1) +
                        (cell < static_cast<double>(kTailCells) ? static_cast<long long>(cell) : kTailCells);
                }
            }
        }
        const unsigned active = __ballot_sync(0xffffffffu, key >= 0);
        if (key >= 0) {
            const unsigned peers = __match_any_sync(active, static_cast<unsigned long long>(key));
            if (static_cast<int>(threadIdx.x & 31) == __ffs(peers) - 1) {
                atomicAdd(counts + key, static_cast<unsigned long long>(__popc(peers)));
            }
        }
    }
}

__global__ void gather_pair_z_kernel(
    const int32_t* __restrict__ pairs, int64_t count, const double* __restrict__ z, double* __restrict__ out) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        out[i] = z[pairs[i]];
    }
}

__global__ void scatter_pair_pvalues_kernel(
    const int32_t* __restrict__ pairs, int64_t count, const float* __restrict__ values, float* __restrict__ pvalues) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        pvalues[pairs[i]] = values[i];
    }
}

// Queries of a sorted segment above every pooled value: those whose inclusive prefix of the rank histogram is the
// number of pooled values (they form the end of the segment).
template <typename Counter>
__global__ void count_beyond_pool_kernel(
    const Counter* __restrict__ prefix, int64_t count, uint64_t null_count, unsigned long long* __restrict__ out) {
    unsigned long long local = 0;
    for (int64_t j = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; j < count;
         j += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        local += static_cast<uint64_t>(prefix[j]) == null_count ? 1ULL : 0ULL;
    }
    if (local > 0) atomicAdd(out, local);
}

// Ranking by sorted nulls. The nulls of a range of pairs of a tile are written by stratum (S per valid pair of
// the group), each stratum part is sorted, and blocks of consecutive sorted nulls count themselves against the
// queries between the ranks of their first and last null, loaded once into shared memory; the counter updates
// of a warp are merged by rank. Every null still gets its exact rank (the number of queries <= it), so the
// counts are those of rank_nulls_kernel whatever the order of the nulls.
constexpr int kMergeBlock = 256;
constexpr int kMergeWindow = 4096;

__global__ void count_group_nulls_kernel(
    const uint8_t* __restrict__ valid, const int32_t* __restrict__ strata, int64_t first_pair, int64_t pairs,
    int first_stratum, int n_group, int rows, unsigned long long* __restrict__ counts) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t start = static_cast<int64_t>(blockIdx.x) * blockDim.x; start < pairs; start += stride) {
        const int64_t i = start + threadIdx.x;
        int k = -1;
        if (i < pairs && valid[first_pair + i] != 0) {
            k = strata[first_pair + i] - first_stratum;
            if (k < 0 || k >= n_group) k = -1;
        }
        const unsigned active = __ballot_sync(0xffffffffu, k >= 0);
        if (k < 0) continue;
        const unsigned peers = __match_any_sync(active, k);
        if (static_cast<int>(threadIdx.x & 31) == __ffs(peers) - 1) {
            atomicAdd(&counts[k], static_cast<unsigned long long>(__popc(peers)) * rows);
        }
    }
}

__global__ void write_group_nulls_kernel(
    const float* __restrict__ tile, int64_t tile_pairs, const double* __restrict__ means,
    const double* __restrict__ sums_of_squares, const uint8_t* __restrict__ valid, const int32_t* __restrict__ strata,
    int64_t first_pair, int64_t pairs, int first_stratum, int n_group, int n_surrogates, int rows,
    const int64_t* __restrict__ offsets, unsigned long long* __restrict__ cursors, double* __restrict__ out,
    bool pooled_values) {
    // `rows` surrogate rows of the tile (row r of pair i at r * tile_pairs + i) of the n_surrogates of each pair.
    const int64_t total = pairs * rows;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t start = static_cast<int64_t>(blockIdx.x) * blockDim.x; start < total; start += stride) {
        const int64_t index = start + threadIdx.x;
        int k = -1;
        double value = 0.0;
        if (index < total) {
            const int surrogate = static_cast<int>(index / pairs);
            const int64_t local = first_pair + (index - static_cast<int64_t>(surrogate) * pairs);
            if (valid[local] != 0) {
                k = strata[local] - first_stratum;
                if (k >= 0 && k < n_group) {
                    const double original = static_cast<double>(tile[static_cast<int64_t>(surrogate) * tile_pairs + local]);
                    value = pooled_values ? original
                                          : leave_one_out_z(original, means[local], sums_of_squares[local], n_surrogates);
                } else {
                    k = -1;
                }
            }
        }
        const unsigned active = __ballot_sync(0xffffffffu, k >= 0);
        if (k < 0) continue;
        const unsigned peers = __match_any_sync(active, k);
        const int leader = __ffs(peers) - 1;
        unsigned long long base = 0;
        if (static_cast<int>(threadIdx.x & 31) == leader) {
            base = atomicAdd(&cursors[k], static_cast<unsigned long long>(__popc(peers)));
        }
        base = __shfl_sync(peers, base, leader);
        out[offsets[k] + base + __popc(peers & ((1u << (threadIdx.x & 31)) - 1u))] = value;
    }
}

template <typename Counter>
__global__ void __launch_bounds__(kMergeBlock) merge_rank_kernel(
    const double* __restrict__ sorted_nulls, int64_t count, const double* __restrict__ queries, int64_t n_queries,
    const double* __restrict__ samples, int64_t n_samples, Counter* __restrict__ histogram) {
    __shared__ double window[kMergeWindow];
    __shared__ int64_t bounds[2];
    for (int64_t block_begin = static_cast<int64_t>(blockIdx.x) * kMergeBlock; block_begin < count;
         block_begin += static_cast<int64_t>(gridDim.x) * kMergeBlock) {
        const int64_t block_end = block_begin + kMergeBlock < count ? block_begin + kMergeBlock : count;
        if (threadIdx.x == 0) {
            // Ranks of the first and last null of the block (sorted: every null of the block lies between them).
            bounds[0] = rank_in_segment(sorted_nulls[block_begin], queries, n_queries, samples, n_samples);
            bounds[1] = rank_in_segment(sorted_nulls[block_end - 1], queries, n_queries, samples, n_samples);
        }
        __syncthreads();
        const double first_null = sorted_nulls[block_begin];
        const double last_null = sorted_nulls[block_end - 1];
        const int64_t lo = bounds[0];
        const int64_t width = bounds[1] - lo;
        const bool in_shared = width <= kMergeWindow;
        if (in_shared) {
            for (int64_t i = threadIdx.x; i < width; i += kMergeBlock) window[i] = queries[lo + i];
        }
        __syncthreads();
        const int64_t i = block_begin + threadIdx.x;
        int64_t rank = -1;
        if (i < block_end) {
            const double v = sorted_nulls[i];
            if (v < first_null || v > last_null) {
                // (not reached for a sorted block; the exact rank all the same)
                rank = rank_in_segment(v, queries, n_queries, samples, n_samples);
            } else {
                int64_t left = 0;
                int64_t right = width;
                const double* base = in_shared ? window : queries + lo;
                while (left < right) {
                    const int64_t middle = left + (right - left) / 2;
                    if (base[middle] <= v) left = middle + 1;
                    else right = middle;
                }
                rank = lo + left;
            }
        }
        const unsigned active = __ballot_sync(0xffffffffu, rank >= 0);
        if (rank >= 0) {
            const unsigned peers = __match_any_sync(active, static_cast<unsigned long long>(rank));
            if (static_cast<int>(threadIdx.x & 31) == __ffs(peers) - 1) {
                atomicAdd(&histogram[rank], static_cast<Counter>(__popc(peers)));
            }
        }
        __syncthreads();
    }
}


__device__ __forceinline__ int segment_bucket(double x, double lo, double hi, double scale, int buckets) {
    if (!(x > lo)) return 0;
    if (!(x < hi)) return buckets - 1;
    const double position = __dmul_rn(__dsub_rn(x, lo), scale);
    const int b = position < static_cast<double>(buckets - 1) ? static_cast<int>(position) : buckets - 1;
    return b;
}

// Staged sort of a query segment larger than the sort space (by value ranges): a range is the set of queries
// whose buckets at every level of a chain lie in [first, last] (segment_bucket at that level), so ranges taken in
// the order of their buckets are in increasing value order.
struct RangeLevel {
    double lo;
    double hi;
    double scale;
    int first;
    int last;
};

constexpr int kRangeDepth = 6;
// The staged sort reads a segment once for every value range it sorts, so the plans give it a space of at least
// 1 / kStagedRanges of the segment (at most about that many ranges); a segment that does not fit with that space is
// ranked in windows (the time of the sort, not its memory, sets this bound).
constexpr int64_t kStagedRanges = 64;

__device__ __forceinline__ bool in_value_range(double x, const RangeLevel* chain, int depth) {
    for (int level = 0; level < depth; ++level) {
        const int b = segment_bucket(x, chain[level].lo, chain[level].hi, chain[level].scale, kRankBuckets);
        if (b < chain[level].first || b > chain[level].last) return false;
    }
    return true;
}

// A key of a double that orders as the value (no NaN among the queries).
__device__ __forceinline__ unsigned long long value_order_key(double x) {
    const unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(x));
    return (bits >> 63) != 0 ? ~bits : (bits | 0x8000000000000000ULL);
}

__global__ void range_extremes_kernel(
    const double* __restrict__ values, int64_t count, RangeLevel* __restrict__ chain, int depth,
    unsigned long long* __restrict__ extremes) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const double x = values[i];
        if (!in_value_range(x, chain, depth)) continue;
        const unsigned long long key = value_order_key(x);
        atomicMin(&extremes[0], key);
        atomicMax(&extremes[1], key);
    }
}

__global__ void range_histogram_kernel(
    const double* __restrict__ values, int64_t count, RangeLevel* __restrict__ chain, int depth,
    double lo, double hi, double scale, unsigned int* __restrict__ counts) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const double x = values[i];
        if (!in_value_range(x, chain, depth)) continue;
        atomicAdd(&counts[segment_bucket(x, lo, hi, scale, kRankBuckets)], 1u);
    }
}

__global__ void gather_range_kernel(
    const double* __restrict__ values, const int32_t* __restrict__ pairs, int64_t count,
    RangeLevel* __restrict__ chain, int depth, double* __restrict__ out_values, int32_t* __restrict__ out_pairs,
    unsigned long long* __restrict__ cursor) {
    const unsigned lane = threadIdx.x & 31;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t start = static_cast<int64_t>(blockIdx.x) * blockDim.x; start < count; start += stride) {
        const int64_t i = start + threadIdx.x;
        const bool hit = i < count && in_value_range(values[i], chain, depth);
        const unsigned take = __ballot_sync(0xffffffffu, hit);
        if (take == 0) continue;
        const int leader = __ffs(take) - 1;
        unsigned long long base = 0;
        if (static_cast<int>(lane) == leader) base = atomicAdd(cursor, static_cast<unsigned long long>(__popc(take)));
        base = __shfl_sync(0xffffffffu, base, leader);
        if (hit) {
            const unsigned long long at = base + __popc(take & ((1u << lane) - 1u));
            out_values[at] = values[i];
            out_pairs[at] = pairs[i];
        }
    }
}

// For every surrogate of every valid pair of the group in a tile: its
// leave-one-out z (the arithmetic of scatter_stratum_nulls_kernel), and the
// number u of queries of its stratum that are <= it; histogram[u] += 1. A
// query q_j is then counted by every null with u > j, which is the null >= q_j
// test of pooled_pvalue_stratum_kernel. (The reference ranking of the tests,
// the hook native_pooled_buckets=0: one search of the whole segment for every
// null; the sampled ranking is merge_rank_kernel.)
template <typename Counter>
__global__ void rank_nulls_kernel(
    const float* __restrict__ tile,
    int64_t tile_pairs,
    const double* __restrict__ means,
    const double* __restrict__ sums_of_squares,
    const uint8_t* __restrict__ valid,
    const int32_t* __restrict__ strata,
    int first_stratum,
    int n_group,
    const int64_t* __restrict__ segment_starts,
    const double* __restrict__ sorted_queries,
    Counter* __restrict__ histogram,
    int n_surrogates,
    int rows,
    bool pooled_values = false) {
    // `rows` surrogate rows of the tile (row r of pair i at r * tile_pairs + i) of the n_surrogates of each pair.
    const double inverse_n1 = 1.0 / static_cast<double>(n_surrogates - 1);
    const double inverse_n2 = 1.0 / static_cast<double>(n_surrogates - 2);
    const int64_t total = tile_pairs * rows;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        // Consecutive threads take consecutive pairs of one surrogate (coalesced loads of the tile and the pair
        // arrays); the order of the atomic additions does not change the integer counts.
        const int surrogate = static_cast<int>(index / tile_pairs);
        const int64_t local = index - static_cast<int64_t>(surrogate) * tile_pairs;
        const int group_index = strata[local] - first_stratum;
        if (valid[local] == 0 || group_index < 0 || group_index >= n_group) continue;
        const double mean = means[local];
        const double ss = sums_of_squares[local];
        const double original = static_cast<double>(tile[static_cast<int64_t>(surrogate) * tile_pairs + local]);
        const double centered = original - mean;
        const double loo_mean = mean - centered * inverse_n1;
        const double loo_var = fmax(
            ss - centered * centered * static_cast<double>(n_surrogates) *
                inverse_n1,
            0.0) * inverse_n2;
        const double loo_sd = sqrt(loo_var);
        // (the values of the symmetric guard are the pooled values themselves: symmetric_guard_values_kernel)
        const double null_value = pooled_values ? original : (loo_sd > 0.0
            ? (original - loo_mean) / loo_sd
            : 0.0);
        const int64_t begin = segment_starts[group_index];
        const int64_t end = segment_starts[group_index + 1];
        int64_t left = begin;
        int64_t right = end;
        while (left < right) {
            const int64_t middle = left + (right - left) / 2;
            if (sorted_queries[middle] <= null_value) left = middle + 1;
            else right = middle;
        }
        // Histogram of segment g has (size + 1) bins starting at begin + g.
        atomicAdd(&histogram[left + group_index], static_cast<Counter>(1));
    }
}

// p = (1 + #nulls >= q_j) / (1 + N) for the sorted queries of one stratum
// from the inclusive prefix of its histogram: #nulls >= q_j = N - prefix[j].
__global__ void stratum_pvalues_kernel(
    const unsigned long long* __restrict__ prefix,
    const int32_t* __restrict__ query_pairs,
    int64_t count,
    uint64_t null_count,
    float* __restrict__ pvalues) {
    for (int64_t j = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         j < count;
         j += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const uint64_t greater_equal = null_count - prefix[j];
        pvalues[query_pairs[j]] = static_cast<float>(
            (1.0 + static_cast<double>(greater_equal)) /
            (1.0 + static_cast<double>(null_count)));
    }
}

// The p-value of every sorted query of one stratum (stratum_pvalues_kernel in query order), written to `out`
// (the query j of the segment at out[j]); the host puts it at its pair.
template <typename Counter>
__global__ void stratum_query_pvalues_kernel(
    const Counter* __restrict__ prefix,
    int64_t count,
    uint64_t null_count,
    float* __restrict__ out) {
    for (int64_t j = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         j < count;
         j += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const uint64_t greater_equal = null_count - static_cast<uint64_t>(prefix[j]);
        out[j] = static_cast<float>(
            (1.0 + static_cast<double>(greater_equal)) /
            (1.0 + static_cast<double>(null_count)));
    }
}

// Pairs of every stratum (the stratum of stratum_range_kernel), valid or not: the sizes that bound the query
// segments before the statistics are known. One shared histogram per block (`shared`), else global counters.
__global__ void count_strata_kernel(
    const double* __restrict__ sparsity,
    const double* __restrict__ edges,
    const int32_t* __restrict__ source_ids,
    int n_vars,
    int n_sources,
    int64_t n_pairs,
    int n_strata,
    bool shared,
    unsigned long long* __restrict__ counts) {
    extern __shared__ unsigned int block_counts[];
    if (shared) {
        for (int k = threadIdx.x; k < n_strata; k += blockDim.x) block_counts[k] = 0;
    }
    __syncthreads();
    for (int64_t pair = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pair < n_pairs;
         pair += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int source = 0;
        int target = 0;
        pair_to_variables(pair, n_vars, source_ids, n_sources, source, target);
        const double key = fmin(sparsity[source], sparsity[target]);
        int lower = 0;
        int upper = n_strata + 1;
        while (lower < upper) {
            const int middle = (lower + upper) >> 1;
            if (key < edges[middle]) upper = middle;
            else lower = middle + 1;
        }
        const int stratum = max(0, min(n_strata - 1, lower - 1));
        if (shared) {
            atomicAdd(&block_counts[stratum], 1u);
        } else {
            atomicAdd(&counts[stratum], 1ULL);
        }
    }
    __syncthreads();
    if (!shared) return;
    for (int k = threadIdx.x; k < n_strata; k += blockDim.x) {
        if (block_counts[k] != 0) atomicAdd(&counts[k], static_cast<unsigned long long>(block_counts[k]));
    }
}

// The validity of the pairs of a tile as bits of the whole pair range (bit p % 32 of word p / 32).
__global__ void pack_valid_bits_kernel(
    const uint8_t* __restrict__ valid,
    int64_t pair_begin,
    int64_t count,
    unsigned int* __restrict__ bits) {
    for (int64_t local = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         local < count;
         local += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        if (valid[local] == 0) continue;
        const int64_t pair = pair_begin + local;
        atomicOr(&bits[pair >> 5], 1u << static_cast<int>(pair & 31));
    }
}

// The moments of pooled_pair_statistics_kernel that the ranking reads (pooled mean and sum of squared deviations,
// the same operations in surrogate order) and the validity from its bits, for the pairs of a tile.
__global__ void pooled_moments_kernel(
    const float* __restrict__ surrogates,
    int64_t count,
    int n_surrogates,
    const unsigned int* __restrict__ valid_bits,
    int64_t pair_begin,
    double* __restrict__ mean_out,
    double* __restrict__ ss_out,
    uint8_t* __restrict__ valid_out) {
    for (int64_t local = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         local < count;
         local += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t pair = pair_begin + local;
        const bool ok = (valid_bits[pair >> 5] >> static_cast<int>(pair & 31)) & 1u;
        valid_out[local] = ok ? 1 : 0;
        if (!ok) continue;
        double sum = 0.0;
        for (int index = 0; index < n_surrogates; ++index) {
            sum += static_cast<double>(surrogates[local + static_cast<int64_t>(index) * count]);
        }
        const double pooled_mean = sum * (1.0 / static_cast<double>(n_surrogates));
        double ss = 0.0;
        for (int index = 0; index < n_surrogates; ++index) {
            const double deviation =
                static_cast<double>(surrogates[local + static_cast<int64_t>(index) * count]) - pooled_mean;
            ss += deviation * deviation;
        }
        mean_out[local] = pooled_mean;
        ss_out[local] = ss;
    }
}

// The validity of pairs [pair_begin, pair_begin + count) from the validity bits of all pairs.
__global__ void unpack_valid_kernel(
    const unsigned int* __restrict__ valid_bits,
    int64_t pair_begin,
    int64_t count,
    uint8_t* __restrict__ valid_out) {
    for (int64_t local = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         local < count;
         local += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t pair = pair_begin + local;
        valid_out[local] = ((valid_bits[pair >> 5] >> static_cast<int>(pair & 31)) & 1u) ? 1 : 0;
    }
}

// Histogram of the p-value bit patterns: the upper 16 bits, or, for the
// values whose upper 16 bits equal `upper`, the lower 16 bits.
__global__ void pvalue_bits_histogram_kernel(
    const float* __restrict__ pvalues,
    int64_t count,
    int level,
    uint32_t upper,
    unsigned long long* __restrict__ histogram) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const uint32_t bits = __float_as_uint(pvalues[index]);
        if (level == 0) {
            atomicAdd(&histogram[bits >> 16], 1ULL);
        } else if ((bits >> 16) == upper) {
            atomicAdd(&histogram[bits & 0xFFFFu], 1ULL);
        }
    }
}

// BH selection of the sorted path: every pair whose p-value bits are at most
// `cutoff_bits` (no pair when cutoff_bits is 0xFFFFFFFF).
__global__ void select_bh_bits_kernel(
    const float* __restrict__ pvalues,
    int64_t count,
    uint32_t cutoff_bits,
    uint8_t* __restrict__ flags) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        flags[index] = cutoff_bits != 0xFFFFFFFFu && __float_as_uint(pvalues[index]) <= cutoff_bits ? 1 : 0;
    }
}

__global__ void require_positive_effective_kernel(
    uint8_t* __restrict__ selected,
    const float* __restrict__ effective,
    int64_t count) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        if (!(effective[index] > 0.0f)) selected[index] = 0;
    }
}

__global__ void fill_float_kernel(float* values, int64_t count, float value) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        values[index] = value;
    }
}

__global__ void initialize_ids_kernel(int32_t* ids, int64_t count) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        ids[index] = static_cast<int32_t>(index);
    }
}

__global__ void pack_pvalue_pair_kernel(
    const float* __restrict__ pvalues,
    uint64_t* __restrict__ packed,
    int64_t count) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const uint64_t pvalue_bits = static_cast<uint64_t>(
            __float_as_uint(pvalues[index]));
        packed[index] = (pvalue_bits << 32) |
            static_cast<uint32_t>(index);
    }
}

// The largest rank whose BH adjusted value p * m / (rank + 1) is below the threshold, in float64 with the
// int64 rank and count (exact above 2^24 pairs). A NaN p-value sorts after every number and is never selected.
__global__ void find_bh_cutoff_kernel(
    const uint64_t* __restrict__ sorted,
    int32_t* __restrict__ cutoff,
    int64_t count,
    double threshold) {
    for (int64_t rank = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         rank < count;
         rank += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const float pvalue = __uint_as_float(
            static_cast<uint32_t>(sorted[rank] >> 32));
        const double adjusted = fmin(
            1.0,
            static_cast<double>(pvalue) * static_cast<double>(count) /
                static_cast<double>(rank + 1));
        if (adjusted < threshold) {
            atomicMax(cutoff, static_cast<int32_t>(rank));
        }
    }
}

__global__ void scatter_bh_prefix_kernel(
    const uint64_t* __restrict__ sorted,
    const int32_t* __restrict__ cutoff,
    uint8_t* __restrict__ flags,
    int64_t count) {
    for (int64_t rank = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         rank < count;
         rank += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const uint32_t pair_id = static_cast<uint32_t>(sorted[rank]);
        flags[pair_id] = rank <= static_cast<int64_t>(*cutoff) ? 1 : 0;
    }
}

__global__ void build_adjacency_kernel(
    const float* __restrict__ te,
    const uint8_t* __restrict__ flags,
    float* __restrict__ adjacency,
    const int32_t* __restrict__ source_ids,
    int n_vars,
    int n_sources,
    int64_t n_pairs) {
    for (int64_t pair_id = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pair_id < n_pairs;
         pair_id += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        if (flags[pair_id] == 0) continue;
        int source = 0;
        int target = 0;
        pair_to_variables(pair_id, n_vars, source_ids, n_sources, source, target);
        adjacency[static_cast<int64_t>(source) * n_vars + target] = te[pair_id];
    }
}

__global__ void dpi_flags_kernel(
    const float* __restrict__ te,
    const uint8_t* __restrict__ selected,
    const float* __restrict__ adjacency,
    uint8_t* __restrict__ kept,
    const int32_t* __restrict__ source_ids,
    int n_vars,
    int n_sources,
    int64_t n_pairs,
    float trim_threshold) {
    for (int64_t pair_id = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pair_id < n_pairs;
         pair_id += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        if (selected[pair_id] == 0) {
            kept[pair_id] = 0;
            continue;
        }
        int source = 0;
        int target = 0;
        pair_to_variables(pair_id, n_vars, source_ids, n_sources, source, target);
        float indirect = 0.0f;
        const float* outgoing = adjacency + static_cast<int64_t>(source) * n_vars;
        for (int mediator = 0; mediator < n_vars; ++mediator) {
            const float first = outgoing[mediator];
            const float second = adjacency[static_cast<int64_t>(mediator) * n_vars + target];
            indirect = fmaxf(indirect, fminf(first, second));
        }
        kept[pair_id] = te[pair_id] >= indirect + trim_threshold ? 1 : 0;
    }
}

// ---------------------------------------------------------------------------
// Flag compaction without an index array: the indices of the nonzero flags in
// ascending order, one CUDA block per chunk (counted, scanned on the host,
// written with block scans).
// ---------------------------------------------------------------------------

__global__ void count_flags_kernel(
    const uint8_t* __restrict__ flags, int64_t count, int64_t chunk, int64_t* __restrict__ chunk_counts) {
    using BlockReduce = cub::BlockReduce<int64_t, kBlock>;
    __shared__ typename BlockReduce::TempStorage storage;
    const int64_t begin = static_cast<int64_t>(blockIdx.x) * chunk;
    const int64_t end = begin + chunk < count ? begin + chunk : count;
    int64_t local = 0;
    for (int64_t i = begin + threadIdx.x; i < end; i += blockDim.x) local += flags[i] != 0 ? 1 : 0;
    const int64_t total = BlockReduce(storage).Sum(local);
    if (threadIdx.x == 0) chunk_counts[blockIdx.x] = total;
}

__global__ void write_flagged_kernel(
    const uint8_t* __restrict__ flags, int64_t count, int64_t chunk,
    const int64_t* __restrict__ chunk_offsets, int32_t* __restrict__ index, int64_t first_chunk = 0,
    int64_t out_base = 0) {
    using BlockScan = cub::BlockScan<int, kBlock>;
    __shared__ typename BlockScan::TempStorage storage;
    __shared__ int64_t base;
    // the chunks first_chunk, first_chunk + 1, ... (one block each), written from out_base of the index
    const int64_t chunk_index = first_chunk + static_cast<int64_t>(blockIdx.x);
    const int64_t begin = chunk_index * chunk;
    const int64_t end = begin + chunk < count ? begin + chunk : count;
    if (threadIdx.x == 0) base = chunk_offsets[chunk_index] - out_base;
    __syncthreads();
    for (int64_t tile = begin; tile < end; tile += blockDim.x) {
        const int64_t i = tile + threadIdx.x;
        const int flag = i < end && flags[i] != 0 ? 1 : 0;
        int position = 0;
        int tile_total = 0;
        BlockScan(storage).ExclusiveSum(flag, position, tile_total);
        if (flag) index[base + position] = static_cast<int32_t>(i);
        __syncthreads();
        if (threadIdx.x == 0) base += tile_total;
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// DPI on the selected edges only. An edge i -> j is kept when
// TE(i -> j) >= max(0, max_k min(A[i][k], A[k][j])) + trim_threshold, A the
// selected TE values (0 for an unselected pair), as dpi_flags_kernel
// evaluates it on the dense adjacency. Only mediators with A[i][k] above the
// running maximum can raise it, so the out-edges of i are visited in
// descending order of their value until one is at most that maximum, and
// A[k][j] is found by a binary search among the sorted edge keys. min and max
// are exact, so the maximum and the kept edges are those of the dense
// evaluation; memory O(edges) instead of n^2 floats.
// ---------------------------------------------------------------------------

__global__ void selected_edges_kernel(
    const int32_t* __restrict__ selected_ids,
    const float* __restrict__ te,
    const int32_t* __restrict__ source_ids,
    int n_vars,
    int n_sources,
    int64_t count,
    int32_t* __restrict__ sources,
    int32_t* __restrict__ targets,
    float* __restrict__ values) {
    for (int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         e < count;
         e += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int source = 0;
        int target = 0;
        const int64_t pair_id = static_cast<int64_t>(selected_ids[e]);
        pair_to_variables(pair_id, n_vars, source_ids, n_sources, source, target);
        sources[e] = source;
        targets[e] = target;
        values[e] = te[pair_id];
    }
}

__global__ void out_rows_kernel(
    const uint64_t* __restrict__ sorted_out_keys, int64_t count, int32_t* __restrict__ row_begin,
    int32_t* __restrict__ row_end) {
    for (int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         e < count;
         e += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int source = static_cast<int>(sorted_out_keys[e] >> 32);
        if (e == 0 || static_cast<int>(sorted_out_keys[e - 1] >> 32) != source) row_begin[source] = static_cast<int32_t>(e);
        if (e == count - 1 || static_cast<int>(sorted_out_keys[e + 1] >> 32) != source) row_end[source] = static_cast<int32_t>(e + 1);
    }
}


// ---------------------------------------------------------------------------
// DPI as an existence test. With finite edge values and fl(x) = float32(x + t)
// (t the float32 trim threshold, x + t rounded once), the rule "keep i -> j
// (value v) when v >= fl(max(0, max_k min(TE(i -> k), TE(k -> j))))", TE zero
// for a pair that is not an edge, removes the edge exactly when
//   fl(0) > v, or some k has edges i -> k and k -> j with fl(TE(i -> k)) > v
//   and fl(TE(k -> j)) > v,
// because x -> fl(x) does not decrease, so fl(max(..)) = max(fl(..)) and
// fl(min(a, b)) = min(fl(a), fl(b)); a non-edge (TE 0) or a value <= 0 can only
// meet the condition when fl(0) > v. The mediators that can meet it are a
// leading run of the out-edges of i and of the in-edges of j sorted by value
// in descending order; the shorter run is scanned with a lookup of the other
// edge and the scan stops at the first mediator that removes the edge.
// ---------------------------------------------------------------------------

// Increasing in x for finite floats (-0 before +0).
__device__ __forceinline__ uint32_t float_order_key(float x) {
    const uint32_t bits = __float_as_uint(x);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__global__ void dpi_keys_kernel(
    const int32_t* __restrict__ sources, const int32_t* __restrict__ targets, const float* __restrict__ values,
    int64_t count, uint64_t* __restrict__ lookup_keys, uint64_t* __restrict__ out_keys,
    uint64_t* __restrict__ in_keys, int32_t* __restrict__ index) {
    for (int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         e < count;
         e += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const uint64_t i = static_cast<uint32_t>(sources[e]);
        const uint64_t j = static_cast<uint32_t>(targets[e]);
        const uint64_t descending = ~float_order_key(values[e]);
        lookup_keys[e] = (i << 32) | j;
        out_keys[e] = (i << 32) | descending;
        in_keys[e] = (j << 32) | descending;
        index[e] = static_cast<int32_t>(e);
    }
}

__global__ void dpi_gather_kernel(
    const int32_t* __restrict__ order, const int32_t* __restrict__ ends, const float* __restrict__ values,
    int64_t count, int32_t* __restrict__ out_ends, float* __restrict__ out_values) {
    for (int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         e < count;
         e += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        out_ends[e] = ends[order[e]];
        out_values[e] = values[order[e]];
    }
}

// Leading entries of values[lo, hi) (descending) with fl(x) > v.
__device__ __forceinline__ int dpi_run(const float* __restrict__ values, int lo, int hi, float t, float v) {
    int a = lo;
    int b = hi;
    while (a < b) {
        const int m = a + ((b - a) >> 1);
        if (__fadd_rn(values[m], t) > v) a = m + 1; else b = m;
    }
    return a - lo;
}

// The value of edge row -> column (the row's entries sorted by column), or false when it is not an edge.
__device__ __forceinline__ bool dpi_lookup(
    const int32_t* __restrict__ begin, const int32_t* __restrict__ end, const int32_t* __restrict__ columns,
    const float* __restrict__ values, int row, int column, float& value) {
    int a = begin[row];
    int b = end[row];
    while (a < b) {
        const int m = a + ((b - a) >> 1);
        if (columns[m] < column) a = m + 1; else b = m;
    }
    if (a < end[row] && columns[a] == column) {
        value = values[a];
        return true;
    }
    return false;
}

struct DpiLists {
    const int32_t* out_begin; const int32_t* out_end; const int32_t* out_targets; const float* out_values;
    const int32_t* in_begin; const int32_t* in_end; const int32_t* in_sources; const float* in_values;
    const int32_t* row_begin; const int32_t* row_end; const int32_t* row_targets; const float* row_values;
};

// removed[e] = 1 when the rule removes edge e. counters (optional): sums over the edges of the leading out-runs,
// in-runs, their minima, and the mediators visited.
__global__ void dpi_existence_kernel(
    const int32_t* __restrict__ sources, const int32_t* __restrict__ targets, const float* __restrict__ values,
    int64_t count, float t, DpiLists lists, uint8_t* __restrict__ removed,
    unsigned long long* __restrict__ counters, bool accumulate = false) {
    unsigned long long sum_out = 0, sum_in = 0, sum_min = 0, sum_visited = 0;
    for (int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         e < count;
         e += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int i = sources[e];
        const int j = targets[e];
        const float v = values[e];
        bool gone = __fadd_rn(0.0f, t) > v || isnan(v);
        if (!gone) {
            const int ob = lists.out_begin[i];
            const int ib = lists.in_begin[j];
            const int c_out = dpi_run(lists.out_values, ob, lists.out_end[i], t, v);
            const int c_in = dpi_run(lists.in_values, ib, lists.in_end[j], t, v);
            int visited = 0;
            float other = 0.0f;
            if (c_out <= c_in) {
                for (int m = ob; m < ob + c_out && !gone; ++m) {
                    ++visited;
                    gone = dpi_lookup(lists.row_begin, lists.row_end, lists.row_targets, lists.row_values,
                                      lists.out_targets[m], j, other) && __fadd_rn(other, t) > v;
                }
            } else {
                for (int m = ib; m < ib + c_in && !gone; ++m) {
                    ++visited;
                    gone = dpi_lookup(lists.row_begin, lists.row_end, lists.row_targets, lists.row_values,
                                      i, lists.in_sources[m], other) && __fadd_rn(other, t) > v;
                }
            }
            sum_out += c_out;
            sum_in += c_in;
            sum_min += min(c_out, c_in);
            sum_visited += visited;
        }
        // with accumulate (a pass over a range of the mediators) only the removals are written: the flags of
        // the passes OR-combine
        if (!accumulate || gone) removed[e] = gone ? 1 : 0;
    }
    if (counters != nullptr) {
        atomicAdd(&counters[0], sum_out);
        atomicAdd(&counters[1], sum_in);
        atomicAdd(&counters[2], sum_min);
        atomicAdd(&counters[3], sum_visited);
    }
}

// Operation count of the earlier native evaluation, for the statistics only: the out-edges of i in descending
// order while their value is above the running maximum of min(TE(i -> k), TE(k -> j)), each with a lookup.
__global__ void dpi_scan_count_kernel(
    const int32_t* __restrict__ sources, const int32_t* __restrict__ targets, int64_t count, DpiLists lists,
    unsigned long long* __restrict__ counter) {
    unsigned long long scanned = 0;
    for (int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         e < count;
         e += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int i = sources[e];
        const int j = targets[e];
        float indirect = 0.0f;
        for (int m = lists.out_begin[i]; m < lists.out_end[i]; ++m) {
            const float first = lists.out_values[m];
            if (!(first > indirect)) break;
            ++scanned;
            float second = 0.0f;
            if (!dpi_lookup(lists.row_begin, lists.row_end, lists.row_targets, lists.row_values,
                            lists.out_targets[m], j, second)) second = 0.0f;
            indirect = fmaxf(indirect, fminf(first, second));
        }
    }
    atomicAdd(counter, scanned);
}

__global__ void dpi_clear_flags_kernel(
    const uint8_t* __restrict__ removed, const int32_t* __restrict__ selected_ids, int64_t count,
    uint8_t* __restrict__ flags) {
    for (int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         e < count;
         e += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        if (removed[e]) flags[selected_ids[e]] = 0;
    }
}

// ---------------------------------------------------------------------------
// DPI in passes over ranges of the mediators (when the lists of every edge do not fit the device). The existence
// test of an edge i -> j asks for one mediator k with edges i -> k and k -> j (dpi_existence_kernel), an OR over
// the mediators: a pass evaluates it for the mediators k0 <= k < k1 with the out-list of the edges i -> k, the
// in-list of the edges k -> j and the lookup list of the edges with a source or a target in the range (every edge
// that a scan of the range looks up), and the passes OR-combine their removals. The edges are read a chunk at a
// time, so no list or key array of every edge is made.
// ---------------------------------------------------------------------------

__global__ void dpi_degree_kernel(
    const int32_t* __restrict__ sources, const int32_t* __restrict__ targets, int64_t count,
    unsigned int* __restrict__ out_degree, unsigned int* __restrict__ in_degree) {
    for (int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         e < count;
         e += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        atomicAdd(out_degree + sources[e], 1u);
        atomicAdd(in_degree + targets[e], 1u);
    }
}

// The entries of one list of the mediator range [k0, k1) among the edges of a chunk: kind 0 the out-list (edges
// i -> k: key i and the value descending, end k), kind 1 the in-list (edges k -> j: key j and the value descending,
// end k), kind 2 the lookup list (edges with the source or the target in the range: key source and target, end the
// target). The keys are those of dpi_keys_kernel; the payload holds the end (high 32 bits) and the bits of the value.
// The entries go to the positions of a cursor in any order (the list is sorted after; entries of equal keys differ
// only in their end, which the test does not order).
__global__ void dpi_range_entries_kernel(
    const int32_t* __restrict__ sources, const int32_t* __restrict__ targets, const float* __restrict__ values,
    int64_t count, int k0, int k1, int kind, uint64_t* __restrict__ keys, uint64_t* __restrict__ payload,
    unsigned long long* __restrict__ cursor) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const unsigned lane = threadIdx.x & 31;
    for (int64_t start = static_cast<int64_t>(blockIdx.x) * blockDim.x; start < count; start += stride) {
        const int64_t e = start + threadIdx.x;
        bool hit = false;
        uint64_t key = 0;
        uint64_t load = 0;
        if (e < count) {
            const uint64_t i = static_cast<uint32_t>(sources[e]);
            const uint64_t j = static_cast<uint32_t>(targets[e]);
            const float v = values[e];
            const uint64_t descending = ~float_order_key(v);
            const uint64_t bits = __float_as_uint(v);
            const bool source_in = sources[e] >= k0 && sources[e] < k1;
            const bool target_in = targets[e] >= k0 && targets[e] < k1;
            if (kind == 0) {
                hit = target_in;
                key = (i << 32) | descending;
                load = (j << 32) | bits;
            } else if (kind == 1) {
                hit = source_in;
                key = (j << 32) | descending;
                load = (i << 32) | bits;
            } else {
                hit = source_in || target_in;
                key = (i << 32) | j;
                load = (j << 32) | bits;
            }
        }
        const unsigned take = __ballot_sync(0xffffffffu, hit);
        if (take == 0) continue;
        const int leader = __ffs(take) - 1;
        unsigned long long base = 0;
        if (static_cast<int>(lane) == leader) base = atomicAdd(cursor, static_cast<unsigned long long>(__popc(take)));
        base = __shfl_sync(0xffffffffu, base, leader);
        if (hit) {
            const unsigned long long at = base + __popc(take & ((1u << lane) - 1u));
            keys[at] = key;
            payload[at] = load;
        }
    }
}

__global__ void dpi_list_kernel(
    const uint64_t* __restrict__ payload, int64_t count, int32_t* __restrict__ ends, float* __restrict__ values) {
    for (int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         e < count;
         e += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        ends[e] = static_cast<int32_t>(payload[e] >> 32);
        values[e] = __uint_as_float(static_cast<uint32_t>(payload[e]));
    }
}

template <typename Index>
__global__ void dpi_stage_kernel(
    const Index* __restrict__ sources, const Index* __restrict__ targets, int64_t count,
    int32_t* __restrict__ out_sources, int32_t* __restrict__ out_targets) {
    for (int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         e < count;
         e += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        out_sources[e] = static_cast<int32_t>(sources[e]);
        out_targets[e] = static_cast<int32_t>(targets[e]);
    }
}

// The flagged pairs (nonzero flag) of the pairs first .. first + count - 1 as edges, at the positions of a cursor.
__global__ void dpi_stage_flagged_kernel(
    const uint8_t* __restrict__ flags, int64_t first, int64_t count, const float* __restrict__ te,
    const int32_t* __restrict__ source_ids, int n_vars, int n_sources, int32_t* __restrict__ sources,
    int32_t* __restrict__ targets, float* __restrict__ values, int64_t* __restrict__ pair_ids,
    unsigned long long* __restrict__ cursor) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const unsigned lane = threadIdx.x & 31;
    for (int64_t start = static_cast<int64_t>(blockIdx.x) * blockDim.x; start < count; start += stride) {
        const int64_t local = start + threadIdx.x;
        const bool hit = local < count && flags[first + local] != 0;
        const unsigned take = __ballot_sync(0xffffffffu, hit);
        if (take == 0) continue;
        const int leader = __ffs(take) - 1;
        unsigned long long base = 0;
        if (static_cast<int>(lane) == leader) base = atomicAdd(cursor, static_cast<unsigned long long>(__popc(take)));
        base = __shfl_sync(0xffffffffu, base, leader);
        if (hit) {
            const unsigned long long at = base + __popc(take & ((1u << lane) - 1u));
            const int64_t pair_id = first + local;
            int source = 0;
            int target = 0;
            pair_to_variables(pair_id, n_vars, source_ids, n_sources, source, target);
            sources[at] = source;
            targets[at] = target;
            values[at] = te[pair_id];
            pair_ids[at] = pair_id;
        }
    }
}

// The flag 2 marks a flagged pair that a pass removes (it stays an edge of the later passes).
__global__ void dpi_mark_flags_kernel(
    const uint8_t* __restrict__ removed, const int64_t* __restrict__ pair_ids, int64_t count,
    uint8_t* __restrict__ flags) {
    for (int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         e < count;
         e += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        if (removed[e]) flags[pair_ids[e]] = 2;
    }
}

__global__ void dpi_keep_flags_kernel(uint8_t* __restrict__ flags, int64_t count) {
    for (int64_t p = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         p < count;
         p += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        if (flags[p] == 2) flags[p] = 0;
    }
}

__global__ void gather_edges_kernel(
    const int32_t* __restrict__ selected_ids,
    int32_t* __restrict__ sources,
    int32_t* __restrict__ targets,
    float* __restrict__ values,
    const float* __restrict__ te,
    const int32_t* __restrict__ source_ids,
    int n_vars,
    int n_sources,
    int64_t count) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        int source = 0;
        int target = 0;
        const int64_t pair_id = static_cast<int64_t>(selected_ids[index]);
        pair_to_variables(pair_id, n_vars, source_ids, n_sources, source, target);
        sources[index] = source;
        targets[index] = target;
        values[index] = te[pair_id];
    }
}

int launch_grid(int64_t count) {
    return static_cast<int>(std::min<int64_t>((count + kBlock - 1) / kBlock, 65535));
}

template <class T>
T maximum_host(
    const DeviceBuffer<T>& values,
    int count,
    cudaStream_t stream,
    bool device_workflow = false) {
    if (!device_workflow) {
        std::vector<T> host(count);
        TENEX_CUDA_CHECK(cudaMemcpyAsync(host.data(), values.get(), host.size() * sizeof(T),
                                        cudaMemcpyDeviceToHost, stream));
        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
        return *std::max_element(host.begin(), host.end());
    }
    DeviceBuffer<T> maximum(1);
    size_t bytes = 0;
    TENEX_CUDA_CHECK(cub::DeviceReduce::Max(nullptr, bytes, values.get(), maximum.get(), count, stream));
    DeviceBuffer<uint8_t> workspace(bytes);
    TENEX_CUDA_CHECK(cub::DeviceReduce::Max(workspace.get(), bytes, values.get(), maximum.get(), count, stream));
    T host = 0;
    TENEX_CUDA_CHECK(cudaMemcpyAsync(&host, maximum.get(), sizeof(T), cudaMemcpyDeviceToHost, stream));
    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    return host;
}

// Genes of a group of the dense remap: as many of `count` genes as the plannable memory holds mapping rows of
// `gene_bytes` for, in one allocation (one at least). The test hook binning_group_genes sets the group
// size.
int mapping_group_genes(int count, size_t gene_bytes) {
    const char* forced = tenex_hooks::get("binning_group_genes");
    if (forced != nullptr && forced[0] != '\0') return std::max(1, std::min(count, std::atoi(forced)));
    const auto rows = [&](int64_t genes) { return std::vector<size_t>{static_cast<size_t>(genes) * gene_bytes}; };
    return static_cast<int>(fitting_items(count, count, plannable_for(rows(count)), rows));
}

// The largest of `count` int32 values on the device.
int maximum_host_range(const int32_t* values, int count, cudaStream_t stream) {
    std::vector<int32_t> host(static_cast<size_t>(count));
    TENEX_CUDA_CHECK(cudaMemcpyAsync(host.data(), values, static_cast<size_t>(count) * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, stream));
    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    return *std::max_element(host.begin(), host.end());
}

int safe_bin_count(size_t shared_memory, int warps) {
    int safe = 1;
    for (int bins = 1; bins < 4096; ++bins) {
        const size_t bytes = static_cast<size_t>(
            bins * bins * bins + bins * bins + bins * bins + bins + warps) * sizeof(float);
        if (bytes > shared_memory) break;
        safe = bins;
    }
    return safe;
}

size_t pair_shared_bytes(int target_bins, int source_bins, int warps) {
    const uint64_t bt = static_cast<uint64_t>(target_bins);
    const uint64_t bs = static_cast<uint64_t>(source_bins);
    if (bt == 0 || bs == 0 || bt > std::numeric_limits<uint64_t>::max() / bt) {
        return std::numeric_limits<size_t>::max();
    }
    const uint64_t bt2 = bt * bt;
    if (bt2 > std::numeric_limits<uint64_t>::max() / bs ||
        bt > std::numeric_limits<uint64_t>::max() / bs) {
        return std::numeric_limits<size_t>::max();
    }
    const uint64_t count3 = bt2 * bs;
    const uint64_t btbs = bt * bs;
    uint64_t cells = count3;
    for (uint64_t term : {bt2, btbs, bt, static_cast<uint64_t>(warps)}) {
        if (cells > std::numeric_limits<uint64_t>::max() - term) {
            return std::numeric_limits<size_t>::max();
        }
        cells += term;
    }
    if (cells > std::numeric_limits<size_t>::max() / sizeof(float)) {
        return std::numeric_limits<size_t>::max();
    }
    return static_cast<size_t>(cells) * sizeof(float);
}

// The shared memory per block that sets the order of the TE sums of the histogram kernels: the opt-in limit of
// compute capability 8.6, 8.9 and 12.0 (99 KB). Whether the all-pairs plan takes the Full-SMEM layout and which pairs
// replay the block of the shared-memory kernels or that of the global-memory kernel follow from it on every GPU, so a
// pinned setting gives the same bits everywhere; the shared memory of the GPU only decides where the counts of a pair
// are kept (shared memory, or a global workspace with the same order).
constexpr size_t kOrderSharedBytes = 101376;

// The bytes that the hook shared_memory_limit requests for CUDA device `device` (0: no request). The value is a size in
// bytes, or entries "<device>:<bytes>" for distinct devices separated by commas, in decimal digits of at most
// 2^64 - 1. Another value raises std::invalid_argument (a ValueError) that names the variable. The syntax and the
// error are those of tenex.kernels.device_shared_limit, which reads the variable for backend="torch".
unsigned long long shared_memory_limit_request(const std::string& value, int device) {
    const std::invalid_argument error(
        "the hook shared_memory_limit must be a size in bytes or entries \"<device>:<bytes>\" for distinct devices "
        "separated by commas, in decimal digits; got '" + value + "'");
    const auto number = [&](size_t begin, size_t end) {
        if (begin >= end) throw error;
        constexpr unsigned long long kMaximum = std::numeric_limits<unsigned long long>::max();
        unsigned long long result = 0;
        for (size_t index = begin; index < end; ++index) {
            const char character = value[index];
            if (character < '0' || character > '9') throw error;
            const unsigned long long digit = static_cast<unsigned long long>(character - '0');
            if (result > (kMaximum - digit) / 10) throw error;
            result = result * 10 + digit;
        }
        return result;
    };
    if (value.find(':') == std::string::npos) return number(0, value.size());
    unsigned long long requested = 0;
    std::set<unsigned long long> devices;
    for (size_t begin = 0;;) {
        const size_t comma = value.find(',', begin);
        const size_t end = comma == std::string::npos ? value.size() : comma;
        const size_t colon = value.find(':', begin);
        if (colon == std::string::npos || colon >= end) throw error;
        const unsigned long long index = number(begin, colon);
        const unsigned long long size = number(colon + 1, end);
        if (!devices.insert(index).second) throw error;
        if (device >= 0 && index == static_cast<unsigned long long>(device)) requested = size;
        if (comma == std::string::npos) break;
        begin = comma + 1;
    }
    return requested;
}

// The shared memory per block of a GPU for the histogram plans. The test hook shared_memory_limit (bytes) lowers it, so
// that one GPU stands for a GPU with less shared memory in the tests. The default coarsening limit (bin_max_dev)
// follows the lowered size as on such a GPU, so the values of the default mode change with it. With coarsening=False or
// with bin_max_fix no value changes. Entries "<device>:<bytes>" separated by commas lower it for single devices (CUDA
// device numbers of the process, the current device of the calling thread), so that two GPUs stand for GPUs of
// different shared memory. A size of 0 lowers nothing, and an empty value is no setting.
size_t device_shared_limit(const cudaDeviceProp& properties) {
    size_t limit = properties.sharedMemPerBlockOptin > 0 ? properties.sharedMemPerBlockOptin
                                                          : properties.sharedMemPerBlock;
    const char* value = tenex_hooks::get("shared_memory_limit");
    if (value != nullptr && *value != '\0') {
        int current = -1;
        if (std::strchr(value, ':') != nullptr) TENEX_CUDA_CHECK(cudaGetDevice(&current));
        const unsigned long long requested = shared_memory_limit_request(value, current);
        if (requested > 0 && requested < limit) limit = static_cast<size_t>(requested);
    }
    return limit;
}

struct PairWorkspaceSize {
    int64_t count3;
    int64_t marginals;
    size_t bytes;
};

PairWorkspaceSize pair_workspace_size(int target_bins, int source_bins) {
    const int64_t bt = target_bins;
    const int64_t bs = source_bins;
    if (bt <= 0 || bs <= 0 || bt > std::numeric_limits<int64_t>::max() / bt) {
        throw std::overflow_error("exact pair workspace size overflow");
    }
    const int64_t bt2 = bt * bt;
    if (bt2 > std::numeric_limits<int64_t>::max() / bs ||
        bt > std::numeric_limits<int64_t>::max() / bs) {
        throw std::overflow_error("exact pair workspace size overflow");
    }
    const int64_t count3 = bt2 * bs;
    const int64_t btbs = bt * bs;
    if (bt2 > std::numeric_limits<int64_t>::max() - btbs ||
        bt2 + btbs > std::numeric_limits<int64_t>::max() - bt) {
        throw std::overflow_error("exact pair workspace size overflow");
    }
    const int64_t marginals = bt2 + btbs + bt;
    if (static_cast<uint64_t>(count3) >
            std::numeric_limits<size_t>::max() / sizeof(int32_t) ||
        static_cast<uint64_t>(marginals) >
            std::numeric_limits<size_t>::max() / sizeof(float)) {
        throw std::overflow_error("exact pair workspace size overflow");
    }
    const size_t count3_bytes = static_cast<size_t>(count3) * sizeof(int32_t);
    const size_t marginal_bytes = static_cast<size_t>(marginals) * sizeof(float);
    if (count3_bytes > std::numeric_limits<size_t>::max() - marginal_bytes) {
        throw std::overflow_error("exact pair workspace size overflow");
    }
    return PairWorkspaceSize{count3, marginals, count3_bytes + marginal_bytes};
}

void pair_to_variables_host(
    int64_t pair_id,
    int n_vars,
    const std::vector<int32_t>& source_ids,
    int& source,
    int& target) {
    const int nm1 = n_vars - 1;
    if (source_ids.empty()) {
        target = static_cast<int>(pair_id / nm1);
        source = static_cast<int>(pair_id % nm1);
        if (source >= target) ++source;
    } else {
        const int source_slot = static_cast<int>(pair_id / nm1);
        source = source_ids[source_slot];
        target = static_cast<int>(pair_id % nm1);
        if (target >= source) ++target;
    }
}

// Host memory without initialization for the large arrays of the streamed pooled test (ordinary pages: on a busy
// host, huge-page allocation and the registration of tens of GB as page-locked memory took longer than the copies
// they would speed up). touch() writes one byte of every page on several threads, so that the copies into the
// array do not stop at a first-touch fault for every page.
struct PlainHostArray {
    explicit PlainHostArray(size_t bytes) : size(bytes), data(bytes != 0 ? new uint8_t[bytes] : nullptr) {}
    void touch() {
        if (size == 0) return;
#if defined(_WIN32)
        const long page_size = 4096;   // (the page of Windows on x64 and ARM64; <windows.h> stays out of this file)
#else
        const long page_size = sysconf(_SC_PAGESIZE);
#endif
        const size_t page = page_size > 0 ? static_cast<size_t>(page_size) : size_t{4096};
        const size_t pages = (size + page - 1) / page;
        size_t workers = static_cast<size_t>(std::max(1u, std::thread::hardware_concurrency()));
        workers = std::min(workers, std::min(size_t{8}, (pages + 65535) / 65536));
        workers = std::max(workers, size_t{1});
        const size_t chunk = (pages + workers - 1) / workers;
        uint8_t* base = data.get();
        const size_t bytes = size;
        auto work = [=](size_t w) {
            for (size_t k = w * chunk; k < std::min(pages, (w + 1) * chunk); ++k) base[std::min(bytes - 1, k * page)] = 0;
        };
        std::vector<std::thread> threads;
        const tenex_threads::JoinOnExit joined_threads(threads);
        for (size_t w = 1; w < workers; ++w) tenex_threads::start(threads, work, w);
        work(0);
        tenex_threads::join_all(threads);
    }
    size_t size;
    std::unique_ptr<uint8_t[]> data;
};

// destination[index[j]] = values[j] for j < count (distinct indices), on several host threads.
void scatter_host_values(const float* values, const int32_t* index, int64_t count, float* destination) {
    const int64_t workers = std::max<int64_t>(1, std::min<int64_t>(
        {static_cast<int64_t>(std::max(1u, std::thread::hardware_concurrency())), 16, (count + (1 << 20) - 1) >> 20}));
    const int64_t chunk = (count + workers - 1) / workers;
    std::vector<std::thread> threads;
    const tenex_threads::JoinOnExit joined_threads(threads);
    for (int64_t w = 1; w < workers; ++w) {
        tenex_threads::start(threads, [=] {
            const int64_t stop = std::min(count, (w + 1) * chunk);
            for (int64_t j = w * chunk; j < stop; ++j) destination[index[j]] = values[j];
        });
    }
    for (int64_t j = 0; j < std::min(count, chunk); ++j) destination[index[j]] = values[j];
    tenex_threads::join_all(threads);
}

// The dense host outputs of the streamed pooled test from the host pair values: matrices[k][s * n + t] =
// values[k][pair of s -> t], and fill[k] on the diagonal and in the rows of non-sources (the values and fill of
// assemble_te_kernel). Every entry is written once, by blocks of 64 x 64 entries (all pairs: a blocked transpose
// of the target-major pair values) or by rows (with sources: source-major pair values), with each host thread
// owning whole rows.
void assemble_host_matrices(
    const std::vector<const float*>& values,
    const std::vector<float*>& matrices,
    const std::vector<float>& fill,
    int n_vars,
    const std::vector<int32_t>& source_ids) {
    const int64_t n = n_vars;
    const int64_t nm1 = n - 1;
    const size_t outputs = matrices.size();
    constexpr int64_t kTile = 64;
    std::vector<int32_t> slot_of;
    if (!source_ids.empty()) {
        slot_of.assign(static_cast<size_t>(n), -1);
        for (size_t slot = 0; slot < source_ids.size(); ++slot) slot_of[source_ids[slot]] = static_cast<int32_t>(slot);
    }
    const int64_t row_blocks = (n + kTile - 1) / kTile;
    const int64_t workers = std::max<int64_t>(1, std::min<int64_t>(
        {static_cast<int64_t>(std::max(1u, std::thread::hardware_concurrency())), 16, row_blocks}));
    std::atomic<int64_t> next_block{0};
    auto work = [&]() {
        for (int64_t block = next_block++; block < row_blocks; block = next_block++) {
            const int64_t s0 = block * kTile;
            const int64_t s1 = std::min(n, s0 + kTile);
            if (!source_ids.empty()) {
                for (int64_t row = s0; row < s1; ++row) {
                    const int32_t slot = slot_of[row];
                    for (size_t k = 0; k < outputs; ++k) {
                        float* out = matrices[k] + row * n;
                        if (slot < 0) {
                            std::fill(out, out + n, fill[k]);
                            continue;
                        }
                        const float* in = values[k] + static_cast<int64_t>(slot) * nm1;
                        for (int64_t column = 0; column < n; ++column) {
                            out[column] = column == row ? fill[k] : in[column < row ? column : column - 1];
                        }
                    }
                }
                continue;
            }
            for (int64_t t0 = 0; t0 < n; t0 += kTile) {
                const int64_t t1 = std::min(n, t0 + kTile);
                for (size_t k = 0; k < outputs; ++k) {
                    const float* in = values[k];
                    float* out = matrices[k];
                    for (int64_t target = t0; target < t1; ++target) {
                        const float* column_values = in + target * nm1;
                        for (int64_t source = s0; source < s1; ++source) {
                            out[source * n + target] = source == target
                                ? fill[k] : column_values[source < target ? source : source - 1];
                        }
                    }
                }
            }
        }
    };
    std::vector<std::thread> threads;
    const tenex_threads::JoinOnExit joined_threads(threads);
    for (int64_t w = 1; w < workers; ++w) tenex_threads::start(threads, work);
    work();
    tenex_threads::join_all(threads);
}

struct GmemBatch {
    std::vector<int64_t> pair_ids;
    std::vector<int64_t> count3_offsets{0};
    std::vector<int64_t> marginal_offsets{0};
};

struct TeExecutionPlan {
    bool implicit_all_smem = false;
    bool use_full_smem = false;
    int global_bins = 0;
    int64_t n_pairs = 0;
    // Host copies for the class execution (all-pairs shared-memory plans and mixed plans).
    std::vector<int32_t> n_per_var_host;
    std::vector<int32_t> source_ids_host;
    size_t shared_limit = 0;                  // of the GPU: where the arrays of a pair live
    size_t order_limit = kOrderSharedBytes;   // of the order: which block each pair replays
    int warps = 0;
    // A mixed plan that runs by classes: every pair, in shared or global memory, through the class execution
    // (launch_te_classes); the global-memory pairs are then not listed. When the class execution declines a
    // call, launch_te_plan builds the listed plan (the established kernels) in its place.
    bool mixed_classes = false;
    // Some gene has one bin: the pairs of such genes are set to exactly 0 after the TE kernels
    // (clear_one_bin_pairs). False for data without such a gene, which then runs no extra launch.
    bool one_bin_genes = false;
    int64_t gmem_pair_count = 0;
    // Shared-memory pairs of a mixed plan, enumerated by target without a list of every pair: the source slots
    // sorted by their bin count (stable), the first local index of the pairs of each target, and the rank of the
    // slot of each variable in that order (-1 for a variable that is not a source). The pair ids of each launch
    // are generated on the device in chunks of smem_chunk_ids (sized by build_te_plan from the plannable memory).
    int64_t smem_pair_count = 0;
    DeviceBuffer<int64_t> smem_offsets;
    DeviceBuffer<int32_t> smem_order;
    DeviceBuffer<int32_t> smem_rank;
    DeviceBuffer<int64_t> smem_chunk_ids;
    size_t smem_bytes = 0;
    std::vector<GmemBatch> gmem_batches;
    DeviceBuffer<int64_t> gmem_pair_ids;
    DeviceBuffer<int64_t> count3_offsets;
    DeviceBuffer<int64_t> marginal_offsets;
    DeviceBuffer<int32_t> count3_workspace;
    DeviceBuffer<float> marginal_workspace;

    void release_workspaces() {
        smem_offsets.release();
        smem_order.release();
        smem_rank.release();
        smem_chunk_ids.release();
        smem_pair_count = 0;
        gmem_pair_ids.release();
        count3_offsets.release();
        marginal_offsets.release();
        count3_workspace.release();
        marginal_workspace.release();
        gmem_batches.clear();
        gmem_batches.shrink_to_fit();
    }
};

// Pair ids of the local indices first .. first + count - 1 of the shared-memory pairs of a mixed plan (see
// TeExecutionPlan): the target is the last one whose first local index is at most the local index; the k-th
// source of that target is the k-th slot of the sorted order, skipping the slot of the target itself.
__global__ void implicit_pair_ids_kernel(
    const int64_t* __restrict__ offsets,
    const int32_t* __restrict__ order,
    const int32_t* __restrict__ rank,
    const int32_t* __restrict__ source_ids,
    int n_vars,
    int n_sources,
    int64_t first,
    int64_t count,
    int64_t* __restrict__ pair_ids) {
    const int64_t nm1 = n_vars - 1;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < count;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t local = first + index;
        int lo = 0;
        int hi = n_vars;
        while (hi - lo > 1) {
            const int mid = lo + (hi - lo) / 2;
            if (offsets[mid] <= local) lo = mid;
            else hi = mid;
        }
        const int target = lo;
        int64_t k = local - offsets[target];
        const int own = rank[target];
        if (own >= 0 && k >= own) ++k;
        const int slot = order[k];
        if (n_sources == 0) {
            pair_ids[index] = static_cast<int64_t>(target) * nm1 + (slot < target ? slot : slot - 1);
        } else {
            const int source = source_ids[slot];
            pair_ids[index] = static_cast<int64_t>(slot) * nm1 + (target < source ? target : target - 1);
        }
    }
}

// `bytes` in decimal digits grouped by commas (the messages of the plans give exact byte counts).
std::string grouped_bytes(size_t bytes) {
    std::string digits = std::to_string(bytes);
    for (int at = static_cast<int>(digits.size()) - 3; at > 0; at -= 3) digits.insert(static_cast<size_t>(at), ",");
    return digits;
}

// The error of a pair whose global workspace exceeds the memory of the device (a property of the GPU model).
std::string pair_beyond_device_message(int target_bins, int source_bins, size_t pair_bytes, size_t total_bytes) {
    const auto gigabytes = [](size_t bytes) {
        return std::to_string(static_cast<int64_t>(static_cast<double>(bytes) / 1e9 * 10.0 + 0.5) / 10) + "." +
               std::to_string(static_cast<int64_t>(static_cast<double>(bytes) / 1e9 * 10.0 + 0.5) % 10);
    };
    return "the pair of a target gene with " + std::to_string(target_bins) + " bins and a source gene with " +
        std::to_string(source_bins) + " bins needs " + gigabytes(pair_bytes) +
        " GB of workspace (target bins^2 x source bins x 4 bytes and its marginals), more than the " +
        gigabytes(total_bytes) + " GB of the device. coarsening=True (the default) or bin_max_fix bound the "
        "bins of every gene (FSBW-I without them gives a gene up to 2 T - 1 bins).";
}

// The error of a pair whose global workspace fits the device but not the memory that a plan can take now: `need` is
// what the plan compares with `allowed` (the workspace of the pair with the arrays of its launch, in whole pages).
std::string pair_above_plannable_message(int target_bins, int source_bins, size_t need, size_t allowed,
                                         size_t free_bytes, size_t total_bytes) {
    // (in the wording of the call, with what it holds)
    return call_refusal(
               "the pair of a target gene with " + std::to_string(target_bins) + " bins and a source gene with " +
                   std::to_string(source_bins) + " bins",
               need, allowed,
               " for its workspace in global memory and the arrays of its launch (" + grouped_bytes(free_bytes) +
                   " bytes free on the device now, " +
                   grouped_bytes(total_bytes) + " bytes in total)") +
        ". Memory held on the device by this process (for example the PyTorch cache and results kept on the device) "
        "and by other processes is not free: run again when more memory is free, or bound the bins of every gene "
        "with coarsening=True (the default) or bin_max_fix.";
}

TeExecutionPlan build_te_plan(
    const std::vector<int32_t>& n_per_var,
    int n_vars,
    const std::vector<int32_t>& source_ids,
    int64_t n_pairs,
    size_t shared_limit,
    int warps,
    bool use_full_smem,
    cudaStream_t stream,
    bool mixed_classes = false,
    const std::vector<size_t>& later = std::vector<size_t>(),
    int plan_bins = 0) {
    TeExecutionPlan plan;
    plan.n_pairs = n_pairs;
    plan.warps = warps;
    plan.shared_limit = shared_limit;
    plan.one_bin_genes = *std::min_element(n_per_var.begin(), n_per_var.end()) <= 1;
    // The plan (all pairs in shared memory or a mixed plan, and the split of a mixed plan) follows the order limit,
    // not the shared memory of this GPU (kOrderSharedBytes). plan_bins: the largest bin count of the whole run when
    // these genes are a tile of it, so that the plan of the tile is the plan of the run.
    const size_t order_limit = plan.order_limit;
    const int global_maximum = std::max(plan_bins, *std::max_element(
        n_per_var.begin(), n_per_var.end()));
    plan.global_bins = global_maximum;
    const size_t global_required = pair_shared_bytes(
        global_maximum, global_maximum, warps);
    if (global_required <= order_limit) {
        plan.implicit_all_smem = true;
        plan.use_full_smem = use_full_smem;
        plan.smem_bytes = global_required;
        plan.n_per_var_host = n_per_var;
        plan.source_ids_host = source_ids;
        return plan;
    }
    // Mixed plan. pair_shared_bytes grows with both bin counts, so with the source slots sorted by bin count the
    // shared-memory sources of a target are a prefix of that order (its own slot excluded) and the global-memory
    // sources the rest: O(n log n) host work and O(n) memory for the shared-memory pairs instead of a loop and an
    // id list over every pair. The global-memory pairs are listed in ascending pair id (as before), each group of
    // one source slot or target either by a scan of the bin counts (a group with at least n / 8 pairs) or from its
    // part of the sorted order: O(n log n + global-memory pairs) in all.
    const bool all_sources = source_ids.empty();
    const int n_slots = all_sources ? n_vars : static_cast<int>(source_ids.size());
    const int64_t nm1 = n_vars - 1;
    auto variable_of = [&](int32_t slot) { return all_sources ? slot : source_ids[slot]; };
    const int max_bins = *std::max_element(n_per_var.begin(), n_per_var.end());
    // largest partner bin count that fits with a given bin count, as source (fit_source[bt]) or target (fit_target)
    std::vector<int> fit_source(static_cast<size_t>(max_bins) + 1, 0);
    std::vector<int> fit_target(static_cast<size_t>(max_bins) + 1, 0);
    for (int b = 1; b <= max_bins; ++b) {
        int lo = 0, hi = max_bins;            // largest x in [0, max_bins] with fits(x), fits(0) by convention
        while (lo < hi) {
            const int mid = lo + (hi - lo + 1) / 2;
            if (pair_shared_bytes(b, mid, warps) <= order_limit) lo = mid;
            else hi = mid - 1;
        }
        fit_source[b] = lo;
        lo = 0;
        hi = max_bins;
        while (lo < hi) {
            const int mid = lo + (hi - lo + 1) / 2;
            if (pair_shared_bytes(mid, b, warps) <= order_limit) lo = mid;
            else hi = mid - 1;
        }
        fit_target[b] = lo;
    }
    std::vector<int32_t> order(static_cast<size_t>(n_slots));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        return n_per_var[variable_of(a)] < n_per_var[variable_of(b)];
    });
    std::vector<int32_t> sorted_bins(static_cast<size_t>(n_slots));
    std::vector<int32_t> rank(static_cast<size_t>(n_vars), -1);
    for (int k = 0; k < n_slots; ++k) {
        sorted_bins[k] = n_per_var[variable_of(order[k])];
        rank[variable_of(order[k])] = k;
    }
    std::vector<int64_t> offsets(static_cast<size_t>(n_vars) + 1, 0);
    for (int target = 0; target < n_vars; ++target) {
        const int bt = n_per_var[target];
        const int prefix = static_cast<int>(std::upper_bound(sorted_bins.begin(), sorted_bins.end(),
                                                             fit_source[bt]) - sorted_bins.begin());
        const int own = rank[target];
        const bool own_in_prefix = own >= 0 && own < prefix;
        const int64_t count = prefix - (own_in_prefix ? 1 : 0);
        offsets[target + 1] = offsets[target] + count;
        if (count > 0) {
            const int last = (own_in_prefix && own == prefix - 1) ? prefix - 2 : prefix - 1;
            plan.smem_bytes = std::max(plan.smem_bytes, pair_shared_bytes(bt, sorted_bins[last], warps));
        }
    }
    plan.smem_pair_count = offsets[n_vars];
    const int64_t overflow_count = n_pairs - plan.smem_pair_count;
    plan.gmem_pair_count = overflow_count;
    if (mixed_classes) {
        // The class execution enumerates the pairs itself (O(n) host memory, no global-memory pair lists or
        // workspaces); the counts above serve the reporting.
        plan.mixed_classes = true;
        plan.n_per_var_host = n_per_var;
        plan.source_ids_host = source_ids;
        return plan;
    }
    std::vector<int64_t> overflow;
    overflow.reserve(static_cast<size_t>(std::max<int64_t>(overflow_count, 0)));
    std::vector<int32_t> group;
    if (all_sources) {
        // pair id = target (n - 1) + source slot: by target, sources ascending
        for (int target = 0; target < n_vars; ++target) {
            const int limit = fit_source[n_per_var[target]];
            const int64_t base = static_cast<int64_t>(target) * nm1;
            const int prefix = static_cast<int>(std::upper_bound(sorted_bins.begin(), sorted_bins.end(), limit) -
                                                sorted_bins.begin());
            const int64_t size = n_slots - prefix;
            if (size * 8 >= n_slots) {
                for (int source = 0; source < n_vars; ++source)
                    if (source != target && n_per_var[source] > limit)
                        overflow.push_back(base + (source < target ? source : source - 1));
            } else {
                group.clear();
                for (int k = prefix; k < n_slots; ++k)
                    if (order[k] != target) group.push_back(order[k]);
                std::sort(group.begin(), group.end());
                for (int32_t source : group) overflow.push_back(base + (source < target ? source : source - 1));
            }
        }
    } else {
        // pair id = slot (n - 1) + target: by source slot, targets ascending; targets sorted by bin count
        std::vector<int32_t> targets_by_bins(static_cast<size_t>(n_vars));
        std::iota(targets_by_bins.begin(), targets_by_bins.end(), 0);
        std::stable_sort(targets_by_bins.begin(), targets_by_bins.end(),
                         [&](int32_t a, int32_t b) { return n_per_var[a] < n_per_var[b]; });
        std::vector<int32_t> target_bins(static_cast<size_t>(n_vars));
        for (int k = 0; k < n_vars; ++k) target_bins[k] = n_per_var[targets_by_bins[k]];
        for (int slot = 0; slot < n_slots; ++slot) {
            const int source = source_ids[slot];
            const int limit = fit_target[n_per_var[source]];
            const int64_t base = static_cast<int64_t>(slot) * nm1;
            const int prefix = static_cast<int>(std::upper_bound(target_bins.begin(), target_bins.end(), limit) -
                                                target_bins.begin());
            const int64_t size = n_vars - prefix;
            if (size * 8 >= n_vars) {
                for (int target = 0; target < n_vars; ++target)
                    if (target != source && n_per_var[target] > limit)
                        overflow.push_back(base + (target < source ? target : target - 1));
            } else {
                group.clear();
                for (int k = prefix; k < n_vars; ++k)
                    if (targets_by_bins[k] != source) group.push_back(targets_by_bins[k]);
                std::sort(group.begin(), group.end());
                for (int32_t target : group) overflow.push_back(base + (target < source ? target : target - 1));
            }
        }
    }
    if (static_cast<int64_t>(overflow.size()) != overflow_count) {
        throw std::runtime_error("TE plan: the shared- and global-memory pairs do not cover every pair");
    }
    if (plan.smem_pair_count > 0) {
        plan.smem_offsets.reset(offsets.size());
        plan.smem_order.reset(order.size());
        plan.smem_rank.reset(rank.size());
        TENEX_CUDA_CHECK(cudaMemcpyAsync(plan.smem_offsets.get(), offsets.data(), offsets.size() * sizeof(int64_t),
                                         cudaMemcpyHostToDevice, stream));
        TENEX_CUDA_CHECK(cudaMemcpyAsync(plan.smem_order.get(), order.data(), order.size() * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream));
        TENEX_CUDA_CHECK(cudaMemcpyAsync(plan.smem_rank.get(), rank.data(), rank.size() * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream));
        // the host vectors go out of scope at the end of this function: complete the copies first
        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    // The pair ids of the shared-memory pairs are generated in chunks of the memory that is plannable after the
    // global-memory workspaces (all of them in one chunk when they fit) beside `later`, the allocations of the caller
    // that follow the plan (the pair TE of a run); a chunk is one launch of one block per pair, so it holds at most
    // INT_MAX pairs (the grid size).
    const auto size_chunk_ids = [&]() {
        if (plan.smem_pair_count > 0) {
            const auto ids = [&](int64_t pairs) {
                return joined({static_cast<size_t>(pairs) * sizeof(int64_t)}, later);
            };
            plan.smem_chunk_ids.reset(static_cast<size_t>(fitting_items(
                plan.smem_pair_count, std::numeric_limits<int>::max(), plannable_for(ids(plan.smem_pair_count)),
                ids)));
        }
    };
    if (overflow.empty()) {
        size_chunk_ids();
        return plan;
    }

    size_t free_bytes = 0;
    size_t total_bytes = 0;
    TENEX_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    int64_t total_count3 = 0;
    int64_t total_marginals = 0;
    int64_t pair_count3 = 0;            // the most counts and the most marginals of one pair
    int64_t pair_marginals = 0;
    PairWorkspaceSize largest{0, 0, 0};
    int largest_target_bins = 0;
    int largest_source_bins = 0;
    for (int64_t pair_id : overflow) {
        int source = 0;
        int target = 0;
        pair_to_variables_host(pair_id, n_vars, source_ids, source, target);
        const PairWorkspaceSize size = pair_workspace_size(
            n_per_var[target], n_per_var[source]);
        total_count3 += size.count3;
        total_marginals += size.marginals;
        pair_count3 = std::max(pair_count3, size.count3);
        pair_marginals = std::max(pair_marginals, size.marginals);
        if (size.bytes > largest.bytes) {
            largest = size;
            largest_target_bins = n_per_var[target];
            largest_source_bins = n_per_var[source];
        }
    }
    // A pair whose workspace exceeds the memory of the device (a property of the GPU model, not of its load) cannot
    // run on it. This is known before any TE work.
    if (largest.bytes > total_bytes) {
        throw std::invalid_argument(
            pair_beyond_device_message(largest_target_bins, largest_source_bins, largest.bytes, total_bytes));
    }
    // The allocations of the global-memory pairs in batches of at most `pairs` pairs, `count3` counts and `marginals`
    // marginals (the ids, the offsets of the counts and of the marginals, the counts, the marginals), then the
    // shared-memory pair ids (one at least) and `later`, the allocations of the caller that follow the plan (the pair
    // TE of a run).
    const std::vector<size_t> after = joined(
        plan.smem_pair_count > 0 ? std::vector<size_t>{sizeof(int64_t)} : std::vector<size_t>(), later);
    const auto batch_sizes = [&](int64_t pairs, int64_t count3, int64_t marginals) {
        return joined({static_cast<size_t>(pairs) * sizeof(int64_t), static_cast<size_t>(pairs + 1) * sizeof(int64_t),
                       static_cast<size_t>(pairs + 1) * sizeof(int64_t), static_cast<size_t>(count3) * sizeof(int32_t),
                       static_cast<size_t>(marginals) * sizeof(float)}, after);
    };
    const int64_t n_overflow = static_cast<int64_t>(overflow.size());
    const size_t available = plannable_for(batch_sizes(n_overflow, total_count3, total_marginals));
    // The workspace of the largest pair (with its id and offsets) must fit in the memory that is plannable now. The
    // memory that this process and other processes hold on the GPU sets that amount, so the error names the sizes.
    const size_t least = allocated_bytes(batch_sizes(1, pair_count3, pair_marginals));
    if (least > available) {
        // (the need is the one of the comparison: the workspace of the largest pair with its id and offsets, and the
        // allocations that follow the plan, in whole pages)
        throw RefusedRuntime(pair_above_plannable_message(largest_target_bins, largest_source_bins, least, available,
                                                          free_bytes, total_bytes));
    }
    // The capacities of a batch: the share `scale` (of 2^20) of the pairs, counts and marginals of all global-memory
    // pairs, at least those of any one pair, the largest share whose allocations fit (all pairs in one batch when they
    // fit). A batch is one launch of one block per pair, so it holds at most INT_MAX pairs (the grid size).
    constexpr int64_t kWhole = int64_t{1} << 20;
    const auto capacities = [&](int64_t scale) {
        const auto share = [&](int64_t total) {
            return static_cast<int64_t>((static_cast<tnx_int128>(total) * scale + kWhole - 1) / kWhole);
        };
        return std::array<int64_t, 3>{
            std::min<int64_t>(std::max<int64_t>(share(n_overflow), 1), std::numeric_limits<int>::max()),
            std::max<int64_t>(share(total_count3), pair_count3),
            std::max<int64_t>(share(total_marginals), pair_marginals)};
    };
    const int64_t scale = fitting_items(kWhole, kWhole, available, [&](int64_t scale) {
        const std::array<int64_t, 3> c = capacities(scale);
        return batch_sizes(c[0], c[1], c[2]);
    });
    const std::array<int64_t, 3> capacity = capacities(scale);

    GmemBatch batch;
    int64_t batch_count3 = 0;
    int64_t batch_marginals = 0;
    for (int64_t pair_id : overflow) {
        int source = 0;
        int target = 0;
        pair_to_variables_host(pair_id, n_vars, source_ids, source, target);
        const PairWorkspaceSize size = pair_workspace_size(
            n_per_var[target], n_per_var[source]);
        if (!batch.pair_ids.empty() && (static_cast<int64_t>(batch.pair_ids.size()) + 1 > capacity[0] ||
                                        batch_count3 + size.count3 > capacity[1] ||
                                        batch_marginals + size.marginals > capacity[2])) {
            plan.gmem_batches.push_back(std::move(batch));
            batch = GmemBatch{};
            batch_count3 = 0;
            batch_marginals = 0;
        }
        batch.pair_ids.push_back(pair_id);
        batch.count3_offsets.push_back(batch.count3_offsets.back() + size.count3);
        batch.marginal_offsets.push_back(
            batch.marginal_offsets.back() + size.marginals);
        batch_count3 += size.count3;
        batch_marginals += size.marginals;
    }
    if (!batch.pair_ids.empty()) plan.gmem_batches.push_back(std::move(batch));

    // The buffers hold the largest batch (at most the capacities, whose allocations fit).
    int64_t maximum_pairs = 0;
    int64_t maximum_count3 = 0;
    int64_t maximum_marginals = 0;
    for (const GmemBatch& planned : plan.gmem_batches) {
        maximum_pairs = std::max<int64_t>(maximum_pairs, static_cast<int64_t>(planned.pair_ids.size()));
        maximum_count3 = std::max(maximum_count3, planned.count3_offsets.back());
        maximum_marginals = std::max(maximum_marginals, planned.marginal_offsets.back());
    }
    if (allocated_bytes(batch_sizes(maximum_pairs, maximum_count3, maximum_marginals)) > available) {
        maximum_pairs = capacity[0];
        maximum_count3 = capacity[1];
        maximum_marginals = capacity[2];
    }
    plan.gmem_pair_ids.reset(static_cast<size_t>(maximum_pairs));
    plan.count3_offsets.reset(static_cast<size_t>(maximum_pairs) + 1);
    plan.marginal_offsets.reset(static_cast<size_t>(maximum_pairs) + 1);
    plan.count3_workspace.reset(static_cast<size_t>(maximum_count3));
    plan.marginal_workspace.reset(static_cast<size_t>(maximum_marginals));
    size_chunk_ids();
    return plan;
}

// ---------------------------------------------------------------------------
// Class execution of the all-pairs shared-memory plan. It gives the same bits
// as full_smem_te_kernel / adaptive_te_kernel: every count is an exact integer,
// and the TE sum of each pair visits its nonzero cells in the order of the
// threads of the established kernels, followed by their reduction tree.
//   * The most frequent bin of each source over the present positions is not
//     counted. Its column follows exactly from the target pair marginal:
//     count3[a, d] = count2a(a) - sum_{c != d} count3[a, c].
//   * The target pair marginal, count1 and the occupied (future, past) rows of
//     a target are built once; counts are kept only for the occupied rows.
//   * One launch for each (target class, source class), with P <= 256 threads
//     per block replaying the TE loop of a block of V = te_block_size threads.
//   * A block takes one target and up to kClassSources sources.
//   * Per pair, one pass over the occupied rows (a group of lanes per row) derives the dominant column, adds the
//     (past, source) marginal and marks the nonzero cells in one bit mask per replayed thread; the TE sum of
//     replayed thread v then visits exactly its nonzero cells v + k V in increasing k, which are the cells with
//     a term in the established loop, in the same order. The sum resets each visited cell, so count3 needs no
//     clearing between pairs.
// The test hook histogram_te=established selects the single launch of the established kernels. The position lists
// follow the device memory available to the call (passes of sources when they do not all fit); the hook
// histogram_list_bound_mb sets their bytes for the tests (0 allowed; the result depends on neither).

// floor(n / d) for 0 <= n < 2^16 and 1 <= d <= 256, from m = ceil(2^24 / d): n m / 2^24 exceeds n / d by less
// than n / 2^24 < 1 / 256 <= 1 / d, which never reaches the next integer.
__device__ __forceinline__ int small_quotient(int n, unsigned int m) {
    return static_cast<int>((static_cast<unsigned long long>(static_cast<unsigned int>(n)) * m) >> 24);
}

__host__ __device__ __forceinline__ unsigned int small_divisor_multiplier(int d) {
    return static_cast<unsigned int>(((1u << 24) + static_cast<unsigned int>(d) - 1u) / static_cast<unsigned int>(d));
}

constexpr int kClassSources = 32;
constexpr int64_t kClassExactLimit = 1LL << 24;
// Rows of the index space of class_te_kernel (signed int16 row information): b_t^2 at most this.
constexpr int64_t kClassRowInfoLimit = 32767;
// Present positions from which class_masked_te_kernel with the two-sided counts is the default (see
// launch_te_classes). Interleaved development A/B of the TE stage on sm_75 / sm_89 / sm_120 (RTX 2080 Ti, RTX 4090,
// RTX PRO 6000), class_te_kernel -> two-sided: zebrafish (26,021 positions) 34 / 24 / 16% and CeNGEN (100,954)
// 37 / 26 / 21% faster, and without coarsening (one-sided class_masked_te_kernel -> two-sided) zebrafish 35 / 19 /
// 7% and CeNGEN 33 / 28 / 25%; skin (7,489) 7% faster / equal / 8% slower and mESC (458) 7 / 12 / 26% slower.
constexpr int64_t kTwoSidedSamples = 16384;

template <typename Bin>
__global__ void dominant_bin_kernel(
    const Bin* __restrict__ bins,
    const int32_t* __restrict__ n_per_var,
    int64_t row_length,
    int64_t effective,
    int32_t* __restrict__ dominant,
    int64_t* __restrict__ others,
    const int64_t* __restrict__ histogram_offsets = nullptr,
    int32_t* __restrict__ histograms = nullptr) {
    extern __shared__ int32_t histogram[];
    const int gene = blockIdx.x;
    const int b = n_per_var[gene];
    for (int index = threadIdx.x; index < b; index += blockDim.x) histogram[index] = 0;
    __syncthreads();
    const Bin* row = bins + static_cast<int64_t>(gene) * row_length;
    for (int64_t p = threadIdx.x; p < effective; p += blockDim.x) {
        atomicAdd(&histogram[static_cast<int>(row[p])], 1);
    }
    __syncthreads();
    if (histograms != nullptr) {
        // The bin counts of the gene over the present positions (the column totals of the two-sided counts).
        for (int index = threadIdx.x; index < b; index += blockDim.x) {
            histograms[histogram_offsets[gene] + index] = histogram[index];
        }
    }
    if (threadIdx.x == 0) {
        int best = 0;
        for (int index = 1; index < b; ++index) {
            if (histogram[index] > histogram[best]) best = index;
        }
        dominant[gene] = best;
        others[gene] = effective - histogram[best];
    }
}

// The (future, past) pair counts of every target, one block per gene: in shared memory when its b^2 counters fit
// shared_counters, else directly in its slice of count2 (global atomics). Both give the same integer counts.
template <typename Bin>
__global__ void target_pair_count_kernel(
    const Bin* __restrict__ bins,
    const int32_t* __restrict__ n_per_var,
    const int64_t* __restrict__ pair_offsets,
    int64_t row_length,
    int64_t effective,
    int64_t lag,
    int32_t* __restrict__ count2,
    int shared_counters) {
    extern __shared__ int32_t shared_counts[];
    const int gene = blockIdx.x;
    const int b = n_per_var[gene];
    const int b2 = b * b;
    int32_t* out = count2 + pair_offsets[gene];
    int32_t* counts = b2 <= shared_counters ? shared_counts : out;
    for (int index = threadIdx.x; index < b2; index += blockDim.x) counts[index] = 0;
    __syncthreads();
    const Bin* row = bins + static_cast<int64_t>(gene) * row_length;
    for (int64_t p = threadIdx.x; p < effective; p += blockDim.x) {
        atomicAdd(&counts[static_cast<int>(row[p + lag]) * b + static_cast<int>(row[p])], 1);
    }
    if (counts == out) return;
    __syncthreads();
    for (int index = threadIdx.x; index < b2; index += blockDim.x) out[index] = counts[index];
}

// Offsets of the target pair marginals (b_g^2 counts per gene); one thread, n_vars is small.
__global__ void pair_offsets_kernel(const int32_t* __restrict__ n_per_var, int n_vars, int64_t* __restrict__ offsets) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int64_t total = 0;
    for (int gene = 0; gene < n_vars; ++gene) {
        offsets[gene] = total;
        total += static_cast<int64_t>(n_per_var[gene]) * n_per_var[gene];
    }
    offsets[n_vars] = total;
}

__global__ void occupied_count_kernel(
    const int32_t* __restrict__ n_per_var,
    const int64_t* __restrict__ pair_offsets,
    const int32_t* __restrict__ count2,
    int n_vars,
    int64_t* __restrict__ occupied) {
    const int gene = blockIdx.x * blockDim.x + threadIdx.x;
    if (gene >= n_vars) return;
    const int b = n_per_var[gene];
    const int32_t* counts = count2 + pair_offsets[gene];
    int n = 0;
    for (int a = 0; a < b * b; ++a) n += counts[a] != 0;
    occupied[gene] = n;
}

__global__ void occupied_rows_kernel(
    const int32_t* __restrict__ n_per_var,
    const int64_t* __restrict__ pair_offsets,
    const int32_t* __restrict__ count2,
    const int64_t* __restrict__ row_offsets,
    int n_vars,
    uint16_t* __restrict__ rows) {
    const int gene = blockIdx.x * blockDim.x + threadIdx.x;
    if (gene >= n_vars) return;
    const int b = n_per_var[gene];
    const int32_t* counts = count2 + pair_offsets[gene];
    uint16_t* out = rows + row_offsets[gene];
    int n = 0;
    for (int a = 0; a < b * b; ++a) {
        if (counts[a] != 0) out[n++] = static_cast<uint16_t>(a);
    }
}

// The most frequent (future, past) row of each gene as a target (the lowest row on ties) and the number of samples
// in the other rows, from the target pair counts.
__global__ void dominant_row_kernel(
    const int32_t* __restrict__ n_per_var,
    const int64_t* __restrict__ pair_offsets,
    const int32_t* __restrict__ count2,
    int n_vars,
    int64_t effective,
    int32_t* __restrict__ dominant_row,
    int64_t* __restrict__ row_others) {
    const int gene = blockIdx.x * blockDim.x + threadIdx.x;
    if (gene >= n_vars) return;
    const int b = n_per_var[gene];
    const int32_t* counts = count2 + pair_offsets[gene];
    int best = 0;
    for (int a = 1; a < b * b; ++a) {
        if (counts[a] > counts[best]) best = a;
    }
    dominant_row[gene] = best;
    row_others[gene] = effective - counts[best];
}

// Present positions of each gene (as a target) outside its most frequent (future, past) row.
template <typename Bin>
__global__ void target_list_kernel(
    const Bin* __restrict__ bins,
    const int32_t* __restrict__ n_per_var,
    const int32_t* __restrict__ dominant_row,
    const int64_t* __restrict__ list_offsets,
    const uint8_t* __restrict__ use_list,
    int64_t row_length,
    int64_t effective,
    int64_t lag,
    uint32_t* __restrict__ list) {
    __shared__ unsigned int position;
    const int gene = blockIdx.x;
    if (!use_list[gene]) return;
    if (threadIdx.x == 0) position = 0;
    __syncthreads();
    const Bin* row = bins + static_cast<int64_t>(gene) * row_length;
    const int b = n_per_var[gene];
    const int dominant = dominant_row[gene];
    uint32_t* out = list + list_offsets[gene];
    for (int64_t p = threadIdx.x; p < effective; p += blockDim.x) {
        if (static_cast<int>(row[p + lag]) * b + static_cast<int>(row[p]) != dominant) {
            out[atomicAdd(&position, 1u)] = static_cast<uint32_t>(p);   // order is free: integer counts
        }
    }
}

template <typename Bin>
__global__ void source_list_kernel(
    const Bin* __restrict__ bins,
    const int32_t* __restrict__ dominant,
    const int64_t* __restrict__ list_offsets,
    const uint8_t* __restrict__ use_list,
    int64_t row_length,
    int64_t effective,
    uint32_t* __restrict__ list) {
    __shared__ unsigned int position;
    const int gene = blockIdx.x;
    if (!use_list[gene]) return;
    if (threadIdx.x == 0) position = 0;
    __syncthreads();
    const Bin* row = bins + static_cast<int64_t>(gene) * row_length;
    const int d = dominant[gene];
    uint32_t* out = list + list_offsets[gene];
    for (int64_t p = threadIdx.x; p < effective; p += blockDim.x) {
        const int value = static_cast<int>(row[p]);
        if (value != d) {
            // Entry order is free: the counts are integer sums.
            const unsigned int slot = atomicAdd(&position, 1u);
            out[slot] = static_cast<uint32_t>(p) | (static_cast<uint32_t>(value) << 24);
        }
    }
}

template <typename Bin, bool FullOrder, int P, int J, int MinBlocks, bool Shifted = false>
__global__ void __launch_bounds__(P, MinBlocks) class_te_kernel(
    const Bin* __restrict__ bins,
    const int32_t* __restrict__ n_per_var,
    const int32_t* __restrict__ dominant,
    const int64_t* __restrict__ list_offsets,
    const uint8_t* __restrict__ use_list,
    const uint32_t* __restrict__ list,
    const int64_t* __restrict__ pair_offsets,
    const int32_t* __restrict__ count2,
    const int64_t* __restrict__ row_offsets,
    const uint16_t* __restrict__ occupied_rows,
    const uint8_t* __restrict__ dense,
    const int32_t* __restrict__ target_members,
    int n_targets,
    const int32_t* __restrict__ source_members,
    int n_class_sources,
    const int32_t* __restrict__ source_slots,
    float* __restrict__ output,
    int n_vars,
    int64_t row_length,
    int64_t effective,
    int64_t lag,
    int global_bins,
    int use_cell_masks,
    int64_t output_offset,
    int source_offset = 0,
    const Bin* __restrict__ shifted_sources = nullptr) {
    // source_offset: the source members are rows of the per-gene arrays after source_offset observed rows, their
    // bins rows of shifted_sources (source member - source_offset); the pair id is that of the source member -
    // source_offset among n_vars variables.
    constexpr int V = P * J;
    const int n_chunks = (n_class_sources + kClassSources - 1) / kClassSources;
    const int64_t block = blockIdx.x;
    const int target = target_members[block / n_chunks];
    const int s0 = static_cast<int>(block % n_chunks) * kClassSources;
    const int s1 = min(n_class_sources, s0 + kClassSources);
    const int b_t = n_per_var[target];
    const int b_t2 = b_t * b_t;
    const int Bt = FullOrder ? global_bins : b_t;
    const int Bt2 = Bt * Bt;
    const bool is_dense = dense[target] != 0;
    const int R = is_dense ? b_t2 : static_cast<int>(row_offsets[target + 1] - row_offsets[target]);
    const uint16_t* rows = occupied_rows + row_offsets[target];
    const int tid = threadIdx.x;

    int bs_max = 0;
    for (int index = s0; index < s1; ++index) bs_max = max(bs_max, n_per_var[source_members[index]]);
    // Shared layout: count2a [R] | count1 [b_t] | warp buffer [V/32] | count3 [R b_s] | count2b [b_t b_s] |
    // cell masks [V] (when use_cell_masks) | row information [Bt^2] (int16; non-dense targets).
    extern __shared__ unsigned char storage[];
    float* count2a = reinterpret_cast<float*>(storage);
    int32_t* count1 = reinterpret_cast<int32_t*>(count2a + R);
    float* warp_buffer = reinterpret_cast<float*>(count1 + b_t);
    int32_t* count3 = reinterpret_cast<int32_t*>(warp_buffer + V / 32);
    int32_t* count2b = count3 + R * bs_max;
    // Bit k of cell mask v marks a nonzero count3 cell at position v + k V of the index space.
    uint32_t* cell_masks = reinterpret_cast<uint32_t*>(count2b + b_t * bs_max);
    int16_t* row_info = reinterpret_cast<int16_t*>(cell_masks + (use_cell_masks ? V : 0));

    const int32_t* pair_counts = count2 + pair_offsets[target];
    for (int index = tid; index < b_t; index += P) count1[index] = 0;
    if (!is_dense) {
        // For every row of the index space: its slot, or -1 - (the next occupied row).
        for (int r = tid; r < Bt2; r += P) {
            const int future = r / Bt;
            const int past = r % Bt;
            const int a_low = future < b_t ? future * b_t + (past < b_t ? past : b_t) : b_t2;
            int low = 0;
            int high = R;
            while (low < high) {
                const int middle = (low + high) >> 1;
                if (rows[middle] < a_low) low = middle + 1; else high = middle;
            }
            int info;
            if (low < R && rows[low] == a_low && future < b_t && past < b_t) {
                info = low;
            } else if (low < R) {
                const int next = rows[low];
                info = -1 - ((next / b_t) * Bt + next % b_t);
            } else {
                info = -1 - Bt2;
            }
            row_info[r] = static_cast<int16_t>(info);
        }
    }
    __syncthreads();
    for (int slot = tid; slot < R; slot += P) {
        const int a = is_dense ? slot : rows[slot];
        const int32_t value = pair_counts[a];
        count2a[slot] = static_cast<float>(value);
        if (value) atomicAdd(&count1[a % b_t], value);
    }
    __syncthreads();
    float* count1f = reinterpret_cast<float*>(count1);
    for (int index = tid; index < b_t; index += P) count1f[index] = static_cast<float>(count1[index]);
    __syncthreads();

    const Bin* target_row = bins + static_cast<int64_t>(target) * row_length;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    // Row pass geometry, fixed for the target: G lanes per occupied row (G a power of two, G R <= P) or, for
    // more rows than threads, one thread per row and several rows per thread. The rows of a thread, their
    // past bin and their row in the index space are kept in registers for all sources of the block.
    int group = 32;
    while (group > 1 && group * R > P) group >>= 1;
    const int group_lane = tid & (group - 1);
    const int row_stride = P / group;
    constexpr int kCachedRows = 2;
    int cached_past[kCachedRows];
    int cached_row[kCachedRows];
#pragma unroll
    for (int i = 0; i < kCachedRows; ++i) {
        const int slot = tid / group + i * row_stride;
        int a = 0;
        if (slot < R) a = is_dense ? slot : rows[slot];
        const int future = a / b_t;
        cached_past[i] = a - future * b_t;
        cached_row[i] = future * Bt + cached_past[i];
    }
    // The TE sum with cell masks reads every nonzero count3 cell and mask word once and sets it back to zero, so
    // count3 is cleared only below the extent that a pair without masks may have left nonzero.
    int dirty = R * bs_max;
    if (use_cell_masks) {
        for (int k = tid; k < V; k += P) cell_masks[k] = 0u;
    }
    constexpr int U = 4;                                      // entries per thread in flight in the counting
    for (int index = s0; index < s1; ++index) {
        const int source = source_members[index];
        const int logical = Shifted ? source - source_offset : source;
        if (logical == target) continue;                      // the same for every thread of the block
        const int64_t pair_id = source_slots == nullptr
            ? static_cast<int64_t>(target) * (n_vars - 1) + (logical < target ? logical : logical - 1)
            : static_cast<int64_t>(source_slots[logical]) * (n_vars - 1) + (target < logical ? target : target - 1);
        const int b_s = n_per_var[source];
        const int Bs = FullOrder ? global_bins : b_s;
        const int cells = Bt2 * Bs;                           // at most 255^3, so int32 positions are exact
        const int extent = R * b_s;
        for (int k = tid; k < min(dirty, extent); k += P) count3[k] = 0;
        for (int k = tid; k < b_t * b_s; k += P) count2b[k] = 0;
        // Masks only when every cell of the pair has a bit (at most 32 cells per thread of the block).
        const bool masks = use_cell_masks && cells <= 32 * V;
        dirty = masks ? (dirty > extent ? dirty : 0) : max(dirty, extent);
        __syncthreads();
        const int d = dominant[source];
        if (use_list[source]) {
            const uint32_t* entries = list + list_offsets[source];
            const int n = static_cast<int>(list_offsets[source + 1] - list_offsets[source]);
            // U entries per thread in flight: all loads first, then the (order-free) integer atomics.
            for (int k0 = tid; k0 < n; k0 += U * P) {
                uint32_t entry[U];
                int future[U];
                int past[U];
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    entry[u] = k0 + u * P < n ? __ldg(&entries[k0 + u * P]) : 0u;
                }
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    if (k0 + u * P < n) {
                        const int p = static_cast<int>(entry[u] & 0xFFFFFFu);
                        future[u] = __ldg(&target_row[p + lag]);
                        past[u] = __ldg(&target_row[p]);
                    }
                }
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    if (k0 + u * P < n) {
                        const int slot = is_dense ? future[u] * b_t + past[u] : row_info[future[u] * Bt + past[u]];
                        atomicAdd(&count3[slot * b_s + static_cast<int>(entry[u] >> 24)], 1);
                    }
                }
            }
        } else {
            const Bin* source_row = Shifted
                ? shifted_sources + static_cast<int64_t>(source - source_offset) * row_length
                : bins + static_cast<int64_t>(source) * row_length;
            for (int64_t p = tid; p < effective; p += P) {
                const int other = __ldg(&source_row[p]);
                if (other == d) continue;
                const int future = __ldg(&target_row[p + lag]);
                const int past = __ldg(&target_row[p]);
                const int slot = is_dense ? future * b_t + past : row_info[future * Bt + past];
                atomicAdd(&count3[slot * b_s + other], 1);
            }
        }
        __syncthreads();
        // The dominant column from the exact integer subtraction, the (past, source) marginal count2b and the cell
        // masks, by G lanes per occupied row. Integer sums, so the thread mapping does not change any value.
        {
            for (int i = 0; tid / group + i * row_stride < R; ++i) {
                const int slot = tid / group + i * row_stride;
                int past;
                int row;
                if (i < kCachedRows) {
                    past = cached_past[0];
#pragma unroll
                    for (int u = 1; u < kCachedRows; ++u) if (i == u) past = cached_past[u];
                    row = cached_row[0];
#pragma unroll
                    for (int u = 1; u < kCachedRows; ++u) if (i == u) row = cached_row[u];
                } else {
                    const int a = is_dense ? slot : rows[slot];
                    const int future = a / b_t;
                    past = a - future * b_t;
                    row = future * Bt + past;
                }
                int32_t* row3 = count3 + slot * b_s;
                int32_t rest = 0;
                for (int c = group_lane; c < b_s; c += group) if (c != d) rest += row3[c];
                // A group sits inside one warp; with G > 1 every thread has at most one row (G R <= P).
                const unsigned int group_mask = group == 32 ? 0xffffffffu
                    : ((1u << group) - 1u) << (lane & ~(group - 1));
                for (int offset = group >> 1; offset > 0; offset >>= 1) {
                    rest += __shfl_xor_sync(group_mask, rest, offset, group);
                }
                const int row_start = row * Bs;
                for (int c = group_lane; c < b_s; c += group) {
                    int32_t value;
                    if (c == d) {
                        // count2a holds the target pair count as an exact float.
                        value = static_cast<int32_t>(count2a[slot]) - rest;
                        row3[c] = value;
                    } else {
                        value = row3[c];
                    }
                    if (value) {
                        atomicAdd(&count2b[past * b_s + c], value);
                        if (masks) {
                            const int cell = row_start + c;
                            atomicOr(&cell_masks[cell & (V - 1)], 1u << (cell / V));
                        }
                    }
                }
            }
        }
        __syncthreads();

        // Thread v of the established block (v = tid + j P) accumulates its cells v, v + V, ... in order,
        // skipping the rows without counts. The position (future, past, other) of the cell in the index space
        // Bt x Bt x Bs advances by the mixed-radix digits of V, without divisions.
        const int v_rows = V / Bs;
        const int v_other = V - v_rows * Bs;
        const int v_future = v_rows / Bt;
        const int v_past = v_rows - v_future * Bt;
        float sums[J];
        if (masks) {
            // The nonzero cells of thread v in increasing order: the same terms, in the same order, as the scan.
            const unsigned int m_bs = small_divisor_multiplier(Bs);
            const unsigned int m_bt = small_divisor_multiplier(Bt);
#pragma unroll
            for (int j = 0; j < J; ++j) {
                float te = 0.0f;
                const int v = tid + j * P;
                uint32_t m = cell_masks[v];
                cell_masks[v] = 0u;
                while (m) {
                    const int k = __ffs(m) - 1;
                    m &= m - 1u;
                    const int cell = v + k * V;                  // below 32 V <= 2^15
                    const int r = small_quotient(cell, m_bs);     // below Bt^2 < 2^16
                    const int other = cell - r * Bs;
                    const int future = small_quotient(r, m_bt);
                    const int past = r - future * Bt;
                    const int slot = is_dense ? (FullOrder ? future * b_t + past : r) : row_info[r];
                    const float c3 = static_cast<float>(count3[slot * b_s + other]);
                    count3[slot * b_s + other] = 0;
                    const float denominator = count2a[slot] * static_cast<float>(count2b[past * b_s + other]);
                    if (c3 > 0.0f && denominator > 0.0f) {
                        const float ratio = __fdividef(c3 * count1f[past], denominator);
                        te = fmaf(c3, __log2f(ratio), te);
                    }
                }
                sums[j] = te;
            }
        } else {
#pragma unroll
        for (int j = 0; j < J; ++j) {
            float te = 0.0f;
            int cell = tid + j * P;
            if (cell < cells) {
                int r = cell / Bs;
                int other = cell - r * Bs;
                int future = r / Bt;
                int past = r - future * Bt;
                while (true) {
                    int slot;
                    if (is_dense) {
                        if (FullOrder) {
                            slot = (future < b_t && past < b_t) ? future * b_t + past : -1;
                        } else {
                            slot = future * b_t + past;
                        }
                    } else {
                        const int info = row_info[future * Bt + past];
                        if (info < 0) {
                            const int next = -1 - info;               // next occupied row, Bt^2 when none
                            if (next >= Bt2) break;
                            const int gap = next * Bs - cell;
                            if (gap > 2 * V) {
                                cell += ((gap + V - 1) / V) * V;
                                if (cell >= cells) break;
                                r = cell / Bs;
                                other = cell - r * Bs;
                                future = r / Bt;
                                past = r - future * Bt;
                                continue;
                            }
                        }
                        slot = info;
                    }
                    if (slot >= 0 && other < b_s) {
                        const float c3 = static_cast<float>(count3[slot * b_s + other]);
                        const float denominator = count2a[slot] * static_cast<float>(count2b[past * b_s + other]);
                        if (c3 > 0.0f && denominator > 0.0f) {
                            const float ratio = __fdividef(c3 * count1f[past], denominator);
                            te = fmaf(c3, __log2f(ratio), te);
                        }
                    }
                    cell += V;
                    if (cell >= cells) break;
                    other += v_other;
                    past += v_past;
                    future += v_future;
                    if (other >= Bs) { other -= Bs; ++past; }
                    if (past >= Bt) { past -= Bt; ++future; }
                }
            }
            sums[j] = te;
        }
        }
#pragma unroll
        for (int j = 0; j < J; ++j) {
            const float value = warp_sum(sums[j]);
            if (lane == 0) warp_buffer[(tid + j * P) >> 5] = value;
        }
        __syncthreads();
        if (tid < 32) {
            float te = tid < V / 32 ? warp_buffer[tid] : 0.0f;
            te = warp_sum(te);
            if (tid == 0) {
                // A plug-in TE is not negative: a value below 0 is float rounding and is stored as 0.
                const float te_value = __fdividef(te, static_cast<float>(effective));
                output[pair_id - output_offset] = te_value > 0.0f ? te_value : 0.0f;
            }
        }
        // The next pair writes warp_buffer only after two more barriers.
    }
}

// Class execution with multi-word cell masks, for the pairs whose class_te_kernel layout does not fit the shared
// memory of a block and for the global-memory pairs of a mixed plan (which replay the block of
// exact_gmem_te_kernel). The counts are those of class_te_kernel: the source position lists without the dominant
// source bin, counts kept for the occupied target rows only, the dominant column from the target pair count, the
// target marginals from their integer totals. The nonzero cells of the replayed thread v are marked in the words
// w V + v (bit k of word w marks the cell v + (32 w + k) V), so the TE sum of each replayed thread visits exactly
// its nonzero cells in increasing order, the cells with a term in the established loop, for any number of cells
// per pair. The arrays of a block live in shared memory (Global = false) or in its slice of a global workspace
// (Global = true). Blocks take (target, chunk of sources) items from a counter; count3 and the masks are cleared
// once per block, and every pair leaves them clear (the TE sum resets each cell and word that the pair set).
// Per pair: O(L_nd(s) + R_t b_s + b_t^2 b_s / 32 + nonzero cells) work, O(R_t b_s + b_t^2 b_s / 32 + b_t^2)
// storage, without a memset.
// Inputs of the two-sided counts: the bin counts of every gene over the present positions, the most frequent
// (future, past) row of every gene as a target, and the target position lists outside that row.
struct TwoSidedInputs {
    const int64_t* histogram_offsets;
    const int32_t* histograms;
    const int32_t* dominant_row;
    const int64_t* list_offsets;
    const uint8_t* use_list;
    const uint32_t* list;
};

template <typename Bin, int P, int J, bool Global, bool FullOrder, bool TwoSided, bool Shifted = false>
__global__ void __launch_bounds__(P) class_masked_te_kernel(
    const Bin* __restrict__ bins,
    const int32_t* __restrict__ n_per_var,
    const int32_t* __restrict__ dominant,
    const int64_t* __restrict__ list_offsets,
    const uint8_t* __restrict__ use_list,
    const uint32_t* __restrict__ list,
    const int64_t* __restrict__ pair_offsets,
    const int32_t* __restrict__ count2,
    const int64_t* __restrict__ row_offsets,
    const uint16_t* __restrict__ occupied_rows,
    const int32_t* __restrict__ target_members,
    int n_targets,
    const int32_t* __restrict__ source_members,
    int n_class_sources,
    const int32_t* __restrict__ source_slots,
    float* __restrict__ output,
    int n_vars,
    int64_t row_length,
    int64_t effective,
    int64_t lag,
    int r_max,
    int bt_max,
    int bs_max,
    int mask_words,
    int row_space,
    int global_bins,
    unsigned char* __restrict__ workspace,
    size_t slice_bytes,
    unsigned int* __restrict__ next_item,
    int64_t output_offset,
    TwoSidedInputs two_sided,
    int source_offset = 0,
    const Bin* __restrict__ shifted_sources = nullptr) {
    // source_offset, shifted_sources: as in class_te_kernel.
    constexpr int V = P * J;
    static_assert(V == 128 || V == 256 || V == 512 || V == 1024, "replayed block of 128 to 1024 threads");
    constexpr int kLogV = V == 128 ? 7 : (V == 256 ? 8 : (V == 512 ? 9 : 10));
    __shared__ float warp_buffer[V / 32];
    __shared__ unsigned int item_shared;
    __shared__ int32_t corner_rest;
    extern __shared__ __align__(16) unsigned char masked_storage[];
    unsigned char* storage = Global ? workspace + static_cast<size_t>(blockIdx.x) * slice_bytes : masked_storage;
    // Layout: count2a [r_max] (float) | count1 [bt_max] | count3 [r_max bs_max] | count2b [bt_max bs_max] |
    // row totals [r_max] | column totals [bs_max] | masks [mask_words V] | slot of each occupied row
    // [row_space^2] (uint16). The index space of the replayed loop is Bt x Bt x Bs: b_t x b_t x b_s, or b_max^3
    // (FullOrder, the layout of full_smem_te_kernel).
    float* count2a = reinterpret_cast<float*>(storage);
    int32_t* count1 = reinterpret_cast<int32_t*>(count2a + r_max);
    int32_t* count3 = count1 + bt_max;
    int32_t* count2b = count3 + static_cast<int64_t>(r_max) * bs_max;
    int32_t* row_total = count2b + bt_max * bs_max;
    int32_t* column_total = row_total + r_max;
    uint32_t* masks = reinterpret_cast<uint32_t*>(column_total + bs_max);
    uint16_t* row_slot = reinterpret_cast<uint16_t*>(masks + static_cast<int64_t>(mask_words) * V);
    float* count1f = reinterpret_cast<float*>(count1);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    for (int64_t k = tid; k < static_cast<int64_t>(r_max) * bs_max; k += P) count3[k] = 0;
    for (int64_t k = tid; k < static_cast<int64_t>(mask_words) * V; k += P) masks[k] = 0u;
    const int n_chunks = (n_class_sources + kClassSources - 1) / kClassSources;
    const int64_t n_items = static_cast<int64_t>(n_targets) * n_chunks;
    while (true) {
        __syncthreads();                                      // the previous item is done with the shared arrays
        if (tid == 0) item_shared = atomicAdd(next_item, 1u);
        __syncthreads();
        const int64_t item = item_shared;
        if (item >= n_items) break;
        const int target = target_members[item / n_chunks];
        const int s0 = static_cast<int>(item % n_chunks) * kClassSources;
        const int s1 = min(n_class_sources, s0 + kClassSources);
        const int b_t = n_per_var[target];
        const int Bt = FullOrder ? global_bins : b_t;
        const int R = static_cast<int>(row_offsets[target + 1] - row_offsets[target]);
        const uint16_t* rows = occupied_rows + row_offsets[target];
        const int32_t* pair_counts = count2 + pair_offsets[target];
        const Bin* target_row = bins + static_cast<int64_t>(target) * row_length;
        for (int index = tid; index < b_t; index += P) count1[index] = 0;
        // Samples and nonzero cells lie in occupied rows only, so only those rows need their slot.
        for (int slot = tid; slot < R; slot += P) {
            const int a = rows[slot];
            row_slot[FullOrder ? (a / b_t) * Bt + a % b_t : a] = static_cast<uint16_t>(slot);
        }
        __syncthreads();
        for (int slot = tid; slot < R; slot += P) {
            const int a = rows[slot];
            const int32_t value = pair_counts[a];
            count2a[slot] = static_cast<float>(value);
            atomicAdd(&count1[a % b_t], value);
        }
        __syncthreads();
        for (int index = tid; index < b_t; index += P) count1f[index] = static_cast<float>(count1[index]);
        __syncthreads();
        // Two-sided counts: the most frequent row of the target (its row in the index space, slot and past bin).
        int dominant_r = 0;
        int dominant_slot = 0;
        int dominant_past = 0;
        if (TwoSided) {
            const int a = two_sided.dominant_row[target];
            dominant_past = a % b_t;
            dominant_r = FullOrder ? (a / b_t) * Bt + dominant_past : a;
            dominant_slot = row_slot[dominant_r];
        }
        // Row pass geometry as in class_te_kernel: G lanes per occupied row (G a power of two, G R <= P), or one
        // thread for several rows.
        int group = 32;
        while (group > 1 && group * R > P) group >>= 1;
        const int group_lane = tid & (group - 1);
        const int row_stride = P / group;
        const unsigned int group_mask = group == 32 ? 0xffffffffu
            : ((1u << group) - 1u) << (lane & ~(group - 1));
        constexpr int U = 4;
        for (int index = s0; index < s1; ++index) {
            const int source = source_members[index];
            const int logical = Shifted ? source - source_offset : source;
            if (logical == target) continue;                  // the same for every thread of the block
            const int64_t pair_id = source_slots == nullptr
                ? static_cast<int64_t>(target) * (n_vars - 1) + (logical < target ? logical : logical - 1)
                : static_cast<int64_t>(source_slots[logical]) * (n_vars - 1) + (target < logical ? target : target - 1);
            const int b_s = n_per_var[source];
            const int Bs = FullOrder ? global_bins : b_s;
            const int cells = Bt * Bt * Bs;                   // at most 255^3, so int32 positions are exact
            const int words = (cells + 32 * V - 1) / (32 * V);
            for (int k = tid; k < b_t * b_s; k += P) count2b[k] = 0;
            if (TwoSided) {
                for (int k = tid; k < R; k += P) row_total[k] = 0;
                for (int k = tid; k < b_s; k += P) column_total[k] = 0;
                if (tid == 0) corner_rest = 0;
            }
            __syncthreads();
            const int d = dominant[source];
            const auto mark = [&](int cell) {
                atomicOr(&masks[((cell >> (kLogV + 5)) << kLogV) + (cell & (V - 1))], 1u << ((cell >> kLogV) & 31));
            };
            if (TwoSided) {
                // Only the samples outside both the dominant source bin and the dominant target row are counted,
                // with their row and column totals; the cells of that row and that column follow from the totals.
                // The walk takes the shorter of the source and the target position lists.
                const Bin* source_row = Shifted
                    ? shifted_sources + static_cast<int64_t>(source - source_offset) * row_length
                    : bins + static_cast<int64_t>(source) * row_length;
                const auto count = [&](int r, int other, int past) {
                    const int slot = row_slot[r];
                    if (atomicAdd(&count3[slot * b_s + other], 1) == 0) mark(r * Bs + other);
                    atomicAdd(&row_total[slot], 1);
                    atomicAdd(&column_total[other], 1);
                    atomicAdd(&count2b[past * b_s + other], 1);
                };
                const int64_t n_source = use_list[source] ? list_offsets[source + 1] - list_offsets[source] : effective;
                const int64_t n_target = two_sided.use_list[target]
                    ? two_sided.list_offsets[target + 1] - two_sided.list_offsets[target] : effective;
                if (two_sided.use_list[target] && n_target < n_source) {
                    const uint32_t* entries = two_sided.list + two_sided.list_offsets[target];
                    const int n = static_cast<int>(n_target);
                    for (int k0 = tid; k0 < n; k0 += U * P) {
                        int p[U];
                        int other[U];
#pragma unroll
                        for (int u = 0; u < U; ++u) p[u] = k0 + u * P < n ? static_cast<int>(__ldg(&entries[k0 + u * P])) : -1;
#pragma unroll
                        for (int u = 0; u < U; ++u) other[u] = p[u] >= 0 ? static_cast<int>(__ldg(&source_row[p[u]])) : d;
#pragma unroll
                        for (int u = 0; u < U; ++u) {
                            if (other[u] != d) {
                                const int future = __ldg(&target_row[p[u] + lag]);
                                const int past = __ldg(&target_row[p[u]]);
                                count(future * Bt + past, other[u], past);
                            }
                        }
                    }
                } else if (use_list[source]) {
                    const uint32_t* entries = list + list_offsets[source];
                    const int n = static_cast<int>(n_source);
                    for (int k0 = tid; k0 < n; k0 += U * P) {
                        uint32_t entry[U];
                        int future[U];
                        int past[U];
#pragma unroll
                        for (int u = 0; u < U; ++u) entry[u] = k0 + u * P < n ? __ldg(&entries[k0 + u * P]) : 0u;
#pragma unroll
                        for (int u = 0; u < U; ++u) {
                            if (k0 + u * P < n) {
                                const int p = static_cast<int>(entry[u] & 0xFFFFFFu);
                                future[u] = __ldg(&target_row[p + lag]);
                                past[u] = __ldg(&target_row[p]);
                            }
                        }
#pragma unroll
                        for (int u = 0; u < U; ++u) {
                            if (k0 + u * P < n) {
                                const int r = future[u] * Bt + past[u];
                                if (r != dominant_r) count(r, static_cast<int>(entry[u] >> 24), past[u]);
                            }
                        }
                    }
                } else {
                    for (int64_t p = tid; p < effective; p += P) {
                        const int other = __ldg(&source_row[p]);
                        if (other == d) continue;
                        const int future = __ldg(&target_row[p + lag]);
                        const int past = __ldg(&target_row[p]);
                        const int r = future * Bt + past;
                        if (r != dominant_r) count(r, other, past);
                    }
                }
                __syncthreads();
                // The dominant source column of the other rows, then the dominant row of the other columns.
                for (int slot = tid; slot < R; slot += P) {
                    if (slot == dominant_slot) continue;
                    const int value = static_cast<int32_t>(count2a[slot]) - row_total[slot];
                    if (value) {
                        const int a = rows[slot];
                        const int past = a % b_t;
                        count3[slot * b_s + d] = value;
                        atomicAdd(&count2b[past * b_s + d], value);
                        mark((FullOrder ? (a / b_t) * Bt + past : a) * Bs + d);
                    }
                }
                const int32_t* source_counts = two_sided.histograms + two_sided.histogram_offsets[source];
                for (int c = tid; c < b_s; c += P) {
                    if (c == d) continue;
                    const int value = source_counts[c] - column_total[c];
                    if (value) {
                        count3[dominant_slot * b_s + c] = value;
                        atomicAdd(&count2b[dominant_past * b_s + c], value);
                        atomicAdd(&corner_rest, value);
                        mark(dominant_r * Bs + c);
                    }
                }
                __syncthreads();
                if (tid == 0) {
                    const int value = static_cast<int32_t>(count2a[dominant_slot]) - corner_rest;
                    if (value) {
                        count3[dominant_slot * b_s + d] = value;
                        count2b[dominant_past * b_s + d] += value;
                        mark(dominant_r * Bs + d);
                    }
                }
            } else if (use_list[source]) {
                const uint32_t* entries = list + list_offsets[source];
                const int n = static_cast<int>(list_offsets[source + 1] - list_offsets[source]);
                for (int k0 = tid; k0 < n; k0 += U * P) {
                    uint32_t entry[U];
                    int future[U];
                    int past[U];
#pragma unroll
                    for (int u = 0; u < U; ++u) entry[u] = k0 + u * P < n ? __ldg(&entries[k0 + u * P]) : 0u;
#pragma unroll
                    for (int u = 0; u < U; ++u) {
                        if (k0 + u * P < n) {
                            const int p = static_cast<int>(entry[u] & 0xFFFFFFu);
                            future[u] = __ldg(&target_row[p + lag]);
                            past[u] = __ldg(&target_row[p]);
                        }
                    }
#pragma unroll
                    for (int u = 0; u < U; ++u) {
                        if (k0 + u * P < n) {
                            const int slot = row_slot[future[u] * Bt + past[u]];
                            atomicAdd(&count3[slot * b_s + static_cast<int>(entry[u] >> 24)], 1);
                        }
                    }
                }
            } else {
                const Bin* source_row = Shifted
                    ? shifted_sources + static_cast<int64_t>(source - source_offset) * row_length
                    : bins + static_cast<int64_t>(source) * row_length;
                for (int64_t p = tid; p < effective; p += P) {
                    const int other = __ldg(&source_row[p]);
                    if (other == d) continue;
                    const int future = __ldg(&target_row[p + lag]);
                    const int past = __ldg(&target_row[p]);
                    atomicAdd(&count3[row_slot[future * Bt + past] * b_s + other], 1);
                }
            }
            __syncthreads();
            // The dominant column from the exact integer subtraction, the (past, source) marginal and the masks.
            for (int slot = tid / group; !TwoSided && slot < R; slot += row_stride) {
                const int a = rows[slot];
                const int past = a % b_t;
                const int row = FullOrder ? (a / b_t) * Bt + past : a;
                int32_t* row3 = count3 + slot * b_s;
                int32_t rest = 0;
                for (int c = group_lane; c < b_s; c += group) if (c != d) rest += row3[c];
                for (int offset = group >> 1; offset > 0; offset >>= 1) {
                    rest += __shfl_xor_sync(group_mask, rest, offset, group);
                }
                const int row_start = row * Bs;
                for (int c = group_lane; c < b_s; c += group) {
                    int32_t value;
                    if (c == d) {
                        value = static_cast<int32_t>(count2a[slot]) - rest;
                        row3[c] = value;
                    } else {
                        value = row3[c];
                    }
                    if (value) {
                        atomicAdd(&count2b[past * b_s + c], value);
                        mark(row_start + c);
                    }
                }
            }
            __syncthreads();
            // Replayed thread v = tid + j P: its nonzero cells in increasing order, each reset after its term.
            float sums[J];
#pragma unroll
            for (int j = 0; j < J; ++j) {
                float te = 0.0f;
                const int v = tid + j * P;
                for (int w = 0; w < words; ++w) {
                    uint32_t m = masks[(w << kLogV) + v];
                    if (m == 0u) continue;
                    masks[(w << kLogV) + v] = 0u;
                    while (m) {
                        const int k = __ffs(m) - 1;
                        m &= m - 1u;
                        const int cell = v + (((w << 5) + k) << kLogV);
                        const int r = cell / Bs;
                        const int other = cell - r * Bs;
                        const int past = r % Bt;
                        const int slot = row_slot[r];
                        const float c3 = static_cast<float>(count3[slot * b_s + other]);
                        count3[slot * b_s + other] = 0;
                        const float denominator = count2a[slot] * static_cast<float>(count2b[past * b_s + other]);
                        if (c3 > 0.0f && denominator > 0.0f) {
                            const float ratio = __fdividef(c3 * count1f[past], denominator);
                            te = fmaf(c3, __log2f(ratio), te);
                        }
                    }
                }
                sums[j] = te;
            }
#pragma unroll
            for (int j = 0; j < J; ++j) {
                const float value = warp_sum(sums[j]);
                if (lane == 0) warp_buffer[(tid + j * P) >> 5] = value;
            }
            __syncthreads();
            if (tid < 32) {
                float te = tid < V / 32 ? warp_buffer[tid] : 0.0f;
                te = warp_sum(te);
                if (tid == 0) {
                    // A plug-in TE is not negative: a value below 0 is float rounding and is stored as 0.
                    const float te_value = __fdividef(te, static_cast<float>(effective));
                    output[pair_id - output_offset] = te_value > 0.0f ? te_value : 0.0f;
                }
            }
            // The next pair writes warp_buffer only after two more barriers.
        }
    }
}

// Bytes of the arrays of one block of class_masked_te_kernel (row_space: Bt, b_max with FullOrder).
size_t masked_slice_bytes(int r_max, int bt_max, int bs_max, int mask_words, int block, int row_space) {
    const size_t words = 2 * static_cast<size_t>(r_max) + bt_max + bs_max + static_cast<size_t>(r_max) * bs_max +
        static_cast<size_t>(bt_max) * bs_max + static_cast<size_t>(mask_words) * block;
    return (4 * words + 2 * static_cast<size_t>(row_space) * row_space + 255) / 256 * 256;
}

struct MaskedLaunchArguments {
    const void* bins;
    const int32_t* n_per_var;
    const int32_t* dominant;
    const int64_t* list_offsets;
    const uint8_t* use_list;
    const uint32_t* list;
    const int64_t* pair_offsets;
    const int32_t* count2;
    const int64_t* row_offsets;
    const uint16_t* rows;
    const int32_t* source_slots;
    float* output;
    int n_vars;
    int64_t row_length;
    int64_t effective;
    int64_t lag;
    int64_t output_offset;
    int global_bins;
    TwoSidedInputs two_sided;
    int source_offset = 0;
    const void* shifted_sources = nullptr;
};

struct MaskedLaunch {
    const int32_t* targets;
    int n_targets;
    const int32_t* sources;
    int n_sources;
    int r_max;
    int bt_max;
    int bs_max;
    int mask_words;
    int row_space;
    bool full_order;
    bool two_sided;
    size_t slice;
    unsigned int grid;
    unsigned char* workspace;
    unsigned int* counter;
};

// The resident blocks of one multiprocessor (query) or the launch of class_masked_te_kernel.
template <typename Bin, int P, int J, bool Global, bool FullOrder, bool TwoSided, bool Shifted>
int masked_kernel_run(bool query, const MaskedLaunchArguments& a, const MaskedLaunch& l, cudaStream_t stream) {
    auto kernel = class_masked_te_kernel<Bin, P, J, Global, FullOrder, TwoSided, Shifted>;
    const size_t dynamic = Global ? 0 : l.slice;
    if (!Global) {
        TENEX_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              static_cast<int>(dynamic)));
    }
    if (query) {
        int blocks = 0;
        TENEX_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, P, dynamic));
        return std::max(blocks, 1);
    }
    kernel<<<l.grid, P, dynamic, stream>>>(
        static_cast<const Bin*>(a.bins), a.n_per_var, a.dominant, a.list_offsets, a.use_list, a.list,
        a.pair_offsets, a.count2, a.row_offsets, a.rows, l.targets, l.n_targets, l.sources, l.n_sources,
        a.source_slots, a.output, a.n_vars, a.row_length, a.effective, a.lag, l.r_max, l.bt_max, l.bs_max,
        l.mask_words, l.row_space, a.global_bins, l.workspace, l.slice, l.counter, a.output_offset, a.two_sided,
        a.source_offset, static_cast<const Bin*>(a.shifted_sources));
    return 0;
}

template <typename Bin, bool Shifted>
int masked_kernel_dispatch(int block, bool global, bool query, const MaskedLaunchArguments& a,
                           const MaskedLaunch& l, cudaStream_t stream) {
    // The full order (all-pairs plans of the Full-SMEM layout) runs in shared memory, or in a global workspace on a
    // GPU whose shared memory is below kOrderSharedBytes.
#define TENEX_MASKED_SIDES(PP, JJ, GG, FO)                                                         \
    (l.two_sided ? masked_kernel_run<Bin, PP, JJ, GG, FO, true, Shifted>(query, a, l, stream)       \
                 : masked_kernel_run<Bin, PP, JJ, GG, FO, false, Shifted>(query, a, l, stream))
#define TENEX_MASKED_RUN(PP, JJ)                                                                    \
    (l.full_order ? (global ? TENEX_MASKED_SIDES(PP, JJ, true, true) : TENEX_MASKED_SIDES(PP, JJ, false, true)) \
     : global ? TENEX_MASKED_SIDES(PP, JJ, true, false) : TENEX_MASKED_SIDES(PP, JJ, false, false))
    switch (block) {
        case 128: return TENEX_MASKED_RUN(128, 1);
        case 256: return TENEX_MASKED_RUN(256, 1);
        case 512: return TENEX_MASKED_RUN(256, 2);
        default: return TENEX_MASKED_RUN(256, 4);
    }
#undef TENEX_MASKED_RUN
#undef TENEX_MASKED_SIDES
}

// The test hook dpi_dense=1 selects the dense DPI evaluation (n x n adjacency, every
// mediator), the reference of the sparse evaluation in the tests.
bool dense_dpi() {
    const char* value = tenex_hooks::get("dpi_dense");
    return value != nullptr && std::strcmp(value, "1") == 0;
}

bool established_histogram_kernels() {
    const char* value = tenex_hooks::get("histogram_te");
    return value != nullptr && std::string(value) == "established";
}

// The test hook histogram_list_bound_mb: the bytes the position lists may take, or -1 when it is
// unset (the lists are then planned from the device memory available to the call). The values do not depend on it.
int64_t list_override_bytes() {
    const char* value = tenex_hooks::get("histogram_list_bound_mb");
    if (value == nullptr || *value == '\0') return -1;
    char* end = nullptr;
    const double megabytes = std::strtod(value, &end);
    if (end == value || *end != '\0' || !(megabytes >= 0.0)) {
        throw std::invalid_argument("the hook histogram_list_bound_mb must be a non-negative number");
    }
    return static_cast<int64_t>(megabytes * 1024.0 * 1024.0);
}

// The device memory available to an allocation plan of `needed` bytes on the current device: the memory that the
// plans of the native stages may count on now (plannable_device_bytes).
int64_t available_device_bytes(int64_t needed) {
    return static_cast<int64_t>(plannable_device_bytes(static_cast<size_t>(std::max<int64_t>(needed, 0))));
}

template <typename Bin, bool FullOrder, int P, int J, bool Shifted>
void launch_class_kernel(
    size_t shared_bytes, unsigned int grid, cudaStream_t stream,
    const Bin* bins, const int32_t* n_per_var, const int32_t* dominant, const int64_t* list_offsets,
    const uint8_t* use_list, const uint32_t* list, const int64_t* pair_offsets, const int32_t* count2,
    const int64_t* row_offsets, const uint16_t* rows, const uint8_t* dense,
    const int32_t* targets, int n_targets, const int32_t* sources, int n_sources,
    const int32_t* source_slots, float* output, int n_vars, int64_t row_length, int64_t effective,
    int64_t lag, int global_bins, int use_cell_masks, int64_t output_offset, int source_offset = 0,
    const Bin* shifted_sources = nullptr) {
    // 1024 threads per multiprocessor (four blocks of 256 or eight of 128): at most 64 registers per thread.
    auto kernel = class_te_kernel<Bin, FullOrder, P, J, 1024 / P, Shifted>;
    TENEX_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(shared_bytes)));
    kernel<<<grid, P, shared_bytes, stream>>>(
        bins, n_per_var, dominant, list_offsets, use_list, list, pair_offsets, count2, row_offsets, rows,
        dense, targets, n_targets, sources, n_sources, source_slots, output, n_vars, row_length, effective,
        lag, global_bins, use_cell_masks, output_offset, source_offset, shifted_sources);
}

// The thread geometry (P threads, J replayed threads each) that replays a block of `block` threads.
bool replay_geometry(int block, int& P, int& J) {
    switch (block) {
        case 128: P = 128; J = 1; return true;
        case 256: P = 256; J = 1; return true;
        case 512: P = 256; J = 2; return true;
        case 1024: P = 256; J = 4; return true;
        default: return false;
    }
}

// A subset of the pairs of all-pairs plans for launch_te_classes, in parts: the targets of a part (within the target
// range of the call) with the sources of that part (both ascending). The pairs of other targets and sources are not
// written.
struct ClassSelection {
    std::vector<std::vector<int32_t>> targets;
    std::vector<std::vector<int32_t>> sources;
};

// Exact zeros for the pairs of one-bin genes among the pairs with a target in [target_begin, target_end), after
// the TE kernels of a launch have written output (pair p at output[p - output_offset]). One launch over the pairs,
// and none when no gene has one bin.
void clear_one_bin_pairs(
    const TeExecutionPlan& plan,
    const int32_t* n_per_var,
    const int32_t* source_ids,
    float* output,
    int n_vars,
    int n_sources,
    int target_begin,
    int target_end,
    int64_t output_offset,
    cudaStream_t stream) {
    if (!plan.one_bin_genes) return;
    // Every pair of a source list; the pairs of the targets of the range otherwise (pair = target * (n - 1) + ...).
    const int64_t first_pair = n_sources == 0 ? static_cast<int64_t>(target_begin) * (n_vars - 1) : 0;
    const int64_t count = n_sources == 0
        ? static_cast<int64_t>(target_end - target_begin) * (n_vars - 1) : plan.n_pairs;
    if (count <= 0) return;
    clear_one_bin_pairs_kernel<<<launch_grid(count), kBlock, 0, stream>>>(
        n_per_var, source_ids, output, n_vars, n_sources, first_pair, count, output_offset, target_begin,
        target_end);
    TENEX_CUDA_CHECK(cudaGetLastError());
}

// Runs the all-pairs shared-memory plan, or a mixed plan (plan.mixed_classes), by classes. Returns false, before
// any launch, when the plan is outside the exactness and layout conditions; the established kernels then run.
// A mixed plan replays the block of the established kernel of each pair: block_size threads (adaptive_te_kernel)
// for its shared-memory pairs and gmem_block_size threads (exact_gmem_te_kernel) for its global-memory pairs.
template <typename Bin, bool Shifted>
bool launch_te_classes_impl(
    const TeExecutionPlan& plan,
    const Bin* bins,
    const int32_t* n_per_var,
    float* output,
    int n_vars,
    int64_t n_time,
    int n_components,
    int tau,
    int block_size,
    cudaStream_t stream,
    int target_begin = 0,
    int target_end = -1,
    int64_t output_offset = 0,
    const int32_t* source_ids_device = nullptr,
    int gmem_block_size = 0,
    const ClassSelection* selection = nullptr,
    int source_offset = 0,
    int64_t* need_out = nullptr,
    const Bin* shifted_sources = nullptr) {
    // With need_out, nothing is launched: *need_out receives the device bytes this call takes with the position
    // lists of all its sources (see class_execution_need_shifted). Otherwise:
    // Targets [target_begin, target_end) only (all by default), or the pairs of a selection; pair p is written to
    // output[p - output_offset]. With source_offset = n_vars the rows (and n_per_var) are 2 n_vars rows, the n_vars
    // observed genes (the bins) and then the shifted sources of a surrogate (the n_vars rows of shifted_sources, or
    // without it the rows after the observed ones in bins): the targets are the first rows, the sources the rows
    // source + source_offset, and the pairs those of n_vars variables. The per-gene statistics cover all rows.
    if (target_end < 0) target_end = n_vars;
    if (Shifted && shifted_sources == nullptr) {
        shifted_sources = bins + static_cast<int64_t>(source_offset) * n_time * n_components;
    }
    // A per-gene kernel over the 2 n_vars rows of a shifted call: the observed rows from bins and the shifted rows
    // from shifted_sources, in two launches (each block is one row; the per-gene arrays are indexed by row).
    const auto rows_of = [&](const auto& launch) {
        if constexpr (Shifted) {
            launch(bins, 0, source_offset);
            launch(shifted_sources, source_offset, source_offset);
        } else {
            launch(bins, 0, n_vars);
        }
    };
    // n_genes: the rows of the bins and of the per-gene arrays (n_vars for compute(), 2 n_vars when Shifted).
    const int n_genes = Shifted ? n_vars + source_offset : n_vars;
    std::conditional_t<Shifted, ClassSelection, char> shifted_selection{};
    if constexpr (Shifted) {
        if (source_offset != n_vars) return false;
        if (selection != nullptr) {
            shifted_selection = *selection;
            for (std::vector<int32_t>& part : shifted_selection.sources) {
                for (int32_t& gene : part) gene += source_offset;
            }
            selection = &shifted_selection;
        }
    }
    if (plan.n_per_var_host.empty() || !std::is_same<Bin, uint8_t>::value || established_histogram_kernels())
        return false;
    const bool mixed = !plan.implicit_all_smem;
    int gmem_P = 0;
    int gmem_J = 0;
    if (mixed && (!plan.mixed_classes || plan.use_full_smem || !replay_geometry(gmem_block_size, gmem_P, gmem_J))) {
        return false;
    }
    const int64_t row_length = n_time * n_components;
    const int64_t effective = (n_time - tau) * static_cast<int64_t>(n_components);
    const int64_t lag = static_cast<int64_t>(tau) * n_components;
    const int global_bins = plan.global_bins;
    // Counts and their float values are exact integers below 2^24; positions are packed in 24 bits; occupied rows
    // and row slots fit uint16 (b^2 <= 65,025). class_te_kernel keeps signed int16 row information, so it runs only
    // for targets with b_t^2 <= 32,767 (at most 181 bins); the others run class_masked_te_kernel.
    if (effective <= 0 || effective > kClassExactLimit || global_bins > 255) {
        return false;
    }
    int P = 0;
    int J = 0;
    if (!replay_geometry(block_size, P, J)) return false;
    // The target pair counts of the prep use b^2 counters of shared memory, or of global memory for the genes whose
    // counters exceed the shared memory of a block (b_max > 128 at 64 KB).
    const int shared_counters = static_cast<int>(std::min<size_t>(
        static_cast<size_t>(global_bins) * global_bins, plan.shared_limit / sizeof(int32_t)));
    const size_t pair_count_shared = static_cast<size_t>(shared_counters) * sizeof(int32_t);
    // the bin counts of the rows: those of the plan, twice when Shifted (the observed and the shifted rows)
    std::conditional_t<Shifted, std::vector<int32_t>, char> doubled{};
    if constexpr (Shifted) {
        doubled = plan.n_per_var_host;
        doubled.insert(doubled.end(), plan.n_per_var_host.begin(), plan.n_per_var_host.end());
    }
    const std::vector<int32_t>& b = [&]() -> const std::vector<int32_t>& {
        if constexpr (Shifted) return doubled; else return plan.n_per_var_host;
    }();
    const bool restricted = !plan.source_ids_host.empty();
    if (selection != nullptr && (restricted || selection->targets.size() != selection->sources.size())) return false;
    std::vector<int32_t> sources;
    if (restricted) {
        sources = plan.source_ids_host;
    } else {
        sources.resize(n_vars);
        for (int gene = 0; gene < n_vars; ++gene) sources[gene] = gene;
    }
    if constexpr (Shifted) {
        for (int32_t& source : sources) source += source_offset;  // rows of the sources
    }

    // Per-gene statistics come back in one copy ([others | occupied]) and the plan goes up in one copy, so the
    // class execution adds two small host transfers before the first TE kernel.
    int64_t count2_size = 0;
    for (int gene = 0; gene < n_genes; ++gene) count2_size += static_cast<int64_t>(b[gene]) * b[gene];
    DeviceBuffer<int64_t> pair_offsets_device(n_genes + 1);
    DeviceBuffer<int32_t> count2(static_cast<size_t>(std::max<int64_t>(count2_size, 1)));
    DeviceBuffer<int32_t> dominant(n_genes);
    // Two-sided counts: class_masked_te_kernel counts only the samples outside the dominant source bin and the
    // dominant target row (the bin counts of every gene, its dominant row and its target list come first). They
    // run, with that kernel for every class whose layout fits, from kTwoSidedSamples present positions on;
    // the hook histogram_two_sided=0 / 1 overrides that.
    const char* two_sided_env = tenex_hooks::get("histogram_two_sided");
    const bool two_sided = two_sided_env != nullptr && two_sided_env[0] != '\0'
        ? std::string(two_sided_env) == "1"
        : effective >= kTwoSidedSamples;
    const size_t n_statistics = two_sided ? 3 : 2;
    DeviceBuffer<int64_t> statistics(n_statistics * static_cast<size_t>(n_genes));
    std::vector<int64_t> histogram_offsets(n_genes + 1, 0);
    for (int gene = 0; gene < n_genes; ++gene) histogram_offsets[gene + 1] = histogram_offsets[gene] + b[gene];
    DeviceBuffer<int64_t> histogram_offsets_device(two_sided ? n_genes + 1 : 0);
    DeviceBuffer<int32_t> histograms(two_sided ? static_cast<size_t>(histogram_offsets[n_genes]) : 0);
    DeviceBuffer<int32_t> dominant_row(two_sided ? n_genes : 0);
    if (two_sided) {
        TENEX_CUDA_CHECK(cudaMemcpyAsync(histogram_offsets_device.get(), histogram_offsets.data(),
                                         (n_genes + 1) * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
    }
    pair_offsets_kernel<<<1, 1, 0, stream>>>(n_per_var, n_genes, pair_offsets_device.get());
    rows_of([&](const Bin* row_base, int first, int count) {
        dominant_bin_kernel<Bin><<<count, kBlock, global_bins * sizeof(int32_t), stream>>>(
            row_base, n_per_var + first, row_length, effective, dominant.get() + first, statistics.get() + first,
            two_sided ? histogram_offsets_device.get() + first : nullptr, two_sided ? histograms.get() : nullptr);
    });
    if (pair_count_shared > 48 * 1024) {
        TENEX_CUDA_CHECK(cudaFuncSetAttribute(target_pair_count_kernel<Bin>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              static_cast<int>(pair_count_shared)));
    }
    rows_of([&](const Bin* row_base, int first, int count) {
        target_pair_count_kernel<Bin><<<count, kBlock, pair_count_shared, stream>>>(
            row_base, n_per_var + first, pair_offsets_device.get() + first, row_length, effective, lag, count2.get(),
            shared_counters);
    });
    occupied_count_kernel<<<launch_grid(n_genes), kBlock, 0, stream>>>(
        n_per_var, pair_offsets_device.get(), count2.get(), n_genes, statistics.get() + n_genes);
    if (two_sided) {
        dominant_row_kernel<<<launch_grid(n_genes), kBlock, 0, stream>>>(
            n_per_var, pair_offsets_device.get(), count2.get(), n_genes, effective, dominant_row.get(),
            statistics.get() + 2 * static_cast<size_t>(n_genes));
    }
    TENEX_CUDA_CHECK(cudaGetLastError());
    std::vector<int64_t> statistics_host(n_statistics * static_cast<size_t>(n_genes));
    TENEX_CUDA_CHECK(cudaMemcpyAsync(statistics_host.data(), statistics.get(),
                                     statistics_host.size() * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    const int64_t* others_host = statistics_host.data();
    const int64_t* occupied_host = statistics_host.data() + n_genes;

    // Occupied rows; a target whose occupied rows exceed 3/4 of b_t^2, or with at most 16 rows, keeps all rows
    // (dense), so that small targets need no row information in shared memory.
    std::vector<uint8_t> dense(n_genes, 0);
    std::vector<int32_t> row_count(n_genes, 0);
    std::vector<int64_t> row_offsets(n_genes + 1, 0);
    for (int gene = 0; gene < n_genes; ++gene) {
        const int b2 = b[gene] * b[gene];
        dense[gene] = b2 <= 16 || static_cast<int64_t>(occupied_host[gene]) * 4 > static_cast<int64_t>(b2) * 3;
        row_count[gene] = dense[gene] ? b2 : occupied_host[gene];
        row_offsets[gene + 1] = row_offsets[gene] + occupied_host[gene];
    }
    // The sources and targets of the launches: with a selection, those of its parts (ascending).
    std::vector<int32_t> selected_sources;
    std::vector<int32_t> selected_targets;
    if (selection != nullptr) {
        std::vector<uint8_t> used(n_genes, 0);
        for (const std::vector<int32_t>& part : selection->sources) {
            for (int32_t gene : part) used[gene] |= 1;
        }
        for (const std::vector<int32_t>& part : selection->targets) {
            for (int32_t gene : part) used[gene] |= 2;
        }
        for (int gene = 0; gene < n_genes; ++gene) {
            if (used[gene] & 1) selected_sources.push_back(gene);
            if (used[gene] & 2) selected_targets.push_back(gene);
        }
    }
    // Position lists (4 bytes for each entry): of the sources whose non-dominant share is at most one half (the
    // others skip the dominant samples of their full row) and, with the two-sided counts, of the targets whose
    // samples outside the dominant (future, past) row are at most one half. Which lists exist is planned below from
    // the device memory; the values do not depend on it.
    const std::vector<int32_t>& call_sources = selection != nullptr ? selected_sources : sources;
    std::vector<int64_t> list_entries(n_genes, 0);
    for (int32_t source : call_sources) {
        if (others_host[source] * 2 <= effective) list_entries[source] = others_host[source];
    }
    std::vector<int64_t> target_entries(n_genes, 0);
    if (two_sided) {
        const int64_t* row_others_host = statistics_host.data() + 2 * static_cast<size_t>(n_genes);
        const auto mark = [&](int gene) {
            if (row_others_host[gene] * 2 <= effective) target_entries[gene] = row_others_host[gene];
        };
        if (selection != nullptr) {
            for (int32_t gene : selected_targets) mark(gene);
        } else {
            for (int gene = target_begin; gene < target_end; ++gene) mark(gene);
        }
    }
    std::vector<uint8_t> use_list(n_genes, 0);       // the source lists of the pass being planned or run
    std::vector<uint8_t> in_pass(n_genes, 0);        // the sources of the pass being planned or run

    struct Launch {
        int64_t targets; int n_targets; int64_t sources; int n_sources; size_t shared; int masks; bool established;
        // Mixed plans: the replayed block, class_masked_te_kernel (1: shared memory, 2: global workspace) and its
        // layout bounds (occupied rows, bins, mask words).
        int block = 0; int masked = 0; int r_max = 0; int bt_max = 0; int bs_max = 0; int mask_words = 0;
        int row_space = 0; bool full_order = false;
    };
    // Kernel of the all-pairs shared-memory classes: class_masked_te_kernel (wherever its layout fits a block) with
    // the two-sided counts, else class_te_kernel; the hook histogram_class_kernel=class / masked overrides that.
    const char* class_kernel_env = tenex_hooks::get("histogram_class_kernel");
    const bool all_smem_masked = class_kernel_env != nullptr && class_kernel_env[0] != '\0'
        ? std::string(class_kernel_env) == "masked"
        : two_sided;
    // Classes of dense targets (all rows kept) and sources without position lists (no dominant bin to skip) with
    // at least 8,192 cells per pair (b_t^2 b_s; about b 20) run the established kernel on their pairs: there the
    // class execution saves no samples and replays a 1024-thread block with at most 256 threads (measured on
    // uniform data: faster at b 16, slower at b 24). Same bits either way.
    const bool dense_route = output_offset == 0;
    std::vector<int32_t> members;
    std::vector<Launch> launches;
    const int warps = block_size / 32;
    // Classes of each part (one part without a selection: the targets of the range with all sources): targets by
    // occupied rows, sources by bins (width 4).
    const int64_t edges[] = {32, 64, 96, 128, 192, 256, 384, 512};
    auto target_class = [&](int gene) {
        int c = 0;
        while (c < 8 && row_count[gene] > edges[c]) ++c;
        return c;
    };
    // The launches of the classes of the sources of in_pass (with the lists of use_list).
    const auto plan_launches = [&]() -> bool {
        members.clear();
        launches.clear();
        const int n_parts = selection != nullptr ? static_cast<int>(selection->targets.size()) : 1;
        for (int part = 0; part < n_parts; ++part) {
            const std::vector<int32_t>& part_all = selection != nullptr ? selection->sources[part] : sources;
            std::vector<int32_t> part_sources;
            for (int32_t source : part_all) {
                if (in_pass[source]) part_sources.push_back(source);
            }
            std::vector<std::vector<int32_t>> target_groups(9);
            if (selection != nullptr) {
                for (int32_t gene : selection->targets[part]) target_groups[target_class(gene)].push_back(gene);
            } else {
                for (int gene = target_begin; gene < target_end; ++gene) target_groups[target_class(gene)].push_back(gene);
            }
            int source_classes = 0;
            for (int32_t source : part_sources) source_classes = std::max(source_classes, (b[source] - 1) / 4 + 1);
            std::vector<std::vector<int32_t>> source_groups(source_classes);
            for (int32_t source : part_sources) source_groups[(b[source] - 1) / 4].push_back(source);
            std::vector<int64_t> source_start(source_classes, 0);
            if (mixed) {
                // Sorted by bin count, the shared-memory sources of every target are a prefix of each class.
                for (std::vector<int32_t>& group : source_groups) {
                    std::stable_sort(group.begin(), group.end(), [&](int32_t x, int32_t y) { return b[x] < b[y]; });
                }
            }
            for (int sc = 0; sc < source_classes; ++sc) {
                source_start[sc] = static_cast<int64_t>(members.size());
                members.insert(members.end(), source_groups[sc].begin(), source_groups[sc].end());
            }
            for (int tc = 0; tc < 9 && !mixed; ++tc) {
                const std::vector<int32_t>& group = target_groups[tc];
                if (group.empty()) continue;
                int64_t r_max = 0;
                int r_occupied = 0;
                int bt_max = 0;
                bool has_info = false;
                bool all_dense = true;
                for (int32_t gene : group) {
                    r_max = std::max<int64_t>(r_max, row_count[gene]);
                    r_occupied = std::max(r_occupied, static_cast<int>(occupied_host[gene]));
                    bt_max = std::max(bt_max, b[gene]);
                    has_info = has_info || !dense[gene];
                    all_dense = all_dense && dense[gene];
                }
                const int64_t row_space = plan.use_full_smem ? global_bins : bt_max;
                const int64_t target_start = static_cast<int64_t>(members.size());
                members.insert(members.end(), group.begin(), group.end());
                for (int sc = 0; sc < source_classes; ++sc) {
                    if (source_groups[sc].empty()) continue;
                    int bs_max = 0;
                    for (int32_t source : source_groups[sc]) bs_max = std::max(bs_max, b[source]);
                    size_t shared = static_cast<size_t>(4 * (r_max * bs_max + r_max + bt_max * bs_max + bt_max + warps) +
                                                        (has_info ? 2 * row_space * row_space : 0));
                    // class_te_kernel where its layout fits this GPU (and the bound of the established layout), else
                    // class_masked_te_kernel, in shared memory or a global workspace: the order of the plan either way.
                    const bool class_fits = shared <= plan.shared_limit && shared <= plan.smem_bytes &&
                        row_space * row_space <= kClassRowInfoLimit;
                    // Cell masks of the TE sum (one word per thread of the replayed block) when they fit the same bounds.
                    const size_t mask_bytes = 4 * static_cast<size_t>(block_size);
                    const int masks = class_fits &&
                        shared + mask_bytes <= plan.shared_limit && shared + mask_bytes <= plan.smem_bytes ? 1 : 0;
                    if (masks) shared += mask_bytes;
                    bool no_lists = true;
                    for (int32_t source : source_groups[sc]) no_lists = no_lists && !use_list[source];
                    Launch launch{target_start, static_cast<int>(group.size()), source_start[sc],
                                  static_cast<int>(source_groups[sc].size()), shared, masks,
                                  class_fits && dense_route && all_dense && no_lists &&
                                      plan.smem_bytes <= plan.shared_limit &&
                                      static_cast<int64_t>(bt_max) * bt_max * bs_max >= 8192};
                    if ((all_smem_masked || !class_fits) && !launch.established) {
                        const int64_t bs_space = plan.use_full_smem ? global_bins : bs_max;
                        const int64_t cells = row_space * row_space * bs_space;
                        const int mask_words = static_cast<int>((cells + 32LL * block_size - 1) / (32LL * block_size));
                        const bool masked_fits = masked_slice_bytes(r_occupied, bt_max, bs_max, mask_words, block_size,
                                                                    static_cast<int>(row_space)) + 256 <= plan.shared_limit;
                        if (masked_fits || !class_fits) {
                            launch.masked = masked_fits ? 1 : 2;
                            launch.block = block_size;
                            launch.r_max = r_occupied;
                            launch.bt_max = bt_max;
                            launch.bs_max = bs_max;
                            launch.mask_words = mask_words;
                            launch.row_space = static_cast<int>(row_space);
                            launch.full_order = plan.use_full_smem;
                        }
                    }
                    launches.push_back(launch);
                }
            }
            if (mixed) {
                // A pair is a shared-memory pair of the plan when its source has at most fit_source[b_t] bins (the rule of
                // build_te_plan). The targets of a (target class, source class) are split by the number of class sources
                // within that bound (at most 5 values, a class spans 4 bin counts): the sources below it replay the block
                // of adaptive_te_kernel, the others the block of exact_gmem_te_kernel. Each part runs
                // class_masked_te_kernel in shared memory when its layout fits a block, else class_te_kernel when that
                // layout fits with one-word masks that cover every cell, else class_masked_te_kernel in a global workspace
                // (the scan of class_te_kernel over b_t^2 b_s cells costs more there: skin without coarsening, FSBW kp 0.1).
                // Dense classes of shared-memory pairs without position lists keep the established route as above.
                std::vector<int> fit_source(static_cast<size_t>(global_bins) + 1, 0);
                for (int bt = 1; bt <= global_bins; ++bt) {
                    int lo = 0;
                    int hi = global_bins;
                    while (lo < hi) {
                        const int mid = lo + (hi - lo + 1) / 2;
                        if (pair_shared_bytes(bt, mid, plan.warps) <= plan.order_limit) lo = mid;
                        else hi = mid - 1;
                    }
                    fit_source[bt] = lo;
                }
                // The test hook histogram_mixed_kernel=class / masked / global forces the kernel of every part that is
                // not routed to adaptive_te_kernel (class: class_te_kernel wherever its layout fits; masked:
                // class_masked_te_kernel, in shared memory when its layout fits; global: class_masked_te_kernel in the
                // global workspace). The values do not depend on it.
                const char* forced_env = tenex_hooks::get("histogram_mixed_kernel");
                const std::string forced = forced_env == nullptr ? "" : forced_env;
                if (!forced.empty() && forced != "class" && forced != "masked" && forced != "global") {
                    throw std::invalid_argument("the hook histogram_mixed_kernel must be class, masked or global");
                }
                std::vector<int32_t> class_bins;
                for (int tc = 0; tc < 9; ++tc) {
                    const std::vector<int32_t>& group = target_groups[tc];
                    if (group.empty()) continue;
                    for (int sc = 0; sc < source_classes; ++sc) {
                        const std::vector<int32_t>& class_sources = source_groups[sc];
                        const int m = static_cast<int>(class_sources.size());
                        if (m == 0) continue;
                        class_bins.resize(m);
                        for (int k = 0; k < m; ++k) class_bins[k] = b[class_sources[k]];
                        std::map<int, std::vector<int32_t>> parts;
                        for (int32_t gene : group) {
                            const int split = static_cast<int>(std::upper_bound(class_bins.begin(), class_bins.end(),
                                                                                fit_source[b[gene]]) - class_bins.begin());
                            parts[split].push_back(gene);
                        }
                        for (const auto& part : parts) {
                            const int split = part.first;
                            const std::vector<int32_t>& genes = part.second;
                            int64_t r_max = 0;
                            int r_occupied = 0;
                            int bt_max = 0;
                            bool has_info = false;
                            bool all_dense = true;
                            for (int32_t gene : genes) {
                                r_max = std::max<int64_t>(r_max, row_count[gene]);
                                r_occupied = std::max(r_occupied, static_cast<int>(occupied_host[gene]));
                                bt_max = std::max(bt_max, b[gene]);
                                has_info = has_info || !dense[gene];
                                all_dense = all_dense && dense[gene];
                            }
                            const int64_t target_start = static_cast<int64_t>(members.size());
                            members.insert(members.end(), genes.begin(), genes.end());
                            for (int global_part = 0; global_part < 2; ++global_part) {
                                const int first = global_part ? split : 0;
                                const int count = global_part ? m - split : split;
                                if (count == 0) continue;
                                const int block = global_part ? gmem_block_size : block_size;
                                const int bs_max = class_bins[first + count - 1];
                                bool no_lists = true;
                                for (int k = first; k < first + count; ++k) {
                                    no_lists = no_lists && !use_list[class_sources[k]];
                                }
                                const size_t shared = static_cast<size_t>(
                                    4 * (r_max * bs_max + r_max + static_cast<int64_t>(bt_max) * bs_max + bt_max +
                                         block / 32) +
                                    (has_info ? 2 * static_cast<int64_t>(bt_max) * bt_max : 0));
                                const bool class_fits = shared <= plan.shared_limit &&
                                    static_cast<int64_t>(bt_max) * bt_max <= kClassRowInfoLimit;
                                const size_t mask_bytes = 4 * static_cast<size_t>(block);
                                const int masks = class_fits && shared + mask_bytes <= plan.shared_limit ? 1 : 0;
                                const int64_t cells = static_cast<int64_t>(bt_max) * bt_max * bs_max;
                                const int mask_words = static_cast<int>((cells + 32LL * block - 1) / (32LL * block));
                                const bool masked_fits =
                                    masked_slice_bytes(r_occupied, bt_max, bs_max, mask_words, block, bt_max) + 256 <=
                                    plan.shared_limit;
                                Launch launch{target_start, static_cast<int>(genes.size()), source_start[sc] + first, count,
                                              shared + (masks ? mask_bytes : 0), masks, false};
                                launch.block = block;
                                launch.r_max = r_occupied;
                                launch.bt_max = bt_max;
                                launch.bs_max = bs_max;
                                launch.mask_words = mask_words;
                                launch.row_space = bt_max;
                                if (!global_part && dense_route && all_dense && no_lists && cells >= 8192 &&
                                    plan.smem_bytes <= plan.shared_limit) {
                                    launch.established = true;
                                } else {
                                    launch.masked = masked_fits ? 1 : (masks && cells <= 32LL * block ? 0 : 2);
                                }
                                if (!launch.established && !forced.empty()) {
                                    if (forced == "global") launch.masked = 2;
                                    else if (forced == "masked" || !class_fits) launch.masked = masked_fits ? 1 : 2;
                                    else launch.masked = 0;
                                }
                                launches.push_back(launch);
                            }
                        }
                    }
                }
            }
        }
        for (const Launch& launch : launches) {
            const int64_t grid = static_cast<int64_t>(launch.n_targets) *
                ((launch.n_sources + kClassSources - 1) / kClassSources);
            if (grid > std::numeric_limits<int32_t>::max()) return false;
        }
        return true;
    };

    std::vector<int32_t> slots;
    if (restricted) {
        slots.assign(n_vars, -1);
        for (size_t slot = 0; slot < plan.source_ids_host.size(); ++slot) {
            slots[plan.source_ids_host[slot]] = static_cast<int32_t>(slot);
        }
    }
    int multiprocessors = 0;
    {
        int device = 0;
        TENEX_CUDA_CHECK(cudaGetDevice(&device));
        TENEX_CUDA_CHECK(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device));
    }
    // The layout of the class_masked_te_kernel launches of `launches` (their device pointers are set per pass) and
    // the grid of each: as many blocks as can be resident, at most its items. Returns the global workspace those
    // grids take (one slice for each block of a global-workspace launch).
    const auto masked_layout = [&](std::vector<MaskedLaunch>& masked_launches, int64_t& slice_max) -> int64_t {
        masked_launches.assign(launches.size(), MaskedLaunch{});
        int64_t workspace = 0;
        if constexpr (std::is_same<Bin, uint8_t>::value) {
            const MaskedLaunchArguments no_arguments{};
            for (size_t index = 0; index < launches.size(); ++index) {
                const Launch& launch = launches[index];
                if (!launch.masked) continue;
                MaskedLaunch& masked = masked_launches[index];
                masked.n_targets = launch.n_targets;
                masked.n_sources = launch.n_sources;
                masked.r_max = launch.r_max;
                masked.bt_max = launch.bt_max;
                masked.bs_max = launch.bs_max;
                masked.mask_words = launch.mask_words;
                masked.row_space = launch.row_space;
                masked.full_order = launch.full_order;
                masked.two_sided = two_sided;
                masked.slice = masked_slice_bytes(launch.r_max, launch.bt_max, launch.bs_max, launch.mask_words,
                                                  launch.block, launch.row_space);
                const int64_t items = static_cast<int64_t>(launch.n_targets) *
                    ((launch.n_sources + kClassSources - 1) / kClassSources);
                const int per_multiprocessor = masked_kernel_dispatch<Bin, Shifted>(
                    launch.block, launch.masked == 2, true, no_arguments, masked, stream);
                const int64_t grid = std::max<int64_t>(
                    1, std::min<int64_t>(items, static_cast<int64_t>(per_multiprocessor) * multiprocessors));
                masked.grid = static_cast<unsigned int>(grid);
                if (launch.masked == 2) {
                    slice_max = std::max<int64_t>(slice_max, static_cast<int64_t>(masked.slice));
                    workspace = std::max<int64_t>(workspace, grid * static_cast<int64_t>(masked.slice));
                }
            }
        }
        return workspace;
    };

    // Memory plan. The position lists are planned from the bytes they need and the device memory available to this
    // call (the free memory, with the unused memory cached by PyTorch released when the free memory is short),
    // after the other allocations of the call: the plan copy, the occupied rows, the item counters, the global
    // workspace of the masked launches and the chunk of routed pair ids. Every allocation is counted in 2 MiB
    // segments. When all lists fit, one pass runs every source with its list and every target with its list; when
    // the source lists fit, one pass runs every source with its list and the target lists fill the rest, shortest
    // first; otherwise the sources run in passes of consecutive sources whose lists fit, without target lists, so
    // that every source with a list candidate has its list while memory exists. The values do not depend on the
    // plan: every pass computes its pairs with the same integer counts and the same order of the TE sum.
    // The device bytes of one allocation as cudaMalloc takes it, and of a list of allocations (allocated_bytes).
    const auto segments = [](int64_t bytes) {
        return bytes <= 0 ? int64_t{0} : static_cast<int64_t>(allocated_bytes({static_cast<size_t>(bytes)}));
    };
    const auto counted = [](std::initializer_list<int64_t> bytes) {
        std::vector<size_t> sizes;
        for (int64_t size : bytes) sizes.push_back(static_cast<size_t>(std::max<int64_t>(size, 0)));
        return static_cast<int64_t>(allocated_bytes(sizes));
    };
    auto align8 = [](size_t bytes) { return (bytes + 7) / 8 * 8; };
    const size_t at_rows = 0;
    const size_t at_lists = at_rows + align8((n_genes + 1) * sizeof(int64_t));
    const size_t at_members = at_lists + align8((n_genes + 1) * sizeof(int64_t));
    const auto packed_size = [&](size_t n_members) {
        return at_members + align8(n_members * sizeof(int32_t)) + align8(slots.size() * sizeof(int32_t)) +
            align8(n_genes) + align8(n_genes);
    };
    for (int32_t source : call_sources) {
        in_pass[source] = 1;
        use_list[source] = list_entries[source] > 0;
    }
    if (!plan_launches()) return false;
    std::vector<MaskedLaunch> masked_launches;
    int64_t slice_max = 0;
    const int64_t workspace_wanted = masked_layout(masked_launches, slice_max);
    int n_masked_all = 0;
    for (const Launch& launch : launches) n_masked_all += launch.masked != 0;
    const int64_t fixed = counted({static_cast<int64_t>(packed_size(members.size())),
                                   2 * std::max<int64_t>(row_offsets[n_genes], 1),
                                   4 * static_cast<int64_t>(n_masked_all),
                                   two_sided ? 8 * static_cast<int64_t>(n_genes + 1) : 0, two_sided ? n_genes : 0});
    int64_t source_total = 0;
    int64_t largest_source = 0;
    for (int32_t source : call_sources) {
        source_total += 4 * list_entries[source];
        largest_source = std::max(largest_source, 4 * list_entries[source]);
    }
    int64_t target_total = 0;
    for (int gene = 0; gene < n_genes; ++gene) target_total += 4 * target_entries[gene];
    if (need_out != nullptr) {
        // The statistics of the call, the allocations of its plan, the global workspace and the lists of every
        // source. A rotation of the source rows (the surrogates) moves at most `lag` samples of a row across the end
        // of the present positions, so the lists of another rotation hold at most `lag` entries more per source. The
        // target lists are not counted: they take what the plan leaves.
        const int64_t prep = counted({8 * static_cast<int64_t>(n_genes + 1), 4 * std::max<int64_t>(count2_size, 1),
                                      4 * static_cast<int64_t>(n_genes),
                                      8 * static_cast<int64_t>(n_statistics) * n_genes,
                                      two_sided ? 8 * static_cast<int64_t>(n_genes + 1) : 0,
                                      two_sided ? 4 * histogram_offsets[n_genes] : 0,
                                      two_sided ? 4 * static_cast<int64_t>(n_genes) : 0});
        int64_t listed = 0;
        for (int32_t source : call_sources) listed += list_entries[source] > 0;
        *need_out = prep + fixed + segments(workspace_wanted) + segments(source_total + 4 * lag * listed);
        return true;
    }
    const int64_t override_bytes = list_override_bytes();
    const int64_t available = available_device_bytes(
        fixed + segments(workspace_wanted) + segments(source_total) + segments(target_total));
    const int64_t room = available - fixed;
    if (room < segments(slice_max)) return false;   // the established kernels need no workspace
    // The global workspace keeps its grids when the room also holds the longest single source list, else it takes
    // what that list leaves (whole slices, at least one).
    int64_t workspace_bytes = workspace_wanted;
    if (workspace_wanted > 0 && segments(workspace_wanted) + segments(largest_source) > room) {
        const int64_t rest = std::max<int64_t>(room - segments(largest_source), segments(slice_max)) -
            (int64_t{2} << 20);
        workspace_bytes = std::max<int64_t>(slice_max, rest / slice_max * slice_max);
    }
    // The test-only override sets the bytes the lists may take, counted without segments.
    const auto charged = [&](int64_t bytes) { return override_bytes >= 0 ? bytes : segments(bytes); };
    const int64_t list_room = override_bytes >= 0
        ? std::min<int64_t>(override_bytes, room - segments(workspace_bytes))
        : room - segments(workspace_bytes);
    struct Pass {
        std::vector<int32_t> sources;
        std::vector<int32_t> listed;
        bool target_lists = false;
    };
    std::vector<Pass> passes;
    if (charged(source_total) <= list_room) {
        passes.emplace_back();
        passes.back().sources = call_sources;
        for (int32_t source : call_sources) {
            if (list_entries[source] > 0) passes.back().listed.push_back(source);
        }
        passes.back().target_lists = two_sided;
    } else {
        passes.emplace_back();
        int64_t pass_bytes = 0;
        for (int32_t source : call_sources) {
            const int64_t bytes = 4 * list_entries[source];
            const bool listable = bytes > 0 && charged(bytes) <= list_room;
            if (listable && charged(pass_bytes + bytes) > list_room) {
                passes.emplace_back();
                pass_bytes = 0;
            }
            passes.back().sources.push_back(source);
            if (listable) {
                passes.back().listed.push_back(source);
                pass_bytes += bytes;
            }
        }
    }
    // The target lists of a single pass, shortest first, in the room the source lists leave.
    std::vector<uint8_t> use_target_list(n_genes, 0);
    std::vector<int64_t> target_list_offsets(n_genes + 1, 0);
    if (passes.size() == 1 && passes.front().target_lists) {
        int64_t used = 0;
        for (int32_t source : passes.front().listed) used += 4 * list_entries[source];
        std::vector<int32_t> target_candidates;
        for (int gene = 0; gene < n_genes; ++gene) {
            if (target_entries[gene] > 0) target_candidates.push_back(gene);
        }
        std::sort(target_candidates.begin(), target_candidates.end(), [&](int32_t x, int32_t y) {
            return target_entries[x] != target_entries[y] ? target_entries[x] < target_entries[y] : x < y;
        });
        int64_t target_used = 0;
        for (int32_t gene : target_candidates) {
            const int64_t bytes = 4 * target_entries[gene];
            if (charged(used) + charged(target_used + bytes) > list_room) break;
            target_used += bytes;
            use_target_list[gene] = 1;
        }
        for (int gene = 0; gene < n_genes; ++gene) {
            target_list_offsets[gene + 1] = target_list_offsets[gene] + (use_target_list[gene] ? target_entries[gene] : 0);
        }
    }
    last_class_plan.passes = static_cast<int>(passes.size());
    last_class_plan.listed_sources = 0;
    last_class_plan.list_candidates = 0;
    for (const Pass& pass : passes) last_class_plan.listed_sources += static_cast<int64_t>(pass.listed.size());
    for (int32_t source : call_sources) last_class_plan.list_candidates += list_entries[source] > 0;
    last_class_plan.listed_targets = 0;
    for (int gene = 0; gene < n_genes; ++gene) last_class_plan.listed_targets += use_target_list[gene];

    // Target lists (one pass only) and the global workspace stay for every pass.
    DeviceBuffer<int64_t> target_list_offsets_device(two_sided ? n_genes + 1 : 0);
    DeviceBuffer<uint8_t> use_target_list_device(two_sided ? n_genes : 0);
    DeviceBuffer<uint32_t> target_list(two_sided ? static_cast<size_t>(std::max<int64_t>(target_list_offsets[n_genes], 1))
                                                 : 0);
    if (two_sided) {
        TENEX_CUDA_CHECK(cudaMemcpyAsync(target_list_offsets_device.get(), target_list_offsets.data(),
                                         (n_genes + 1) * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
        TENEX_CUDA_CHECK(cudaMemcpyAsync(use_target_list_device.get(), use_target_list.data(), n_genes,
                                         cudaMemcpyHostToDevice, stream));
        if (target_list_offsets[n_genes] > 0) {
            rows_of([&](const Bin* row_base, int first, int count) {
                target_list_kernel<Bin><<<count, kBlock, 0, stream>>>(
                    row_base, n_per_var + first, dominant_row.get() + first, target_list_offsets_device.get() + first,
                    use_target_list_device.get() + first, row_length, effective, lag, target_list.get());
            });
        }
    }
    DeviceBuffer<unsigned char> masked_workspace(static_cast<size_t>(workspace_bytes));
    DeviceBuffer<int64_t> routed_pairs;
    std::vector<int64_t> routed_host;

    // (the launches were planned with the lists of every source that has one: a pass that lists fewer, also a single
    // pass whose lists do not fit the room, plans them again with its own lists)
    int64_t list_candidates = 0;
    for (int32_t source : call_sources) list_candidates += list_entries[source] > 0;
    for (size_t pass_index = 0; pass_index < passes.size(); ++pass_index) {
        const Pass& pass = passes[pass_index];
        if (passes.size() > 1 || static_cast<int64_t>(pass.listed.size()) != list_candidates) {
            std::fill(in_pass.begin(), in_pass.end(), 0);
            std::fill(use_list.begin(), use_list.end(), 0);
            for (int32_t source : pass.sources) in_pass[source] = 1;
            for (int32_t source : pass.listed) use_list[source] = 1;
            if (!plan_launches()) {
                throw std::runtime_error("the launches of a pass of sources could not be planned");
            }
            slice_max = 0;
            masked_layout(masked_launches, slice_max);
        }
        std::vector<int64_t> list_offsets(n_genes + 1, 0);
        for (int gene = 0; gene < n_genes; ++gene) {
            list_offsets[gene + 1] = list_offsets[gene] + (use_list[gene] ? list_entries[gene] : 0);
        }
        // The room the lists of this pass leave, for the pair ids of the classes routed to the established kernel.
        const int64_t routed_room = room - segments(workspace_bytes) - segments(4 * list_offsets[n_genes]) -
            segments(4 * target_list_offsets[n_genes]);
        // Packed plan: row offsets, list offsets (int64), members, source slots (int32), dense, list flags (uint8).
        const size_t at_slots = at_members + align8(members.size() * sizeof(int32_t));
        const size_t at_dense = at_slots + align8(slots.size() * sizeof(int32_t));
        const size_t at_use = at_dense + align8(n_genes);
        const size_t packed_bytes = packed_size(members.size());
        std::vector<unsigned char> packed(packed_bytes, 0);
        std::memcpy(packed.data() + at_rows, row_offsets.data(), (n_genes + 1) * sizeof(int64_t));
        std::memcpy(packed.data() + at_lists, list_offsets.data(), (n_genes + 1) * sizeof(int64_t));
        std::memcpy(packed.data() + at_members, members.data(), members.size() * sizeof(int32_t));
        if (!slots.empty()) std::memcpy(packed.data() + at_slots, slots.data(), slots.size() * sizeof(int32_t));
        std::memcpy(packed.data() + at_dense, dense.data(), n_genes);
        std::memcpy(packed.data() + at_use, use_list.data(), n_genes);
        DeviceBuffer<unsigned char> packed_device(packed_bytes);
        TENEX_CUDA_CHECK(cudaMemcpyAsync(packed_device.get(), packed.data(), packed_bytes, cudaMemcpyHostToDevice,
                                         stream));
        const int64_t* row_offsets_device = reinterpret_cast<const int64_t*>(packed_device.get() + at_rows);
        const int64_t* list_offsets_device = reinterpret_cast<const int64_t*>(packed_device.get() + at_lists);
        const int32_t* members_device = reinterpret_cast<const int32_t*>(packed_device.get() + at_members);
        const int32_t* source_slots = restricted ? reinterpret_cast<const int32_t*>(packed_device.get() + at_slots)
                                                 : nullptr;
        const uint8_t* dense_device = packed_device.get() + at_dense;
        const uint8_t* use_list_device = packed_device.get() + at_use;
        DeviceBuffer<uint16_t> rows(static_cast<size_t>(std::max<int64_t>(row_offsets[n_genes], 1)));
        DeviceBuffer<uint32_t> list(static_cast<size_t>(std::max<int64_t>(list_offsets[n_genes], 1)));
        occupied_rows_kernel<<<launch_grid(n_genes), kBlock, 0, stream>>>(
            n_per_var, pair_offsets_device.get(), count2.get(), row_offsets_device, n_genes, rows.get());
        if (list_offsets[n_genes] > 0) {
            rows_of([&](const Bin* row_base, int first, int count) {
                source_list_kernel<Bin><<<count, kBlock, 0, stream>>>(
                    row_base, dominant.get() + first, list_offsets_device + first, use_list_device + first, row_length,
                    effective, list.get());
            });
        }
        TENEX_CUDA_CHECK(cudaGetLastError());

        // class_masked_te_kernel launches: the grids of the layout, those of the global-workspace launches within
        // the workspace of the plan.
        DeviceBuffer<unsigned int> masked_counters;
        const MaskedLaunchArguments masked_arguments{
            bins, n_per_var, dominant.get(), list_offsets_device, use_list_device, list.get(), pair_offsets_device.get(),
            count2.get(), row_offsets_device, rows.get(), source_slots, output, n_vars, row_length, effective, lag,
            output_offset, global_bins,
            TwoSidedInputs{histogram_offsets_device.get(), histograms.get(), dominant_row.get(),
                           target_list_offsets_device.get(), use_target_list_device.get(), target_list.get()},
            source_offset, shifted_sources};
        if constexpr (std::is_same<Bin, uint8_t>::value) {
            int n_masked = 0;
            for (const Launch& launch : launches) n_masked += launch.masked != 0;
            if (n_masked > 0) {
                masked_counters.reset(static_cast<size_t>(n_masked));
                TENEX_CUDA_CHECK(cudaMemsetAsync(masked_counters.get(), 0, n_masked * sizeof(unsigned int), stream));
                int counter = 0;
                for (size_t index = 0; index < launches.size(); ++index) {
                    const Launch& launch = launches[index];
                    if (!launch.masked) continue;
                    MaskedLaunch& masked = masked_launches[index];
                    masked.targets = members_device + launch.targets;
                    masked.sources = members_device + launch.sources;
                    masked.counter = masked_counters.get() + counter++;
                    masked.workspace = nullptr;
                    if (launch.masked == 2) {
                        masked.grid = static_cast<unsigned int>(std::max<int64_t>(1, std::min<int64_t>(
                            masked.grid, workspace_bytes / static_cast<int64_t>(masked.slice))));
                        masked.workspace = masked_workspace.get();
                    }
                }
            }
        }

        for (size_t launch_index = 0; launch_index < launches.size(); ++launch_index) {
            const Launch& launch = launches[launch_index];
            if (launch.masked) {
                if constexpr (std::is_same<Bin, uint8_t>::value) {
                    masked_kernel_dispatch<Bin, Shifted>(launch.block, launch.masked == 2, false, masked_arguments,
                                                masked_launches[launch_index], stream);
                }
                continue;
            }
            if (launch.established) {
                // The pairs of the class through the established kernel, with its geometry and shared memory.
                routed_host.clear();
                for (int ti = 0; ti < launch.n_targets; ++ti) {
                    const int target = members[launch.targets + ti];
                    for (int si = 0; si < launch.n_sources; ++si) {
                        const int source = Shifted ? members[launch.sources + si] - source_offset
                                                   : members[launch.sources + si];
                        if (source == target) continue;
                        routed_host.push_back(restricted
                            ? static_cast<int64_t>(slots[source]) * (n_vars - 1) + (target < source ? target : target - 1)
                            : static_cast<int64_t>(target) * (n_vars - 1) + (source < target ? source : source - 1));
                    }
                }
                // The pair ids go to the device in chunks of the room the lists of the pass leave (all at once when
                // they fit), at most 2^31 - 1 blocks for each launch (the grid limit).
                const int64_t chunk = std::max<int64_t>(1, std::min<int64_t>(
                    {static_cast<int64_t>(routed_host.size()), routed_room / 8,
                     static_cast<int64_t>(std::numeric_limits<int32_t>::max())}));
                if (routed_pairs.size() < static_cast<size_t>(chunk)) routed_pairs.reset(static_cast<size_t>(chunk));
                for (int64_t begin = 0; begin < static_cast<int64_t>(routed_host.size()); begin += chunk) {
                    const int64_t count = std::min<int64_t>(chunk, static_cast<int64_t>(routed_host.size()) - begin);
                    TENEX_CUDA_CHECK(cudaMemcpyAsync(routed_pairs.get(), routed_host.data() + begin,
                                                     count * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
                    if (plan.use_full_smem) {
                        TENEX_CUDA_CHECK(cudaFuncSetAttribute(full_smem_te_kernel<Bin, Shifted>,
                                                              cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                              static_cast<int>(plan.smem_bytes)));
                        full_smem_te_kernel<Bin, Shifted><<<static_cast<unsigned int>(count), block_size, plan.smem_bytes,
                                                   stream>>>(
                            bins, source_ids_device, routed_pairs.get(), output, n_vars, n_time, n_components, tau,
                            restricted ? static_cast<int>(plan.source_ids_host.size()) : 0, plan.global_bins, 0, count,
                            source_offset, shifted_sources);
                    } else {
                        TENEX_CUDA_CHECK(cudaFuncSetAttribute(adaptive_te_kernel<Bin, Shifted>,
                                                              cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                              static_cast<int>(plan.smem_bytes)));
                        adaptive_te_kernel<Bin, Shifted><<<static_cast<unsigned int>(count), block_size, plan.smem_bytes,
                                                  stream>>>(
                            bins, n_per_var, source_ids_device, routed_pairs.get(), output, n_vars, n_time,
                            n_components, tau, restricted ? static_cast<int>(plan.source_ids_host.size()) : 0, 0, count,
                            source_offset, shifted_sources);
                    }
                    TENEX_CUDA_CHECK(cudaGetLastError());
                    // The host vector is reused by the next class only after these copies have been read.
                    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
                }
                continue;
            }
            const unsigned int grid = static_cast<unsigned int>(static_cast<int64_t>(launch.n_targets) *
                ((launch.n_sources + kClassSources - 1) / kClassSources));
            const int32_t* targets = members_device + launch.targets;
            const int32_t* class_sources = members_device + launch.sources;
    #define TENEX_CLASS_LAUNCH(FO, PP, JJ)                                                                   \
            launch_class_kernel<Bin, FO, PP, JJ, Shifted>(                                                  \
                launch.shared, grid, stream, bins, n_per_var, dominant.get(), list_offsets_device,           \
                use_list_device, list.get(), pair_offsets_device.get(), count2.get(),                       \
                row_offsets_device, rows.get(), dense_device, targets, launch.n_targets,                    \
                class_sources, launch.n_sources, source_slots, output, n_vars,                              \
                row_length, effective, lag, global_bins, launch.masks, output_offset, source_offset,         \
                shifted_sources)
            int launch_P = P;
            int launch_J = J;
            if (launch.block != 0) replay_geometry(launch.block, launch_P, launch_J);
            if (plan.use_full_smem) {
                if (launch_P == 128) TENEX_CLASS_LAUNCH(true, 128, 1);
                else if (launch_J == 1) TENEX_CLASS_LAUNCH(true, 256, 1);
                else if (launch_J == 2) TENEX_CLASS_LAUNCH(true, 256, 2);
                else TENEX_CLASS_LAUNCH(true, 256, 4);
            } else {
                if (launch_P == 128) TENEX_CLASS_LAUNCH(false, 128, 1);
                else if (launch_J == 1) TENEX_CLASS_LAUNCH(false, 256, 1);
                else if (launch_J == 2) TENEX_CLASS_LAUNCH(false, 256, 2);
                else TENEX_CLASS_LAUNCH(false, 256, 4);
            }
    #undef TENEX_CLASS_LAUNCH
        }
    }
    TENEX_CUDA_CHECK(cudaGetLastError());
    clear_one_bin_pairs(plan, n_per_var, source_ids_device, output, n_vars,
                        restricted ? static_cast<int>(plan.source_ids_host.size()) : 0, target_begin, target_end,
                        output_offset, stream);
    // The device buffers above are released when this function returns; cudaFree waits for the launches.
    return true;
}

// Returns true when the class execution ran the plan.
template <typename Bin, bool Shifted>
bool launch_te_plan_impl(
    TeExecutionPlan& plan,
    const Bin* bins,
    const int32_t* n_per_var,
    const int32_t* source_ids,
    float* output,
    int n_vars,
    int64_t n_time,
    int n_components,
    int tau,
    int n_sources,
    int block_size,
    int gmem_block_size,
    cudaStream_t stream,
    int source_offset = 0,
    const Bin* shifted_sources = nullptr) {
    // source_offset: the sources are rows source + source_offset of the per-gene arrays (see launch_te_classes);
    // n_per_var then holds the bin counts of all those rows. The bins of the shifted sources are the rows of
    // shifted_sources, or without it the rows after the observed ones in bins.
    if (Shifted && shifted_sources == nullptr) {
        shifted_sources = bins + static_cast<int64_t>(source_offset) * n_time * n_components;
    }
    const bool classes = (plan.implicit_all_smem || plan.mixed_classes) &&
        launch_te_classes_impl<Bin, Shifted>(plan, bins, n_per_var, output, n_vars, n_time, n_components, tau,
                                             block_size, stream, 0, -1, 0, source_ids, gmem_block_size, nullptr,
                                             source_offset, nullptr, shifted_sources);
    if (!classes && plan.mixed_classes) {
        // The class execution declined (before any launch): the listed plan of the established kernels instead,
        // for this call and the following ones.
        const std::vector<int32_t> n_per_var_host = plan.n_per_var_host;
        const std::vector<int32_t> source_ids_host = plan.source_ids_host;
        plan = build_te_plan(n_per_var_host, n_vars, source_ids_host, plan.n_pairs, plan.shared_limit, plan.warps,
                             false, stream, false, {}, plan.global_bins);
    }
    // The pairs of the shared-memory kernels on a GPU whose shared memory is below their layout (the plan follows
    // kOrderSharedBytes): exact_gmem_te_kernel with the same block and layout, in chunks with a uniform workspace.
    const auto run_shared_order_in_global = [&](int64_t total, bool implicit_ids, bool full_order) {
        const int64_t per_pair = static_cast<int64_t>((plan.smem_bytes + 3) / 4);
        // Chunks of the pairs whose workspaces (count3 and marginals) and, with implicit ids, ids fit in the memory
        // that is plannable now with the id buffer of the plan given back (all pairs in one chunk when they fit); a
        // chunk is one launch of one block per pair, so it holds at most INT_MAX pairs (the grid size).
        if (implicit_ids) plan.smem_chunk_ids.release();
        const auto chunk_sizes = [&](int64_t pairs) {
            const size_t workspace = static_cast<size_t>(pairs * per_pair) * sizeof(int32_t);
            return implicit_ids
                ? std::vector<size_t>{static_cast<size_t>(pairs) * sizeof(int64_t), workspace, workspace}
                : std::vector<size_t>{workspace, workspace};
        };
        const int64_t chunk = fitting_items(total, std::numeric_limits<int>::max(), plannable_for(chunk_sizes(total)),
                                            chunk_sizes);
        if (implicit_ids) plan.smem_chunk_ids.reset(static_cast<size_t>(chunk));
        DeviceBuffer<int32_t> count3(static_cast<size_t>(std::min(chunk, total) * per_pair));
        DeviceBuffer<float> marginals(static_cast<size_t>(std::min(chunk, total) * per_pair));
        for (int64_t first = 0; first < total; first += chunk) {
            const int64_t count = std::min(chunk, total - first);
            const int64_t* ids = nullptr;
            if (implicit_ids) {
                implicit_pair_ids_kernel<<<launch_grid(count), kBlock, 0, stream>>>(
                    plan.smem_offsets.get(), plan.smem_order.get(), plan.smem_rank.get(), source_ids, n_vars,
                    n_sources, first, count, plan.smem_chunk_ids.get());
                ids = plan.smem_chunk_ids.get();
            }
            TENEX_CUDA_CHECK(cudaMemsetAsync(count3.get(), 0, static_cast<size_t>(count * per_pair) * sizeof(int32_t),
                                             stream));
            if (full_order) {
                exact_gmem_te_kernel<Bin, true, Shifted><<<static_cast<unsigned int>(count), block_size, 0, stream>>>(
                    bins, n_per_var, source_ids, ids, nullptr, nullptr, count3.get(), marginals.get(), output, n_vars,
                    n_time, n_components, tau, n_sources, count, plan.global_bins, ids ? 0 : first, per_pair,
                    per_pair, source_offset, shifted_sources);
            } else {
                exact_gmem_te_kernel<Bin, false, Shifted><<<static_cast<unsigned int>(count), block_size, 0,
                                                            stream>>>(
                    bins, n_per_var, source_ids, ids, nullptr, nullptr, count3.get(), marginals.get(), output, n_vars,
                    n_time, n_components, tau, n_sources, count, plan.global_bins, ids ? 0 : first, per_pair,
                    per_pair, source_offset, shifted_sources);
            }
            TENEX_CUDA_CHECK(cudaGetLastError());
        }
    };
    const bool shared_on_device = plan.smem_bytes <= plan.shared_limit;
    if (classes) {
        // the plan ran by classes
    } else if (plan.implicit_all_smem && !shared_on_device) {
        run_shared_order_in_global(plan.n_pairs, false, plan.use_full_smem);
    } else if (!plan.implicit_all_smem && plan.smem_pair_count > 0 && !shared_on_device) {
        run_shared_order_in_global(plan.smem_pair_count, true, false);
    } else if (plan.implicit_all_smem) {
        if (plan.use_full_smem) {
            TENEX_CUDA_CHECK(cudaFuncSetAttribute(
                full_smem_te_kernel<Bin, Shifted>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(plan.smem_bytes)));
            // (one block per pair: launches of at most INT_MAX pairs, the grid size, from pair_offset)
            for (int64_t first = 0; first < plan.n_pairs; first += std::numeric_limits<int>::max()) {
                const int64_t count = std::min<int64_t>(std::numeric_limits<int>::max(), plan.n_pairs - first);
                full_smem_te_kernel<Bin, Shifted><<<static_cast<unsigned int>(count),
                                           block_size, plan.smem_bytes, stream>>>(
                    bins, source_ids, nullptr, output, n_vars, n_time,
                    n_components, tau, n_sources, plan.global_bins, first,
                    count, source_offset, shifted_sources);
            }
        } else {
            TENEX_CUDA_CHECK(cudaFuncSetAttribute(
                adaptive_te_kernel<Bin, Shifted>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(plan.smem_bytes)));
            for (int64_t first = 0; first < plan.n_pairs; first += std::numeric_limits<int>::max()) {
                const int64_t count = std::min<int64_t>(std::numeric_limits<int>::max(), plan.n_pairs - first);
                adaptive_te_kernel<Bin, Shifted><<<static_cast<unsigned int>(count),
                                          block_size, plan.smem_bytes, stream>>>(
                    bins, n_per_var, source_ids, nullptr, output, n_vars, n_time,
                    n_components, tau, n_sources, first, count, source_offset, shifted_sources);
            }
        }
    } else if (plan.smem_pair_count > 0) {
        TENEX_CUDA_CHECK(cudaFuncSetAttribute(
            adaptive_te_kernel<Bin, Shifted>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(plan.smem_bytes)));
        const int64_t chunk = static_cast<int64_t>(plan.smem_chunk_ids.size());
        for (int64_t first = 0; first < plan.smem_pair_count; first += chunk) {
            const int64_t count = std::min(chunk, plan.smem_pair_count - first);
            implicit_pair_ids_kernel<<<launch_grid(count), kBlock, 0, stream>>>(
                plan.smem_offsets.get(), plan.smem_order.get(), plan.smem_rank.get(), source_ids, n_vars,
                n_sources, first, count, plan.smem_chunk_ids.get());
            adaptive_te_kernel<Bin, Shifted><<<static_cast<unsigned int>(count), block_size, plan.smem_bytes,
                                               stream>>>(
                bins, n_per_var, source_ids, plan.smem_chunk_ids.get(), output,
                n_vars, n_time, n_components, tau, n_sources, 0, count, source_offset, shifted_sources);
        }
    }

    for (const GmemBatch& batch : plan.gmem_batches) {
        const size_t count = batch.pair_ids.size();
        const int64_t count3 = batch.count3_offsets.back();
        TENEX_CUDA_CHECK(cudaMemcpyAsync(
            plan.gmem_pair_ids.get(), batch.pair_ids.data(), count * sizeof(int64_t),
            cudaMemcpyHostToDevice, stream));
        TENEX_CUDA_CHECK(cudaMemcpyAsync(
            plan.count3_offsets.get(), batch.count3_offsets.data(),
            (count + 1) * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
        TENEX_CUDA_CHECK(cudaMemcpyAsync(
            plan.marginal_offsets.get(), batch.marginal_offsets.data(),
            (count + 1) * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
        TENEX_CUDA_CHECK(cudaMemsetAsync(
            plan.count3_workspace.get(), 0,
            static_cast<size_t>(count3) * sizeof(int32_t), stream));
        exact_gmem_te_kernel<Bin, false, Shifted><<<
            static_cast<unsigned int>(count), gmem_block_size, 0, stream>>>(
            bins, n_per_var, source_ids, plan.gmem_pair_ids.get(),
            plan.count3_offsets.get(), plan.marginal_offsets.get(),
            plan.count3_workspace.get(), plan.marginal_workspace.get(), output,
            n_vars, n_time, n_components, tau, n_sources,
            static_cast<int64_t>(count), 0, 0, 0, 0, source_offset, shifted_sources);
    }
    TENEX_CUDA_CHECK(cudaGetLastError());
    // (the class execution has set them itself)
    if (!classes) clear_one_bin_pairs(plan, n_per_var, source_ids, output, n_vars, n_sources, 0, n_vars, 0, stream);
    return classes;
}

// The observed TE of compute() (launch_te_plan, launch_te_classes) and the TE of the surrogate test from the shifted
// sources to the unshifted targets (the _shifted variants, source_offset = n_vars: the n rows of shifted_sources, or
// without it the n rows after the observed ones in bins): separate instantiations, so that the kernels and launches of
// compute() do not read or add a source offset.
template <typename Bin>
bool launch_te_classes(
    const TeExecutionPlan& plan, const Bin* bins, const int32_t* n_per_var, float* output, int n_vars, int64_t n_time,
    int n_components, int tau, int block_size, cudaStream_t stream, int target_begin = 0, int target_end = -1,
    int64_t output_offset = 0, const int32_t* source_ids_device = nullptr, int gmem_block_size = 0,
    const ClassSelection* selection = nullptr) {
    return launch_te_classes_impl<Bin, false>(plan, bins, n_per_var, output, n_vars, n_time, n_components, tau,
                                              block_size, stream, target_begin, target_end, output_offset,
                                              source_ids_device, gmem_block_size, selection, 0);
}

template <typename Bin>
bool launch_te_classes_shifted(
    const TeExecutionPlan& plan, const Bin* bins, const int32_t* n_per_var, float* output, int n_vars, int64_t n_time,
    int n_components, int tau, int block_size, cudaStream_t stream, int target_begin, int target_end,
    int64_t output_offset, const int32_t* source_ids_device, int gmem_block_size, const ClassSelection* selection,
    int source_offset, const Bin* shifted_sources = nullptr) {
    return launch_te_classes_impl<Bin, true>(plan, bins, n_per_var, output, n_vars, n_time, n_components, tau,
                                             block_size, stream, target_begin, target_end, output_offset,
                                             source_ids_device, gmem_block_size, selection, source_offset, nullptr,
                                             shifted_sources);
}

// The device bytes that the class execution of the surrogate pairs of targets [target_begin, target_end) takes with
// the position lists of every source (the bins and shifted sources as for launch_te_classes_shifted, any rotation of
// the sources), for the plans of the stages beside it; -1 when the class execution declines these bins.
template <typename Bin>
int64_t class_execution_need_shifted(
    const TeExecutionPlan& plan, const Bin* bins, const int32_t* n_per_var, int n_vars, int64_t n_time,
    int n_components, int tau, int block_size, cudaStream_t stream, int target_begin, int target_end,
    int gmem_block_size, const Bin* shifted_sources = nullptr) {
    int64_t need = -1;
    if (!launch_te_classes_impl<Bin, true>(plan, bins, n_per_var, nullptr, n_vars, n_time, n_components, tau,
                                           block_size, stream, target_begin, target_end, 0, nullptr, gmem_block_size,
                                           nullptr, n_vars, &need, shifted_sources)) {
        return -1;
    }
    return need;
}

template <typename Bin>
bool launch_te_plan(
    TeExecutionPlan& plan, const Bin* bins, const int32_t* n_per_var, const int32_t* source_ids, float* output,
    int n_vars, int64_t n_time, int n_components, int tau, int n_sources, int block_size, int gmem_block_size,
    cudaStream_t stream) {
    return launch_te_plan_impl<Bin, false>(plan, bins, n_per_var, source_ids, output, n_vars, n_time, n_components,
                                           tau, n_sources, block_size, gmem_block_size, stream, 0);
}

template <typename Bin>
bool launch_te_plan_shifted(
    TeExecutionPlan& plan, const Bin* bins, const int32_t* n_per_var, const int32_t* source_ids, float* output,
    int n_vars, int64_t n_time, int n_components, int tau, int n_sources, int block_size, int gmem_block_size,
    cudaStream_t stream, int source_offset, const Bin* shifted_sources = nullptr) {
    return launch_te_plan_impl<Bin, true>(plan, bins, n_per_var, source_ids, output, n_vars, n_time, n_components,
                                          tau, n_sources, block_size, gmem_block_size, stream, source_offset,
                                          shifted_sources);
}

template <typename Key, typename Value>
void cub_sort_pairs(
    DeviceBuffer<Key>& keys_in,
    DeviceBuffer<Key>& keys_out,
    DeviceBuffer<Value>& values_in,
    DeviceBuffer<Value>& values_out,
    int count,
    cudaStream_t stream) {
    size_t bytes = 0;
    TENEX_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
        nullptr, bytes, keys_in.get(), keys_out.get(), values_in.get(), values_out.get(),
        count, 0, sizeof(Key) * 8, stream));
    DeviceBuffer<uint8_t> temporary(bytes);
    TENEX_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
        temporary.get(), bytes, keys_in.get(), keys_out.get(), values_in.get(), values_out.get(),
        count, 0, sizeof(Key) * 8, stream));
}

template <typename T>
void cub_sort_keys(
    DeviceBuffer<T>& input,
    DeviceBuffer<T>& output,
    int count,
    cudaStream_t stream) {
    size_t bytes = 0;
    TENEX_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(
        nullptr, bytes, input.get(), output.get(), count, 0, sizeof(T) * 8, stream));
    DeviceBuffer<uint8_t> temporary(bytes);
    TENEX_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(
        temporary.get(), bytes, input.get(), output.get(), count,
        0, sizeof(T) * 8, stream));
}

template <typename T>
void cub_sort_key_chunks(
    T* input,
    T* output,
    uint64_t count,
    uint64_t chunk_size,
    cudaStream_t stream) {
    if (chunk_size == 0 || chunk_size >
            static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(
            "CUDA radix-sort chunks must have a positive int32 length");
    }
    DeviceBuffer<uint8_t> temporary;
    for (uint64_t begin = 0; begin < count; begin += chunk_size) {
        const int chunk_count = static_cast<int>(
            std::min<uint64_t>(chunk_size, count - begin));
        size_t bytes = 0;
        TENEX_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(
            nullptr, bytes, input + begin, output + begin, chunk_count,
            0, sizeof(T) * 8, stream));
        if (temporary.size() < bytes) temporary.reset(bytes);
        TENEX_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(
            temporary.get(), bytes, input + begin, output + begin, chunk_count,
            0, sizeof(T) * 8, stream));
    }
}

void cub_segmented_sort_rows(
    DeviceBuffer<float>& input,
    DeviceBuffer<float>& output,
    int n_vars,
    int64_t n_time,
    cudaStream_t stream) {
    if (n_time <= 0 || n_time > std::numeric_limits<int>::max()) {
        throw std::invalid_argument(
            "row-wise CUDA sorting needs a positive int32 row length");
    }
    const int64_t rows_at_once = std::max<int64_t>(
        1, std::numeric_limits<int>::max() / n_time);
    DeviceBuffer<int32_t> offsets(
        static_cast<size_t>(std::min<int64_t>(n_vars, rows_at_once)) + 1);
    DeviceBuffer<uint8_t> temporary;
    for (int64_t row_start = 0; row_start < n_vars; row_start += rows_at_once) {
        const int rows = static_cast<int>(
            std::min<int64_t>(rows_at_once, n_vars - row_start));
        const int count = static_cast<int>(static_cast<int64_t>(rows) * n_time);
        row_offsets_kernel<<<launch_grid(rows + 1), kBlock, 0, stream>>>(
            offsets.get(), rows, n_time);
        float* input_chunk = input.get() + static_cast<int64_t>(row_start) * n_time;
        float* output_chunk = output.get() + static_cast<int64_t>(row_start) * n_time;
        size_t bytes = 0;
        TENEX_CUDA_CHECK(cub::DeviceSegmentedRadixSort::SortKeys(
            nullptr, bytes, input_chunk, output_chunk, count, rows,
            offsets.get(), offsets.get() + 1, 0, sizeof(float) * 8, stream));
        if (temporary.size() < bytes) temporary.reset(bytes);
        TENEX_CUDA_CHECK(cub::DeviceSegmentedRadixSort::SortKeys(
            temporary.get(), bytes, input_chunk, output_chunk, count, rows,
            offsets.get(), offsets.get() + 1, 0, sizeof(float) * 8, stream));
    }
}

int select_flagged(
    const int32_t* ids,
    const uint8_t* flags,
    int32_t* selected,
    int* count_device,
    int count,
    cudaStream_t stream) {
    size_t bytes = 0;
    TENEX_CUDA_CHECK(cub::DeviceSelect::Flagged(
        nullptr, bytes, ids, flags, selected, count_device, count, stream));
    DeviceBuffer<uint8_t> temporary(bytes);
    TENEX_CUDA_CHECK(cub::DeviceSelect::Flagged(
        temporary.get(), bytes, ids, flags, selected, count_device, count, stream));
    int host_count = 0;
    TENEX_CUDA_CHECK(cudaMemcpyAsync(
        &host_count, count_device, sizeof(int), cudaMemcpyDeviceToHost, stream));
    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    return host_count;
}

// Flags of `ids` [0, count) without an id array: cub selection over a counting
// iterator, the same order as select_flagged over 0, 1, ..., count - 1.
int select_flagged_range(
    const uint8_t* flags,
    int32_t* selected,
    int* count_device,
    int count,
    cudaStream_t stream) {
    thrust::counting_iterator<int32_t> ids(0);
    size_t bytes = 0;
    TENEX_CUDA_CHECK(cub::DeviceSelect::Flagged(
        nullptr, bytes, ids, flags, selected, count_device, count, stream));
    DeviceBuffer<uint8_t> temporary(bytes);
    TENEX_CUDA_CHECK(cub::DeviceSelect::Flagged(
        temporary.get(), bytes, ids, flags, selected, count_device, count, stream));
    int host_count = 0;
    TENEX_CUDA_CHECK(cudaMemcpyAsync(
        &host_count, count_device, sizeof(int), cudaMemcpyDeviceToHost, stream));
    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    return host_count;
}

// A count of a cgroup file (the parse rule of _cgroup_count of the surrogate test): a field of ASCII digits only (no
// sign, no unit), saturated at INT64_MAX, or -1 for another field. The lines of memory.stat are split at newlines and
// their fields at ASCII white space, and a line that is not a name and such a count is skipped.
int64_t cgroup_count(const std::string& token) {
    if (token.empty()) return -1;
    int64_t value = 0;
    for (const char c : token) {
        if (c < '0' || c > '9') return -1;
        const int64_t digit = c - '0';
        if (value == INT64_MAX) continue;
        value = value > (INT64_MAX - digit) / 10 ? INT64_MAX : value * 10 + digit;
    }
    return value;
}

int64_t saturated_sum(int64_t a, int64_t b) {
    return a > INT64_MAX - b ? INT64_MAX : a + b;
}

// The first field of a cgroup file as a count (cgroup_count), or -1 when the file is missing or holds no count ("max").
int64_t file_integer(const std::string& path) {
    if (path.find('\0') != std::string::npos) return -1;     // a path with a NUL byte names no file
    std::ifstream file(path);
    std::string token;
    if (!file || !(file >> token)) return -1;
    return cgroup_count(token);
}

// The file cache of a cgroup in its memory.stat file that the kernel reclaims when the cgroup reaches its memory limit
// (the rule of _RECLAIMABLE_FILE of the surrogate test): the clean pages of both file LRU lists, active_file +
// inactive_file - file_dirty - file_writeback (cgroup v2), total_active_file + total_inactive_file - total_dirty -
// total_writeback (cgroup v1), each sum saturated at INT64_MAX. A missing file or key counts 0.
int64_t reclaimable_file(const std::string& path, bool v2) {
    if (path.find('\0') != std::string::npos) return 0;
    std::ifstream file(path);
    if (!file) return 0;
    const char* clean[2] = {v2 ? "active_file" : "total_active_file", v2 ? "inactive_file" : "total_inactive_file"};
    const char* written[2] = {v2 ? "file_dirty" : "total_dirty", v2 ? "file_writeback" : "total_writeback"};
    int64_t values[4] = {0, 0, 0, 0};
    std::string line;
    while (std::getline(file, line)) {
        std::istringstream fields(line);
        std::string name, count, extra;
        if (!(fields >> name >> count) || (fields >> extra)) continue;
        const int64_t value = cgroup_count(count);
        if (value < 0) continue;
        for (int i = 0; i < 2; ++i) {
            if (name == clean[i]) values[i] = value;
            if (name == written[i]) values[2 + i] = value;
        }
    }
    return std::max<int64_t>(0, saturated_sum(values[0], values[1]) - saturated_sum(values[2], values[3]));
}

// The CPUs of a CPU list of the kernel ("0-3,8,10-11"), or -1 for a text that is not one.
int64_t cpu_list_count(const std::string& text) {
    int64_t count = 0;
    size_t at = 0;
    while (at <= text.size()) {
        size_t end = text.find(',', at);
        if (end == std::string::npos) end = text.size();
        std::string part = text.substr(at, end - at);
        while (!part.empty() && (part.back() == '\n' || part.back() == '\r' || part.back() == ' ')) part.pop_back();
        at = end + 1;
        if (part.empty()) continue;
        const size_t dash = part.find('-');
        const std::string a = part.substr(0, dash), b = dash == std::string::npos ? a : part.substr(dash + 1);
        if (a.empty() || b.empty() || a.size() > 9 || b.size() > 9 ||
            a.find_first_not_of("0123456789") != std::string::npos ||
            b.find_first_not_of("0123456789") != std::string::npos)
            return -1;
        const int64_t first = std::stoll(a), last = std::stoll(b);
        if (last < first) return -1;
        count += last - first + 1;
    }
    return count > 0 ? count : -1;
}

// The CPUs that the cpuset of the cgroup of this process allows (cgroup v2 cpuset.cpus.effective, cgroup v1
// cpuset.effective_cpus of the cpuset controller), or -1 where no cpuset file tells.
int64_t cgroup_cpus() {
    std::ifstream file("/proc/self/cgroup");
    if (!file) return -1;
    std::string text;
    while (std::getline(file, text)) {
        const size_t first = text.find(':');
        const size_t second = first == std::string::npos ? std::string::npos : text.find(':', first + 1);
        if (second == std::string::npos) continue;
        const std::string controllers = text.substr(first + 1, second - first - 1);
        const std::string path = text.substr(second + 1);
        const std::string tail = path == "/" ? std::string() : path;
        std::string name;
        if (controllers.empty()) {
            name = "/sys/fs/cgroup" + tail + "/cpuset.cpus.effective";
        } else {
            bool cpuset = false;
            for (size_t at = 0; at <= controllers.size();) {
                const size_t end = std::min(controllers.find(',', at), controllers.size());
                if (controllers.substr(at, end - at) == "cpuset") cpuset = true;
                at = end + 1;
            }
            if (!cpuset) continue;
            name = "/sys/fs/cgroup/cpuset" + tail + "/cpuset.effective_cpus";
        }
        std::ifstream list(name);
        std::string cpus;
        if (!list || !std::getline(list, cpus)) continue;
        const int64_t count = cpu_list_count(cpus);
        if (count > 0) return count;
    }
    return -1;
}

// The CPUs on which the tasks of this process can take charges (the rule of _usable_cpus of the surrogate test): the
// smallest of the configured CPUs, the online CPUs, the CPUs of the affinity mask of the process and those of the
// cpuset of its cgroup (each where the platform tells it), at least 1.
int64_t usable_cpus() {
    int64_t cpus = -1;
    const auto take = [&cpus](int64_t value) {
        if (value > 0) cpus = cpus < 0 ? value : std::min(cpus, value);
    };
#if defined(_SC_NPROCESSORS_CONF)
    take(sysconf(_SC_NPROCESSORS_CONF));
#endif
#if defined(_SC_NPROCESSORS_ONLN)
    take(sysconf(_SC_NPROCESSORS_ONLN));
#endif
#if defined(__linux__) && defined(CPU_ALLOC)
    for (int size = 1024; size <= (1 << 22); size *= 2) {
        cpu_set_t* set = CPU_ALLOC(size);
        if (set == nullptr) break;
        const size_t bytes = CPU_ALLOC_SIZE(size);
        CPU_ZERO_S(bytes, set);
        const int status = sched_getaffinity(getpid(), bytes, set);
        if (status == 0) take(CPU_COUNT_S(bytes, set));
        CPU_FREE(set);
        if (status == 0 || errno != EINVAL) break;
    }
#endif
    take(cgroup_cpus());
    return cpus > 0 ? cpus : 1;
}

// The charges that the CPUs may cache for a cgroup (the rule of _charge_batches of the surrogate test): one batch of 64
// pages (MEMCG_CHARGE_BATCH of the kernel) for each CPU on which the process can run (usable_cpus), which
// memory.current counts before pages hold them and which the kernel gives back only after an allocation at the limit
// failed.
int64_t charge_batches() {
    int64_t page = 4096;
#if defined(_SC_PAGESIZE)
    const long size = sysconf(_SC_PAGESIZE);
    if (size > 0) page = size;
#endif
    return usable_cpus() * 64 * page;
}

// The memory that the cgroups of this process leave (a container or a batch job): the smallest limit minus usage
// over the cgroup of the process and its parents, or -1 without a limit (the rule of _cgroup_room_bytes of the
// surrogate test). The usage leaves out the file cache that the kernel reclaims at the limit (reclaimable_file) and
// counts the charge batches of the CPUs (charge_batches): memory.max - (memory.current - reclaimable) - batches for
// cgroup v2, memory.limit_in_bytes - (memory.usage_in_bytes - reclaimable) - batches for cgroup v1. `proc_cgroup` and `root` name the files of the process (the v1 controller lies in
// root/memory). The lines of `proc_cgroup` (of any length, as bytes) are split at newlines, a cgroup path is taken as it
// is written, its parent ends at its last '/' ('/' for a path with no other '/'), and a path with a NUL byte names no
// file.
int64_t cgroup_room_bytes(const std::string& proc_cgroup = "/proc/self/cgroup",
                          const std::string& sys_root = "/sys/fs/cgroup") {
    std::ifstream file(proc_cgroup, std::ios::binary);
    if (!file) return -1;
    int64_t room = -1;
    std::string text;
    while (std::getline(file, text)) {
        while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.pop_back();
        const size_t first = text.find(':');
        const size_t second = first == std::string::npos ? std::string::npos : text.find(':', first + 1);
        if (second == std::string::npos) continue;
        const std::string controllers = text.substr(first + 1, second - first - 1);
        std::string path = text.substr(second + 1);
        const bool v2 = controllers.empty();
        bool memory = v2;
        for (size_t at = 0; !v2 && at <= controllers.size();) {
            const size_t end = std::min(controllers.find(',', at), controllers.size());
            if (controllers.substr(at, end - at) == "memory") memory = true;
            at = end + 1;
        }
        if (!memory) continue;
        const std::string root = v2 ? sys_root : sys_root + "/memory";
        const std::string limit_name = v2 ? "/memory.max" : "/memory.limit_in_bytes";
        const std::string usage_name = v2 ? "/memory.current" : "/memory.usage_in_bytes";
        while (true) {
            const std::string folder = root + (path == "/" ? std::string() : path);
            const int64_t limit = file_integer(folder + limit_name);
            const int64_t usage = file_integer(folder + usage_name);
            // (cgroup v1 reports a very large number for no limit)
            if (limit >= 0 && limit < (int64_t{1} << 60) && usage >= 0) {
                // the reclaimable file cache of the cgroup is room, not usage
                const int64_t cache = reclaimable_file(folder + "/memory.stat", v2);
                const int64_t left = std::max<int64_t>(0, limit - std::max<int64_t>(0, usage - cache) -
                                                              charge_batches());
                room = room < 0 ? left : std::min(room, left);
            }
            if (path.empty() || path == "/") break;
            const size_t slash = path.find_last_of('/');
            path = slash == 0 || slash == std::string::npos ? "/" : path.substr(0, slash);
        }
    }
    return room;
}

// Available host memory in bytes: MemAvailable of /proc/meminfo, or the room that a cgroup memory limit leaves
// when that is smaller (a container or a batch job); -1 when unknown.
int64_t available_host_bytes() {
    FILE* file = std::fopen("/proc/meminfo", "r");
    int64_t value = -1;
    if (file != nullptr) {
        char line[256];
        while (std::fgets(line, sizeof(line), file) != nullptr) {
            long long kilobytes = 0;
            if (std::sscanf(line, "MemAvailable: %lld kB", &kilobytes) == 1) {
                value = static_cast<int64_t>(kilobytes) * 1024;
                break;
            }
        }
        std::fclose(file);
    }
    const int64_t room = cgroup_room_bytes();
    if (room >= 0 && (value < 0 || room < value)) value = room;
    return value;
}

// The exponential tail fitted to the tail cells of a stratum with n_pool pooled values (_tail_p_values): u is the
// highest grid point with at least kTailExceedances pooled values at or above it, c their number and scale their
// mean excess over u, every value at the middle of its cell. Without such a point, or with pooled values from 256
// on, there is no fit and the p-value stays 1 / (1 + n_pool).
struct PoolTail {
    bool fitted = false;
    double floor_p = 1.0;
    double lead = 0.0;
    double u = 0.0;
    double scale = 1.0;
};

PoolTail fit_pool_tail(const unsigned long long* counts, uint64_t n_pool) {
    PoolTail tail;
    tail.floor_p = 1.0 / (1.0 + static_cast<double>(n_pool));
    if (counts[kTailCells] > 0) return tail;
    std::vector<uint64_t> at_or_above(static_cast<size_t>(kTailCells) + 2, 0);
    for (int i = kTailCells; i >= 0; --i) at_or_above[i] = at_or_above[i + 1] + counts[i];
    if (at_or_above[0] < kTailExceedances) return tail;
    int t = kTailCells;
    while (at_or_above[t] < kTailExceedances) --t;
    uint64_t rest = 0;
    for (int i = t + 1; i <= kTailCells; ++i) rest += at_or_above[i];
    const uint64_t c = at_or_above[t];
    tail.fitted = true;
    tail.scale = static_cast<double>(c + 2 * rest) / (2.0 * kTailGrid * static_cast<double>(c));
    tail.u = static_cast<double>(t) / kTailGrid;
    tail.lead = static_cast<double>(c) / (1.0 + static_cast<double>(n_pool));
    return tail;
}

// min(1 / (1 + n_pool), max(m, c / (1 + n_pool) * exp(-(z - u) / scale))) of a statistic z above every pooled
// value, with m the smallest positive float32 (a stored p-value is never 0) and the fixed exp of
// gaussian_te_fixed_math.h (that of the CPU path), whose bits do not depend on the C library.
float pool_tail_pvalue(double z, const PoolTail& tail) {
    if (!tail.fitted) return static_cast<float>(tail.floor_p);
    const double fitted = tail.lead * gaussian_te::fixed_math::exp(-(z - tail.u) / tail.scale);
    const double smallest = static_cast<double>(std::numeric_limits<float>::denorm_min());
    return static_cast<float>(std::min(tail.floor_p, std::max(smallest, fitted)));
}

// The p-values of the pairs above every pooled value of a stratum (`pairs`, their number at device_count):
// pool_tail_pvalue of their observed z, written to pvalues[pair].
void apply_pool_tail(const int32_t* pairs, const unsigned long long* device_count, const double* z_observed,
                     const PoolTail& tail, float* pvalues, cudaStream_t stream) {
    unsigned long long count = 0;
    TENEX_CUDA_CHECK(cudaMemcpyAsync(&count, device_count, sizeof(count), cudaMemcpyDeviceToHost, stream));
    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (count == 0) return;
    DeviceBuffer<double> z(static_cast<size_t>(count));
    gather_pair_z_kernel<<<launch_grid(static_cast<int64_t>(count)), kBlock, 0, stream>>>(
        pairs, static_cast<int64_t>(count), z_observed, z.get());
    TENEX_CUDA_CHECK(cudaGetLastError());
    std::vector<double> host_z(static_cast<size_t>(count));
    TENEX_CUDA_CHECK(cudaMemcpyAsync(host_z.data(), z.get(), count * sizeof(double), cudaMemcpyDeviceToHost, stream));
    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> host_p(static_cast<size_t>(count));
    for (size_t i = 0; i < host_p.size(); ++i) host_p[i] = pool_tail_pvalue(host_z[i], tail);
    DeviceBuffer<float> values(static_cast<size_t>(count));
    TENEX_CUDA_CHECK(cudaMemcpyAsync(values.get(), host_p.data(), count * sizeof(float), cudaMemcpyHostToDevice,
                                     stream));
    scatter_pair_pvalues_kernel<<<launch_grid(static_cast<int64_t>(count)), kBlock, 0, stream>>>(
        pairs, static_cast<int64_t>(count), values.get(), pvalues);
    TENEX_CUDA_CHECK(cudaGetLastError());
    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
}

// The BH adjusted value of the sorted path at a rank: p * m / (rank + 1) in float64 with the int64 rank and count.
double bh_adjusted(float pvalue, int64_t count, int64_t rank) {
    const double value = static_cast<double>(pvalue) * static_cast<double>(count) / static_cast<double>(rank + 1);
    return std::fmin(1.0, value);
}

// BH cutoff of the sorted path (find_bh_cutoff_kernel + scatter_bh_prefix_kernel)
// from two histograms of the p-value bits instead of a sort. Pairs with equal
// p-values occupy consecutive ranks, and the adjusted value is smallest at the
// last rank hi(v) - 1 of each value v, so the largest selected rank is the last
// rank of the largest v with bh_adjusted(v, hi(v) - 1) < threshold, and the
// selected pairs are exactly those with p <= v. Positive floats order as their
// bits, so hi(v) follows from cumulative counts of the upper and lower 16 bits.
// A bin of upper bits is skipped when even its smallest possible value at its
// largest rank fails. Returns the bits of v, or 0xFFFFFFFF when no pair is
// selected.
uint32_t bh_cutoff_bits(
    const float* pvalues,
    int64_t count,
    double threshold,
    cudaStream_t stream) {
    constexpr int kBins = 1 << 16;
    DeviceBuffer<unsigned long long> histogram(kBins);
    std::vector<unsigned long long> upper(kBins);
    std::vector<unsigned long long> lower(kBins);
    TENEX_CUDA_CHECK(cudaMemsetAsync(histogram.get(), 0, kBins * sizeof(unsigned long long), stream));
    pvalue_bits_histogram_kernel<<<launch_grid(count), kBlock, 0, stream>>>(
        pvalues, count, 0, 0u, histogram.get());
    TENEX_CUDA_CHECK(cudaGetLastError());
    TENEX_CUDA_CHECK(cudaMemcpyAsync(upper.data(), histogram.get(), kBins * sizeof(unsigned long long),
                                     cudaMemcpyDeviceToHost, stream));
    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<int64_t> below(kBins + 1, 0);           // below[k]: p-values with upper bits < k
    for (int k = 0; k < kBins; ++k) below[k + 1] = below[k] + static_cast<int64_t>(upper[k]);
    for (int k = kBins - 1; k >= 0; --k) {
        if (upper[k] == 0) continue;
        const float smallest = [](uint32_t bits) { float value; std::memcpy(&value, &bits, 4); return value; }(
            static_cast<uint32_t>(k) << 16);
        if (!(bh_adjusted(smallest, count, below[k + 1] - 1) < threshold)) continue;
        TENEX_CUDA_CHECK(cudaMemsetAsync(histogram.get(), 0, kBins * sizeof(unsigned long long), stream));
        pvalue_bits_histogram_kernel<<<launch_grid(count), kBlock, 0, stream>>>(
            pvalues, count, 1, static_cast<uint32_t>(k), histogram.get());
        TENEX_CUDA_CHECK(cudaGetLastError());
        TENEX_CUDA_CHECK(cudaMemcpyAsync(lower.data(), histogram.get(), kBins * sizeof(unsigned long long),
                                         cudaMemcpyDeviceToHost, stream));
        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
        int64_t high = below[k + 1];                      // hi(v) of the largest value in the bin
        for (int l = kBins - 1; l >= 0; --l) {
            if (lower[l] == 0) continue;
            const uint32_t bits = (static_cast<uint32_t>(k) << 16) | static_cast<uint32_t>(l);
            float value;
            std::memcpy(&value, &bits, 4);
            if (bh_adjusted(value, count, high - 1) < threshold) return bits;
            high -= static_cast<int64_t>(lower[l]);
        }
    }
    return 0xFFFFFFFFu;
}

// The order statistics of the pair keys min(sparsity[source], sparsity[target])
// at the positions of quantile_edges_kernel, by counting instead of sorting the
// pair keys: with a(x) genes and a_s(x) source slots of sparsity >= x, a_s(x)
// (a(x) - 1) pairs have a key >= x. Fills the values at floor and ceil of each
// edge position.
void quantile_edge_values(
    const std::vector<double>& sparsity,
    const std::vector<int32_t>& source_ids,
    int64_t n_pairs,
    int n_strata,
    std::vector<double>& lower_values,
    std::vector<double>& upper_values) {
    const int n_vars = static_cast<int>(sparsity.size());
    std::vector<double> values(sparsity);
    std::sort(values.begin(), values.end());
    values.erase(std::unique(values.begin(), values.end()), values.end());
    std::vector<double> slot_values;
    if (source_ids.empty()) {
        slot_values = sparsity;
    } else {
        for (int32_t source : source_ids) slot_values.push_back(sparsity[source]);
    }
    std::vector<double> genes_sorted(sparsity);
    std::sort(genes_sorted.begin(), genes_sorted.end());
    std::sort(slot_values.begin(), slot_values.end());
    // at_most[j]: pairs with key <= values[j] = n_pairs - pairs with key >= values[j + 1].
    std::vector<int64_t> at_most(values.size());
    for (size_t j = 0; j < values.size(); ++j) {
        if (j + 1 == values.size()) {
            at_most[j] = n_pairs;
            continue;
        }
        const double next = values[j + 1];
        const int64_t genes = n_vars - (std::lower_bound(genes_sorted.begin(), genes_sorted.end(), next) -
                                        genes_sorted.begin());
        const int64_t slots = static_cast<int64_t>(slot_values.size()) -
            (std::lower_bound(slot_values.begin(), slot_values.end(), next) - slot_values.begin());
        at_most[j] = n_pairs - slots * (genes - 1);
    }
    auto statistic = [&](int64_t k) {
        const size_t j = std::upper_bound(at_most.begin(), at_most.end(), k) - at_most.begin();
        return values[j];
    };
    lower_values.assign(n_strata + 1, 0.0);
    upper_values.assign(n_strata + 1, 0.0);
    for (int edge = 0; edge <= n_strata; ++edge) {
        const double position = stratum_edge_position(edge, n_pairs, n_strata);
        lower_values[edge] = statistic(static_cast<int64_t>(std::floor(position)));
        upper_values[edge] = statistic(static_cast<int64_t>(std::ceil(position)));
    }
}

// Indices of the nonzero flags in ascending order (int32), without an index
// array of `count` entries.
int64_t compact_flags(
    const uint8_t* flags, int64_t count, DeviceBuffer<int32_t>& selected, cudaStream_t stream) {
    if (count == 0) {
        selected.reset(0);
        return 0;
    }
    int64_t chunk = static_cast<int64_t>(kBlock) * 64;
    while ((count + chunk - 1) / chunk > (int64_t{1} << 20)) chunk *= 2;
    const int64_t n_chunks = (count + chunk - 1) / chunk;
    DeviceBuffer<int64_t> chunk_counts(static_cast<size_t>(n_chunks));
    count_flags_kernel<<<static_cast<unsigned int>(n_chunks), kBlock, 0, stream>>>(
        flags, count, chunk, chunk_counts.get());
    TENEX_CUDA_CHECK(cudaGetLastError());
    std::vector<int64_t> offsets(static_cast<size_t>(n_chunks));
    TENEX_CUDA_CHECK(cudaMemcpyAsync(
        offsets.data(), chunk_counts.get(), offsets.size() * sizeof(int64_t),
        cudaMemcpyDeviceToHost, stream));
    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    int64_t total = 0;
    for (int64_t& value : offsets) {
        const int64_t c = value;
        value = total;
        total += c;
    }
    selected.reset(static_cast<size_t>(total));
    if (total == 0) return 0;
    TENEX_CUDA_CHECK(cudaMemcpyAsync(
        chunk_counts.get(), offsets.data(), offsets.size() * sizeof(int64_t),
        cudaMemcpyHostToDevice, stream));
    write_flagged_kernel<<<static_cast<unsigned int>(n_chunks), kBlock, 0, stream>>>(
        flags, count, chunk, chunk_counts.get(), selected.get());
    TENEX_CUDA_CHECK(cudaGetLastError());
    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    return total;
}


// The plans of the last DPI, selection and edge copy of this thread (for the tests).
thread_local NetworkPlanStats last_network_plan;

// The edges of the flagged pairs (ascending pair id: their sources, targets and values, gather_edges_kernel) in the
// host vectors. The ids and edges of every flagged pair are made on the device at once when they fit the device
// memory that is plannable now, else for groups of whole chunks of the flags, each in device buffers of what fits
// (the same edges in the same order). Returns the number of edges.
int64_t flagged_edges_to_host(
    const uint8_t* flags, int64_t count, const float* te, const int32_t* source_ids, int n_vars, int n_sources,
    std::vector<int32_t>& sources, std::vector<int32_t>& targets, std::vector<float>& values, cudaStream_t stream) {
    last_network_plan.edge_groups = 0;
    sources.clear();
    targets.clear();
    values.clear();
    if (count == 0) return 0;
    int64_t chunk = static_cast<int64_t>(kBlock) * 64;
    while ((count + chunk - 1) / chunk > (int64_t{1} << 20)) chunk *= 2;
    const int64_t n_chunks = (count + chunk - 1) / chunk;
    DeviceBuffer<int64_t> chunk_counts(static_cast<size_t>(n_chunks));
    count_flags_kernel<<<static_cast<unsigned int>(n_chunks), kBlock, 0, stream>>>(
        flags, count, chunk, chunk_counts.get());
    TENEX_CUDA_CHECK(cudaGetLastError());
    std::vector<int64_t> offsets(static_cast<size_t>(n_chunks));
    TENEX_CUDA_CHECK(cudaMemcpyAsync(
        offsets.data(), chunk_counts.get(), offsets.size() * sizeof(int64_t),
        cudaMemcpyDeviceToHost, stream));
    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    int64_t total = 0;
    int64_t largest = 0;
    for (int64_t& value : offsets) {
        const int64_t c = value;
        largest = std::max<int64_t>(largest, c);
        value = total;
        total += c;
    }
    sources.resize(static_cast<size_t>(total));
    targets.resize(static_cast<size_t>(total));
    values.resize(static_cast<size_t>(total));
    if (total == 0) return 0;
    TENEX_CUDA_CHECK(cudaMemcpyAsync(
        chunk_counts.get(), offsets.data(), offsets.size() * sizeof(int64_t),
        cudaMemcpyHostToDevice, stream));
    // the ids, the sources, the targets and the values of the edges of a copy (four allocations)
    const auto edge_sizes = [](int64_t edges) {
        return std::vector<size_t>(4, static_cast<size_t>(edges) * sizeof(int32_t));
    };
    const int64_t capacity = std::max<int64_t>(
        largest, fitting_items(total, std::numeric_limits<int64_t>::max(), plannable_for(edge_sizes(total)),
                               edge_sizes));
    DeviceBuffer<int32_t> ids(static_cast<size_t>(capacity));
    DeviceBuffer<int32_t> edge_sources(static_cast<size_t>(capacity));
    DeviceBuffer<int32_t> edge_targets(static_cast<size_t>(capacity));
    DeviceBuffer<float> edge_values(static_cast<size_t>(capacity));
    auto chunk_end = [&](int64_t c) { return c + 1 < n_chunks ? offsets[static_cast<size_t>(c + 1)] : total; };
    for (int64_t first = 0; first < n_chunks;) {
        const int64_t base = offsets[static_cast<size_t>(first)];
        int64_t last = first;
        while (last < n_chunks && chunk_end(last) - base <= capacity) ++last;
        const int64_t size = chunk_end(last - 1) - base;
        if (size > 0) {
            write_flagged_kernel<<<static_cast<unsigned int>(last - first), kBlock, 0, stream>>>(
                flags, count, chunk, chunk_counts.get(), ids.get(), first, base);
            gather_edges_kernel<<<launch_grid(size), kBlock, 0, stream>>>(
                ids.get(), edge_sources.get(), edge_targets.get(), edge_values.get(), te, source_ids, n_vars,
                n_sources, size);
            TENEX_CUDA_CHECK(cudaGetLastError());
            TENEX_CUDA_CHECK(cudaMemcpyAsync(sources.data() + base, edge_sources.get(),
                                             static_cast<size_t>(size) * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                             stream));
            TENEX_CUDA_CHECK(cudaMemcpyAsync(targets.data() + base, edge_targets.get(),
                                             static_cast<size_t>(size) * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                             stream));
            TENEX_CUDA_CHECK(cudaMemcpyAsync(values.data() + base, edge_values.get(),
                                             static_cast<size_t>(size) * sizeof(float), cudaMemcpyDeviceToHost,
                                             stream));
            TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        ++last_network_plan.edge_groups;
        first = last;
    }
    return total;
}

// Sorts `keys` (with the edge index as payload) into `sorted_keys` / `sorted_index`.
void dpi_sort(DeviceBuffer<uint64_t>& keys, DeviceBuffer<int32_t>& index, DeviceBuffer<uint64_t>& sorted_keys,
              DeviceBuffer<int32_t>& sorted_index, int count, cudaStream_t stream) {
    size_t bytes = 0;
    TENEX_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
        nullptr, bytes, keys.get(), sorted_keys.get(), index.get(), sorted_index.get(), count, 0, 64, stream));
    DeviceBuffer<uint8_t> temporary(bytes);
    TENEX_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
        temporary.get(), bytes, keys.get(), sorted_keys.get(), index.get(), sorted_index.get(), count, 0, 64,
        stream));
}

// The existence-test DPI of `count` distinct edges with finite values (device arrays): removed[e] (device,
// `count` bytes). Device memory O(count). With `counters` (4 values, plus the earlier native scan count as a
// fifth when `scan_count`), the operation counts of the statistics.
void dpi_existence(
    const int32_t* sources, const int32_t* targets, const float* values, int64_t count, int n_vars,
    float trim_threshold, uint8_t* removed, cudaStream_t stream, unsigned long long* counters_host,
    bool scan_count) {
    if (count == 0) return;
    if (count > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        throw std::length_error("DPI supports at most 2^31 - 1 edges");
    }
    const int n = static_cast<int>(count);
    DeviceBuffer<uint64_t> lookup_keys(count);
    DeviceBuffer<uint64_t> out_keys(count);
    DeviceBuffer<uint64_t> in_keys(count);
    DeviceBuffer<int32_t> index(count);
    dpi_keys_kernel<<<launch_grid(count), kBlock, 0, stream>>>(
        sources, targets, values, count, lookup_keys.get(), out_keys.get(), in_keys.get(), index.get());
    TENEX_CUDA_CHECK(cudaGetLastError());
    DeviceBuffer<uint64_t> sorted_keys(count);
    DeviceBuffer<int32_t> sorted_index(count);
    // One list: entries grouped by the high 32 bits of the key, row ranges, and the gathered ends and values.
    auto make_list = [&](DeviceBuffer<uint64_t>& keys, const int32_t* ends, DeviceBuffer<int32_t>& begin,
                         DeviceBuffer<int32_t>& end, DeviceBuffer<int32_t>& list_ends,
                         DeviceBuffer<float>& list_values) {
        dpi_sort(keys, index, sorted_keys, sorted_index, n, stream);
        begin.reset(n_vars);
        end.reset(n_vars);
        TENEX_CUDA_CHECK(cudaMemsetAsync(begin.get(), 0, static_cast<size_t>(n_vars) * sizeof(int32_t), stream));
        TENEX_CUDA_CHECK(cudaMemsetAsync(end.get(), 0, static_cast<size_t>(n_vars) * sizeof(int32_t), stream));
        out_rows_kernel<<<launch_grid(count), kBlock, 0, stream>>>(sorted_keys.get(), count, begin.get(), end.get());
        list_ends.reset(count);
        list_values.reset(count);
        dpi_gather_kernel<<<launch_grid(count), kBlock, 0, stream>>>(
            sorted_index.get(), ends, values, count, list_ends.get(), list_values.get());
        TENEX_CUDA_CHECK(cudaGetLastError());
        keys.release();
    };
    DeviceBuffer<int32_t> row_begin, row_end, row_targets, out_begin, out_end, out_targets, in_begin, in_end,
        in_sources;
    DeviceBuffer<float> row_values, out_values, in_values;
    make_list(lookup_keys, targets, row_begin, row_end, row_targets, row_values);
    make_list(out_keys, targets, out_begin, out_end, out_targets, out_values);
    make_list(in_keys, sources, in_begin, in_end, in_sources, in_values);
    sorted_keys.release();
    sorted_index.release();
    index.release();
    const DpiLists lists{out_begin.get(), out_end.get(), out_targets.get(), out_values.get(),
                         in_begin.get(), in_end.get(), in_sources.get(), in_values.get(),
                         row_begin.get(), row_end.get(), row_targets.get(), row_values.get()};
    DeviceBuffer<unsigned long long> counters(counters_host != nullptr ? 5 : 0);
    if (counters_host != nullptr) {
        TENEX_CUDA_CHECK(cudaMemsetAsync(counters.get(), 0, 5 * sizeof(unsigned long long), stream));
    }
    dpi_existence_kernel<<<launch_grid(count), kBlock, 0, stream>>>(
        sources, targets, values, count, trim_threshold, lists, removed,
        counters_host != nullptr ? counters.get() : nullptr);
    TENEX_CUDA_CHECK(cudaGetLastError());
    if (counters_host != nullptr && scan_count) {
        dpi_scan_count_kernel<<<launch_grid(count), kBlock, 0, stream>>>(sources, targets, count, lists,
                                                                          counters.get() + 4);
        TENEX_CUDA_CHECK(cudaGetLastError());
    }
    if (counters_host != nullptr) {
        TENEX_CUDA_CHECK(cudaMemcpyAsync(counters_host, counters.get(), 5 * sizeof(unsigned long long),
                                         cudaMemcpyDeviceToHost, stream));
    }
    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
}

// What dpi_existence for `count` edges takes beside its inputs and the removed flags, after the allocations `before`
// (held through it): the most of its three peaks, one for each list that it makes (the keys not sorted yet, the index,
// the sorted keys and index, the temporary storage of the sort, then the row ranges, ends and values of the lists
// made so far; the counters with the last), each counted as cudaMalloc takes it.
size_t dpi_existence_bytes(const std::vector<size_t>& before, int64_t count, int n_vars, cudaStream_t stream) {
    size_t sort_bytes = 0;
    TENEX_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
        nullptr, sort_bytes, static_cast<const uint64_t*>(nullptr), static_cast<uint64_t*>(nullptr),
        static_cast<const int32_t*>(nullptr), static_cast<int32_t*>(nullptr), static_cast<int>(count), 0, 64,
        stream));
    const size_t keys = static_cast<size_t>(count) * sizeof(uint64_t);
    const size_t entries = static_cast<size_t>(count) * sizeof(int32_t);
    const size_t rows = static_cast<size_t>(n_vars) * sizeof(int32_t);
    size_t most = 0;
    for (int made = 1; made <= 3; ++made) {
        std::vector<size_t> sizes = before;
        for (int key = made; key <= 3; ++key) sizes.push_back(keys);
        for (size_t size : {entries, keys, entries}) sizes.push_back(size);     // index, sorted keys and index
        for (int list = 1; list < made; ++list) {
            for (size_t size : {rows, rows, entries, entries}) sizes.push_back(size);
        }
        sizes.push_back(sort_bytes);
        for (size_t size : {rows, rows, entries, entries}) sizes.push_back(size);
        if (made == 3) sizes.push_back(5 * sizeof(unsigned long long));
        most = std::max(most, allocated_bytes(sizes));
    }
    return most;
}

// The edges of a split DPI (dpi_split), read a chunk at a time: arrays of the edges in device memory (int32, or
// int64 with `wide`, sources and targets and float32 values) or in host memory (int32), or the flagged pairs of a
// pair array (a nonzero flag; device memory, with the pair values `te` and the pair layout of `source_ids`).
struct DpiStream {
    const void* sources = nullptr;
    const void* targets = nullptr;
    const float* values = nullptr;
    bool wide = false;
    bool host = false;
    uint8_t* flags = nullptr;
    const float* te = nullptr;
    const int32_t* source_ids = nullptr;
    int n_sources = 0;
    int64_t count = 0;      // edges, or pairs with flags
};

// The allocations of a DpiChunks of `chunk` edges (DpiChunks; none for int32 device arrays, which are read in place).
std::vector<size_t> dpi_chunk_sizes(const DpiStream& edges, int64_t chunk) {
    const size_t staged = static_cast<size_t>(std::min<int64_t>(edges.count, std::max<int64_t>(chunk, 1)));
    std::vector<size_t> sizes;
    if (edges.flags != nullptr || edges.host || edges.wide) {
        sizes.push_back(staged * sizeof(int32_t));
        sizes.push_back(staged * sizeof(int32_t));
    }
    if (edges.flags != nullptr || edges.host) {
        sizes.push_back(staged * sizeof(float));
        sizes.push_back(staged);
    }
    if (edges.flags != nullptr) {
        sizes.push_back(staged * sizeof(int64_t));
        sizes.push_back(sizeof(unsigned long long));
    }
    return sizes;
}

// The chunks of a DpiStream of `chunk` edges (pairs with flags) each, staged on the device one at a time.
class DpiChunks {
public:
    DpiChunks(const DpiStream& edges, int64_t chunk, int n_vars, cudaStream_t stream)
        : edges_(edges), chunk_(std::max<int64_t>(chunk, 1)), n_vars_(n_vars), stream_(stream) {
        const size_t staged = static_cast<size_t>(std::min<int64_t>(edges.count, chunk_));
        if (edges.flags != nullptr || edges.host || edges.wide) {
            sources_.reset(staged);
            targets_.reset(staged);
        }
        if (edges.flags != nullptr || edges.host) {
            values_.reset(staged);
            removed_.reset(staged);
        }
        if (edges.flags != nullptr) {
            pair_ids_.reset(staged);
            cursor_.reset(1);
        }
    }
    int64_t chunks() const { return (edges_.count + chunk_ - 1) / chunk_; }
    void stage(int64_t index) {
        first_ = index * chunk_;
        const int64_t span = std::min<int64_t>(chunk_, edges_.count - first_);
        if (edges_.flags != nullptr) {
            TENEX_CUDA_CHECK(cudaMemsetAsync(cursor_.get(), 0, sizeof(unsigned long long), stream_));
            dpi_stage_flagged_kernel<<<launch_grid(span), kBlock, 0, stream_>>>(
                edges_.flags, first_, span, edges_.te, edges_.source_ids, n_vars_, edges_.n_sources, sources_.get(),
                targets_.get(), values_.get(), pair_ids_.get(), cursor_.get());
            TENEX_CUDA_CHECK(cudaGetLastError());
            unsigned long long found = 0;
            TENEX_CUDA_CHECK(cudaMemcpyAsync(&found, cursor_.get(), sizeof(found), cudaMemcpyDeviceToHost, stream_));
            TENEX_CUDA_CHECK(cudaStreamSynchronize(stream_));
            size_ = static_cast<int64_t>(found);
            source_view_ = sources_.get();
            target_view_ = targets_.get();
            value_view_ = values_.get();
        } else if (edges_.host) {
            const size_t bytes = static_cast<size_t>(span) * sizeof(int32_t);
            TENEX_CUDA_CHECK(cudaMemcpyAsync(sources_.get(), static_cast<const int32_t*>(edges_.sources) + first_,
                                             bytes, cudaMemcpyHostToDevice, stream_));
            TENEX_CUDA_CHECK(cudaMemcpyAsync(targets_.get(), static_cast<const int32_t*>(edges_.targets) + first_,
                                             bytes, cudaMemcpyHostToDevice, stream_));
            TENEX_CUDA_CHECK(cudaMemcpyAsync(values_.get(), edges_.values + first_,
                                             static_cast<size_t>(span) * sizeof(float), cudaMemcpyHostToDevice,
                                             stream_));
            size_ = span;
            source_view_ = sources_.get();
            target_view_ = targets_.get();
            value_view_ = values_.get();
        } else if (edges_.wide) {
            dpi_stage_kernel<int64_t><<<launch_grid(span), kBlock, 0, stream_>>>(
                static_cast<const int64_t*>(edges_.sources) + first_,
                static_cast<const int64_t*>(edges_.targets) + first_, span, sources_.get(), targets_.get());
            TENEX_CUDA_CHECK(cudaGetLastError());
            size_ = span;
            source_view_ = sources_.get();
            target_view_ = targets_.get();
            value_view_ = edges_.values + first_;
        } else {
            size_ = span;
            source_view_ = static_cast<const int32_t*>(edges_.sources) + first_;
            target_view_ = static_cast<const int32_t*>(edges_.targets) + first_;
            value_view_ = edges_.values + first_;
        }
    }
    int64_t first() const { return first_; }
    int64_t size() const { return size_; }
    const int32_t* sources() const { return source_view_; }
    const int32_t* targets() const { return target_view_; }
    const float* values() const { return value_view_; }
    uint8_t* removed() { return removed_.get(); }
    const int64_t* pair_ids() const { return pair_ids_.get(); }

private:
    DpiStream edges_;
    int64_t chunk_;
    int n_vars_;
    cudaStream_t stream_;
    DeviceBuffer<int32_t> sources_;
    DeviceBuffer<int32_t> targets_;
    DeviceBuffer<float> values_;
    DeviceBuffer<uint8_t> removed_;
    DeviceBuffer<int64_t> pair_ids_;
    DeviceBuffer<unsigned long long> cursor_;
    int64_t first_ = 0;
    int64_t size_ = 0;
    const int32_t* source_view_ = nullptr;
    const int32_t* target_view_ = nullptr;
    const float* value_view_ = nullptr;
};

// The existence-test DPI of dpi_existence in passes over ranges of the mediators within `room` device bytes: the
// removal flags in `removed_device` (device arrays: `count` bytes, zero on entry) or `removed_host` (host arrays),
// or for flagged pairs the flags of the removed edges cleared. A pass over the range [k0, k1) builds the out-, in-
// and lookup lists of that range from the edges a chunk at a time (48 device bytes at most for each list entry
// while a list is sorted, an entry for each edge i -> k and k -> j with k in the range) and evaluates every edge
// against them; the ranges take as many mediators as the room holds, and the chunks of the edges take at most half
// of the room left beside the lists of the variable with the most edges, so that the edges are read in few chunks
// and the mediators in few passes. The removed edges are those of dpi_existence for every plan; only the operation
// counts (counters_host) depend on it. std::invalid_argument before any pass when the lists of the edges of one
// variable do not fit.
void dpi_split(const DpiStream& edges, int n_vars, float trim_threshold, size_t room, uint8_t* removed_device,
               uint8_t* removed_host, cudaStream_t stream, unsigned long long* counters_host) {
    if (edges.count == 0) return;
    const bool staged = !dpi_chunk_sizes(edges, 1).empty();
    const auto chunk_sizes = [&](int64_t chunk) { return dpi_chunk_sizes(edges, chunk); };
    const size_t rows = static_cast<size_t>(n_vars) * sizeof(int32_t);
    const std::vector<size_t> degree_sizes{2 * rows};
    if (allocated_bytes(joined(degree_sizes, chunk_sizes(1))) > room) {
        // (in the wording of the call, with what it holds)
        throw RefusedArgument(call_refusal(
            "DPI", allocated_bytes(joined(degree_sizes, chunk_sizes(1))), room,
            " for the degrees of " + std::to_string(n_vars) + " variables and the edges of one variable"));
    }
    // the degrees of the variables: one read of the edges
    std::vector<unsigned int> out_degree(static_cast<size_t>(n_vars));
    std::vector<unsigned int> in_degree(static_cast<size_t>(n_vars));
    {
        DeviceBuffer<unsigned int> degrees(2 * static_cast<size_t>(n_vars));
        TENEX_CUDA_CHECK(cudaMemsetAsync(degrees.get(), 0, 2 * rows, stream));
        const int64_t chunk = !staged ? edges.count
            : fitting_items(edges.count, std::numeric_limits<int64_t>::max(), room,
                            [&](int64_t c) { return joined(degree_sizes, chunk_sizes(c)); });
        DpiChunks chunks(edges, chunk, n_vars, stream);
        for (int64_t c = 0; c < chunks.chunks(); ++c) {
            chunks.stage(c);
            if (chunks.size() == 0) continue;
            dpi_degree_kernel<<<launch_grid(chunks.size()), kBlock, 0, stream>>>(
                chunks.sources(), chunks.targets(), chunks.size(), degrees.get(), degrees.get() + n_vars);
            TENEX_CUDA_CHECK(cudaGetLastError());
        }
        TENEX_CUDA_CHECK(cudaMemcpyAsync(out_degree.data(), degrees.get(), n_vars * sizeof(unsigned int),
                                         cudaMemcpyDeviceToHost, stream));
        TENEX_CUDA_CHECK(cudaMemcpyAsync(in_degree.data(), degrees.get() + n_vars, n_vars * sizeof(unsigned int),
                                         cudaMemcpyDeviceToHost, stream));
        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    // a list never holds more entries than there are edges
    int64_t longest = 0;
    for (int k = 0; k < n_vars; ++k) longest += out_degree[k];
    size_t sort_bytes = 0;
    {
        cub::DoubleBuffer<uint64_t> keys(nullptr, nullptr);
        cub::DoubleBuffer<uint64_t> payload(nullptr, nullptr);
        TENEX_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, keys, payload,
                                                         static_cast<int>(std::max<int64_t>(longest, 1)), 0, 64,
                                                         stream));
    }
    // After the chunk of the edges: the temporary storage of the sort, the cursor and the counters.
    const std::vector<size_t> fixed{sort_bytes, sizeof(unsigned long long), 5 * sizeof(unsigned long long)};
    // The allocations of a pass over mediators with `into` edges i -> k and `from` edges k -> j, in the order that the
    // pass makes them and all held until it ends: the row ranges of the three lists, the keys and payloads of the
    // widest list with their alternate buffers (which every list is sorted in), and the ends and values of the three
    // lists (the lookup list has at most the entries of the out- and in-lists together). (The pages of cudaMalloc
    // follow the order of the allocations: when the keys of each list were made and freed in turn, the ends and values
    // of the first lists took pages that the keys of the last one could not share, one page more than this plan, and
    // the pass ran out of memory at 2 to 18 pages on an RTX 2080 Ti.)
    const auto pass_sizes = [&](uint64_t into, uint64_t from) {
        const uint64_t kinds[3] = {into, from, std::min<uint64_t>(into + from, static_cast<uint64_t>(longest))};
        const uint64_t widest_kind = std::max({kinds[0], kinds[1], kinds[2]});
        std::vector<size_t> sizes(6, rows);
        for (int buffer = 0; buffer < 4; ++buffer) sizes.push_back(static_cast<size_t>(widest_kind) * sizeof(uint64_t));
        for (uint64_t entries : kinds) {
            sizes.push_back(static_cast<size_t>(entries) * sizeof(int32_t));
            sizes.push_back(static_cast<size_t>(entries) * sizeof(float));
        }
        return sizes;
    };
    const auto all_sizes = [&](int64_t chunk, uint64_t into, uint64_t from) {
        return joined(joined(chunk_sizes(chunk), fixed), pass_sizes(into, from));
    };
    // The mediator with the costliest pass alone must fit beside a chunk of one edge.
    int widest = 0;
    size_t widest_bytes = 0;
    for (int k = 0; k < n_vars; ++k) {
        const size_t bytes = allocated_bytes(all_sizes(1, in_degree[k], out_degree[k]));
        if (bytes > widest_bytes) {
            widest_bytes = bytes;
            widest = k;
        }
    }
    if (widest_bytes > room) {
        throw RefusedArgument(call_refusal(
            "DPI", widest_bytes, room,
            " for the edges of one variable (" +
                std::to_string(static_cast<uint64_t>(out_degree[widest]) + in_degree[widest]) + " edges)"));
    }
    // The chunks of the edges take at most half of the room left beside the pass of that mediator (at least a page),
    // so that the edges are read in few chunks and the mediators in few passes; the pass of that mediator fits beside
    // the chunk.
    const size_t beside = allocated_bytes(joined(fixed, pass_sizes(in_degree[widest], out_degree[widest])));
    int64_t chunk = edges.count;
    if (staged) {
        chunk = fitting_items(edges.count, std::numeric_limits<int64_t>::max(),
                              std::max(kDevicePageBytes, room > beside ? (room - beside) / 2 : 0), chunk_sizes);
        chunk = std::min(chunk, fitting_items(edges.count, std::numeric_limits<int64_t>::max(), room,
                                              [&](int64_t c) {
                                                  return all_sizes(c, in_degree[widest], out_degree[widest]);
                                              }));
    }
    std::vector<int> bounds{0};
    uint64_t into = 0;
    uint64_t from = 0;
    for (int k = 0; k < n_vars; ++k) {
        if (into + from > 0 && allocated_bytes(all_sizes(chunk, into + in_degree[k], from + out_degree[k])) > room) {
            bounds.push_back(k);
            into = 0;
            from = 0;
        }
        into += in_degree[k];
        from += out_degree[k];
    }
    bounds.push_back(n_vars);
    const int64_t passes = static_cast<int64_t>(bounds.size()) - 1;

    DpiChunks chunks(edges, chunk, n_vars, stream);
    last_network_plan.dpi_passes = passes;
    last_network_plan.dpi_chunks = chunks.chunks();
    DeviceBuffer<uint8_t> sort_temp(sort_bytes);
    DeviceBuffer<unsigned long long> cursor(1);
    DeviceBuffer<unsigned long long> counters(5);
    TENEX_CUDA_CHECK(cudaMemsetAsync(counters.get(), 0, 5 * sizeof(unsigned long long), stream));
    std::vector<uint8_t> host_removed;
    if (edges.host) host_removed.resize(static_cast<size_t>(std::min<int64_t>(chunk, edges.count)));
    for (int64_t pass = 0; pass < passes; ++pass) {
        const int k0 = bounds[pass];
        const int k1 = bounds[pass + 1];
        uint64_t into = 0;      // edges i -> k
        uint64_t from = 0;      // edges k -> j
        for (int k = k0; k < k1; ++k) {
            into += in_degree[k];
            from += out_degree[k];
        }
        const uint64_t sizes[3] = {into, from, std::min<uint64_t>(into + from, static_cast<uint64_t>(longest))};
        const uint64_t widest_kind = std::max({sizes[0], sizes[1], sizes[2]});
        // (the allocations of pass_sizes in its order, held until the pass ends: the row ranges, the keys and
        // payloads of the widest list, then the ends and values of every list at the size of its edges)
        DeviceBuffer<int32_t> begin[3];
        DeviceBuffer<int32_t> end[3];
        for (int kind = 0; kind < 3; ++kind) {
            begin[kind].reset(static_cast<size_t>(n_vars));
            end[kind].reset(static_cast<size_t>(n_vars));
            TENEX_CUDA_CHECK(cudaMemsetAsync(begin[kind].get(), 0, n_vars * sizeof(int32_t), stream));
            TENEX_CUDA_CHECK(cudaMemsetAsync(end[kind].get(), 0, n_vars * sizeof(int32_t), stream));
        }
        DeviceBuffer<uint64_t> keys(widest_kind);
        DeviceBuffer<uint64_t> keys_alternate(widest_kind);
        DeviceBuffer<uint64_t> payload(widest_kind);
        DeviceBuffer<uint64_t> payload_alternate(widest_kind);
        DeviceBuffer<int32_t> ends[3];
        DeviceBuffer<float> values[3];
        for (int kind = 0; kind < 3; ++kind) {
            ends[kind].reset(static_cast<size_t>(sizes[kind]));
            values[kind].reset(static_cast<size_t>(sizes[kind]));
        }
        for (int kind = 0; kind < 3; ++kind) {
            if (sizes[kind] == 0) continue;
            TENEX_CUDA_CHECK(cudaMemsetAsync(cursor.get(), 0, sizeof(unsigned long long), stream));
            for (int64_t c = 0; c < chunks.chunks(); ++c) {
                chunks.stage(c);
                if (chunks.size() == 0) continue;
                dpi_range_entries_kernel<<<launch_grid(chunks.size()), kBlock, 0, stream>>>(
                    chunks.sources(), chunks.targets(), chunks.values(), chunks.size(), k0, k1, kind, keys.get(),
                    payload.get(), cursor.get());
                TENEX_CUDA_CHECK(cudaGetLastError());
            }
            unsigned long long filled = 0;
            TENEX_CUDA_CHECK(cudaMemcpyAsync(&filled, cursor.get(), sizeof(filled), cudaMemcpyDeviceToHost, stream));
            TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
            if (filled > sizes[kind]) throw std::logic_error("dpi_split: a list holds more entries than its edges");
            if (filled == 0) continue;
            cub::DoubleBuffer<uint64_t> key_buffer(keys.get(), keys_alternate.get());
            cub::DoubleBuffer<uint64_t> payload_buffer(payload.get(), payload_alternate.get());
            size_t bytes = sort_bytes;
            TENEX_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(sort_temp.get(), bytes, key_buffer, payload_buffer,
                                                             static_cast<int>(filled), 0, 64, stream));
            out_rows_kernel<<<launch_grid(filled), kBlock, 0, stream>>>(
                key_buffer.Current(), static_cast<int64_t>(filled), begin[kind].get(), end[kind].get());
            dpi_list_kernel<<<launch_grid(filled), kBlock, 0, stream>>>(
                payload_buffer.Current(), static_cast<int64_t>(filled), ends[kind].get(), values[kind].get());
            TENEX_CUDA_CHECK(cudaGetLastError());
            TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        const DpiLists lists{begin[0].get(), end[0].get(), ends[0].get(), values[0].get(),
                             begin[1].get(), end[1].get(), ends[1].get(), values[1].get(),
                             begin[2].get(), end[2].get(), ends[2].get(), values[2].get()};
        for (int64_t c = 0; c < chunks.chunks(); ++c) {
            chunks.stage(c);
            const int64_t size = chunks.size();
            if (size == 0) continue;
            uint8_t* removed = removed_device != nullptr ? removed_device + chunks.first() : chunks.removed();
            if (removed_device == nullptr) {
                TENEX_CUDA_CHECK(cudaMemsetAsync(removed, 0, static_cast<size_t>(size), stream));
            }
            dpi_existence_kernel<<<launch_grid(size), kBlock, 0, stream>>>(
                chunks.sources(), chunks.targets(), chunks.values(), size, trim_threshold, lists, removed,
                counters_host != nullptr ? counters.get() : nullptr, true);
            TENEX_CUDA_CHECK(cudaGetLastError());
            if (edges.flags != nullptr) {
                dpi_mark_flags_kernel<<<launch_grid(size), kBlock, 0, stream>>>(
                    removed, chunks.pair_ids(), size, edges.flags);
                TENEX_CUDA_CHECK(cudaGetLastError());
            } else if (removed_host != nullptr) {
                TENEX_CUDA_CHECK(cudaMemcpyAsync(host_removed.data(), removed, static_cast<size_t>(size),
                                                 cudaMemcpyDeviceToHost, stream));
                TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
                uint8_t* out = removed_host + chunks.first();
                for (int64_t e = 0; e < size; ++e) out[e] |= host_removed[static_cast<size_t>(e)];
            }
        }
        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    if (edges.flags != nullptr) {
        dpi_keep_flags_kernel<<<launch_grid(edges.count), kBlock, 0, stream>>>(edges.flags, edges.count);
        TENEX_CUDA_CHECK(cudaGetLastError());
    }
    if (counters_host != nullptr) {
        TENEX_CUDA_CHECK(cudaMemcpyAsync(counters_host, counters.get(), 4 * sizeof(unsigned long long),
                                         cudaMemcpyDeviceToHost, stream));
        counters_host[4] = 0;
    }
    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
}

// The pairs with a nonzero flag.
int64_t count_flagged(const uint8_t* flags, int64_t count, cudaStream_t stream) {
    if (count == 0) return 0;
    int64_t chunk = static_cast<int64_t>(kBlock) * 64;
    while ((count + chunk - 1) / chunk > (int64_t{1} << 20)) chunk *= 2;
    const int64_t n_chunks = (count + chunk - 1) / chunk;
    DeviceBuffer<int64_t> chunk_counts(static_cast<size_t>(n_chunks));
    count_flags_kernel<<<static_cast<unsigned int>(n_chunks), kBlock, 0, stream>>>(
        flags, count, chunk, chunk_counts.get());
    TENEX_CUDA_CHECK(cudaGetLastError());
    std::vector<int64_t> counts(static_cast<size_t>(n_chunks));
    TENEX_CUDA_CHECK(cudaMemcpyAsync(counts.data(), chunk_counts.get(), counts.size() * sizeof(int64_t),
                                     cudaMemcpyDeviceToHost, stream));
    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    int64_t total = 0;
    for (const int64_t c : counts) total += c;
    return total;
}

// DPI of the flagged pairs on their sparse adjacency: clears the flags of the
// trimmed edges (the existence test of dpi_existence). The edges are compacted
// and evaluated at once when that fits the device memory that is plannable now,
// else read from the flags in passes over ranges of the mediators (dpi_split,
// the same flags).
void sparse_dpi(
    uint8_t* flags,
    const float* te,
    const int32_t* source_ids,
    int n_vars,
    int n_sources,
    int64_t n_pairs,
    float trim_threshold,
    cudaStream_t stream) {
    last_network_plan.dpi_passes = 0;
    last_network_plan.dpi_chunks = 0;
    const int64_t count = count_flagged(flags, n_pairs, stream);
    if (count == 0) return;
    if (count > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        throw std::length_error("DPI supports at most 2^31 - 1 selected edges");
    }
    // the chunk counts of the compaction, the compacted pair ids, the sources, targets and values, the removed flags
    // and dpi_existence
    const size_t edges_bytes = static_cast<size_t>(count) * sizeof(int32_t);
    const size_t need = dpi_existence_bytes(
        {(static_cast<size_t>(n_pairs) / (kBlock * 64) + 1) * sizeof(int64_t), edges_bytes, edges_bytes, edges_bytes,
         edges_bytes, static_cast<size_t>(count)},
        count, n_vars, stream);
    const size_t room = plannable_device_bytes(need);
    if (need > room) {
        DpiStream edges;
        edges.flags = flags;
        edges.te = te;
        edges.source_ids = source_ids;
        edges.n_sources = n_sources;
        edges.count = n_pairs;
        dpi_split(edges, n_vars, trim_threshold, room, nullptr, nullptr, stream, nullptr);
        return;
    }
    DeviceBuffer<int32_t> selected;
    compact_flags(flags, n_pairs, selected, stream);
    DeviceBuffer<int32_t> sources(count);
    DeviceBuffer<int32_t> targets(count);
    DeviceBuffer<float> values(count);
    selected_edges_kernel<<<launch_grid(count), kBlock, 0, stream>>>(
        selected.get(), te, source_ids, n_vars, n_sources, count, sources.get(), targets.get(),
        values.get());
    TENEX_CUDA_CHECK(cudaGetLastError());
    DeviceBuffer<uint8_t> removed(count);
    dpi_existence(sources.get(), targets.get(), values.get(), count, n_vars, trim_threshold, removed.get(), stream,
                  nullptr, false);
    dpi_clear_flags_kernel<<<launch_grid(count), kBlock, 0, stream>>>(removed.get(), selected.get(), count, flags);
    TENEX_CUDA_CHECK(cudaGetLastError());
    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
}

// ---------------------------------------------------------------------------
// Device-resident trajectory input: cell selection, pseudotime order and the
// column gather that forms the pipeline input.
// ---------------------------------------------------------------------------

__device__ __forceinline__ bool trajectory_selected(
    const TrajectoryInput& trajectory, int64_t cell) {
    if (trajectory.selector == nullptr) return true;
    const int64_t offset = cell * trajectory.selector_stride;
    switch (trajectory.selector_type) {
    case kTrajectoryBool:
        return static_cast<const uint8_t*>(trajectory.selector)[offset] != 0;
    case kTrajectoryFloat32:
        return static_cast<const float*>(trajectory.selector)[offset] > 0.0f;
    default:
        return static_cast<const double*>(trajectory.selector)[offset] > 0.0;
    }
}

__device__ __forceinline__ float trajectory_pseudotime(
    const TrajectoryInput& trajectory, int64_t cell) {
    const int64_t offset = cell * trajectory.pseudotime_stride;
    if (trajectory.pseudotime_type == kTrajectoryFloat64) {
        // Conversion with round to nearest even, as numpy.float32 rounds.
        return __double2float_rn(
            static_cast<const double*>(trajectory.pseudotime)[offset]);
    }
    return static_cast<const float*>(trajectory.pseudotime)[offset];
}

// Unsigned key whose ascending order is the ascending order of the float
// values: -0 and +0 share the key of +0, and every NaN gets the largest key,
// after +inf.
__device__ __forceinline__ uint32_t trajectory_order_key(float value) {
    if (value != value) return 0xFFFFFFFFu;
    uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7FFFFFFFu) == 0u) bits = 0u;
    return (bits & 0x80000000u) != 0u ? ~bits : (bits | 0x80000000u);
}

__global__ void trajectory_flags_kernel(
    TrajectoryInput trajectory,
    int32_t* __restrict__ cells,
    uint8_t* __restrict__ flags,
    int64_t n_cells) {
    for (int64_t cell = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         cell < n_cells;
         cell += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        cells[cell] = static_cast<int32_t>(cell);
        flags[cell] = trajectory_selected(trajectory, cell) ? 1 : 0;
    }
}

__global__ void trajectory_keys_kernel(
    TrajectoryInput trajectory,
    const int32_t* __restrict__ cells,
    uint32_t* __restrict__ keys,
    int64_t count) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        keys[index] = trajectory_order_key(
            trajectory_pseudotime(trajectory, cells[index]));
    }
}

// output[row, column] = source[row * row_stride + cell * cell_stride] with
// cell = order[column] (or column when order is null). A plain copy of the
// float32 values.
__global__ void gather_cells_kernel(
    const float* __restrict__ source,
    int64_t row_stride,
    int64_t cell_stride,
    const int32_t* __restrict__ order,
    float* __restrict__ output,
    int rows,
    int64_t columns) {
    const int64_t total = static_cast<int64_t>(rows) * columns;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < total;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t row = index / columns;
        const int64_t column = index - row * columns;
        const int64_t cell = order != nullptr ? order[column] : column;
        output[index] = source[row * row_stride + cell * cell_stride];
    }
}

// flags bit 0: a value is NaN or infinite; bit 1: a value is not positive.
__global__ void input_value_flags_kernel(
    const float* __restrict__ values,
    int64_t count,
    int* __restrict__ flags) {
    int local = 0;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const float value = values[index];
        if (!isfinite(value)) local |= 1;
        if (!(value > 0.0f)) local |= 2;
    }
    if (local != 0) atomicOr(flags, local);
}
TENEX_KERNEL_STACK_MODULE(input_value_flags_kernel);
// (the k-means binning: its stack only in the stages that launch it, kernel_stack_stage.h)
TENEX_KERNEL_STACK_GROUP(native_kmeans_kernel, tenex_stack::groups::kNativeKmeans);

// The stream of the caller's work: null is the legacy default stream (the default stream of PyTorch, whose handle is
// null), which the private non-blocking streams do not wait for implicitly.
cudaStream_t upstream_handle(void* upstream_stream) {
    return upstream_stream != nullptr ? static_cast<cudaStream_t>(upstream_stream) : cudaStreamLegacy;
}

void wait_for_upstream(void* upstream_stream, cudaStream_t stream) {
    cudaEvent_t ready{};
    TENEX_CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    cudaError_t status = cudaEventRecord(ready, upstream_handle(upstream_stream));
    if (status == cudaSuccess) status = cudaStreamWaitEvent(stream, ready, 0);
    cudaEventDestroy(ready);
    TENEX_CUDA_CHECK(status);
}

void check_trajectory_input(const TrajectoryInput& trajectory) {
    if (trajectory.pseudotime != nullptr &&
        trajectory.pseudotime_type != kTrajectoryFloat32 &&
        trajectory.pseudotime_type != kTrajectoryFloat64) {
        throw std::invalid_argument("the pseudotime must be float32 or float64");
    }
    if (trajectory.selector != nullptr &&
        (trajectory.selector_type < kTrajectoryBool ||
         trajectory.selector_type > kTrajectoryFloat64)) {
        throw std::invalid_argument("the cell selector must be boolean, float32 or float64");
    }
}

// Selection and stable pseudotime order of the cells (see TrajectoryInput).
// Writes the ordered cell indices to `order` and returns their number. The
// only transfer to the host is the four-byte number of selected cells.
int64_t select_and_order_cells(
    const TrajectoryInput& trajectory,
    int64_t n_cells,
    int32_t* order,
    cudaStream_t stream) {
    if (n_cells < 1) throw std::invalid_argument("the trajectory has no cells");
    if (n_cells > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("the number of cells exceeds the int32 count limit");
    }
    const int count = static_cast<int>(n_cells);
    DeviceBuffer<int32_t> cells(count);
    DeviceBuffer<uint8_t> flags(count);
    trajectory_flags_kernel<<<launch_grid(count), kBlock, 0, stream>>>(
        trajectory, cells.get(), flags.get(), n_cells);
    TENEX_CUDA_CHECK(cudaGetLastError());
    DeviceBuffer<int32_t> selected_cells;
    if (trajectory.pseudotime != nullptr) selected_cells.reset(count);
    int32_t* selected = trajectory.pseudotime != nullptr ? selected_cells.get() : order;
    DeviceBuffer<int> selected_count_device(1);
    const int selected_count = select_flagged(
        cells.get(), flags.get(), selected, selected_count_device.get(), count, stream);
    if (selected_count == 0 || trajectory.pseudotime == nullptr) return selected_count;

    DeviceBuffer<uint32_t> keys(selected_count);
    DeviceBuffer<uint32_t> sorted_keys(selected_count);
    trajectory_keys_kernel<<<launch_grid(selected_count), kBlock, 0, stream>>>(
        trajectory, selected, keys.get(), selected_count);
    TENEX_CUDA_CHECK(cudaGetLastError());
    // The least-significant-digit radix sort keeps cells with equal keys in
    // the order of the input, which is ascending cell order.
    size_t bytes = 0;
    TENEX_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
        nullptr, bytes, keys.get(), sorted_keys.get(), selected, order,
        selected_count, 0, 32, stream));
    DeviceBuffer<uint8_t> temporary(bytes);
    TENEX_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
        temporary.get(), bytes, keys.get(), sorted_keys.get(), selected, order,
        selected_count, 0, 32, stream));
    return selected_count;
}

size_t host_page_bytes() {
#if defined(_WIN32)
    const long page = 4096;   // (the page of Windows on x64 and ARM64; <windows.h> stays out of this file)
#else
    const long page = sysconf(_SC_PAGESIZE);
#endif
    return page > 0 ? static_cast<size_t>(page) : size_t{4096};
}

// Registers whole host pages as page-locked memory of every device (portable) while alive. Registration is a
// speed-up only: when the driver refuses it (for example pages already registered by the caller), the copies
// read or write the same bytes as pageable memory through the staging of the driver. Registering and
// unregistering wait for the kernels running on the devices of the process, so run_pipeline_multi does both
// only while none of its devices has work in flight.
class HostPages {
public:
    HostPages() = default;
    ~HostPages() { release(); }
    HostPages(const HostPages&) = delete;
    HostPages& operator=(const HostPages&) = delete;
    // Registers the pages [begin, end) (page-aligned addresses); an empty range registers nothing.
    void lock(uintptr_t begin, uintptr_t end) {
        release();
        if (end <= begin) return;
        void* pointer = reinterpret_cast<void*>(begin);
        if (cudaHostRegister(pointer, end - begin, cudaHostRegisterPortable) == cudaSuccess) {
            pointer_ = pointer;
        } else {
            cudaGetLastError();
        }
    }
    void release() {
        if (pointer_ != nullptr) cudaHostUnregister(pointer_);
        pointer_ = nullptr;
    }
    bool locked() const { return pointer_ != nullptr; }

private:
    void* pointer_ = nullptr;
};

// Host memory without initialization in whole 2 MiB units, advised as transparent huge pages: its pages become
// resident when they are first written (prefault) and are then registered quickly (measured: about 0.01 s per GB,
// against about 0.24 s per GB for fresh 4 KiB pages).
struct HostBytes {
    explicit HostBytes(size_t bytes) : size(bytes) {
        if (bytes == 0) return;
        constexpr size_t kHuge = size_t{2} << 20;
        capacity = (bytes + kHuge - 1) / kHuge * kHuge;
#if defined(_WIN32)
        // (Windows: aligned memory of the C runtime, freed by _aligned_free; ordinary pages, no advice)
        data = static_cast<uint8_t*>(_aligned_malloc(capacity, kHuge));
#else
        data = static_cast<uint8_t*>(std::aligned_alloc(kHuge, capacity));
#endif
        if (data == nullptr) throw std::bad_alloc();
#if !defined(_WIN32)
        madvise(data, capacity, MADV_HUGEPAGE);
#endif
    }
    // Writes every page of [offset, offset + count) once, so that later copies and registrations find them
    // resident.
    void prefault(size_t offset, size_t count) {
        const size_t page = host_page_bytes();
        for (size_t at = offset; at < offset + count; at += page) data[at] = 0;
    }
#if defined(_WIN32)
    ~HostBytes() { _aligned_free(data); }
#else
    ~HostBytes() { std::free(data); }
#endif
    HostBytes(const HostBytes&) = delete;
    HostBytes& operator=(const HostBytes&) = delete;
    uint8_t* data = nullptr;
    size_t size = 0;
    size_t capacity = 0;    // whole pages
};

// Rings made and freed in this process (upload_ring_stats, for the tests): a ring registers its slots once when it
// is made and unregisters them once when it is freed.
std::atomic<int64_t> upload_rings_made{0};
std::atomic<int64_t> upload_rings_freed{0};

// Page-locked staging of host-to-device uploads: kRingThreads host threads copy pieces of the source into two
// page-locked slots each and send them to the device, so that the host copies of several pieces and the transfers
// overlap. A single pageable copy runs at about 10-19 GB/s with one driver thread (three such copies at
// once about 7 GB/s each); four threads with slots reached 15-17 GB/s for each of three devices at once. The
// slots are registered when the ring is made and unregistered when it is destroyed, both of which wait for the
// kernels running on the devices of the process. A ring is kept for its device across calls (upload_ring) and
// released only by release_upload_rings or at the end of the call that holds it last. A call takes the ring of a
// device before any of its work is queued, when its plan foresees a copy of at least the ring size
// (RingSlot::prepare); with several devices, the rings of all of them before any device has work. A copy that the
// plan did not foresee (a chunk or a block planned later, from the memory left then) takes the ring when it comes
// (RingSlot::for_upload). One upload at a time uses the slots of a ring (a later upload waits for the copies of the
// earlier one from a slot before it writes the slot). Same bytes as one copy.
class HostRing {
public:
    static constexpr int kRingThreads = 4;
    static constexpr size_t kSlotBytes = size_t{32} << 20;
    // Uploads below kUploadRingMinimumBytes take one pageable copy (the test hook upload_ring_min_mb sets another
    // size): in the measurement the ring saved 0.16 s for 8.45 GB on one GPU and up to 0.1 s for 2.8 GB blocks on three
    // GPUs, and nothing for 0.88 GB blocks.
    static constexpr size_t kUploadRingMinimumBytes = size_t{1} << 30;
    static size_t minimum_bytes() {
        const char* value = tenex_hooks::get("upload_ring_min_mb");
        if (value != nullptr && *value != '\0') {
            char* end = nullptr;
            const double megabytes = std::strtod(value, &end);
            if (end == value || *end != '\0' || !(megabytes >= 0.0)) {
                throw std::invalid_argument("the hook upload_ring_min_mb must be a non-negative number");
            }
            return static_cast<size_t>(megabytes * 1024.0 * 1024.0);
        }
        return kUploadRingMinimumBytes;
    }

    explicit HostRing(int device) : device_(device), memory_(kRingThreads * 2 * kSlotBytes) {
        memory_.prefault(0, memory_.capacity);
        pages_.lock(reinterpret_cast<uintptr_t>(memory_.data),
                    reinterpret_cast<uintptr_t>(memory_.data) + memory_.capacity);
        ++upload_rings_made;
        int previous = device;
        cudaGetDevice(&previous);
        cudaSetDevice(device);
        for (cudaEvent_t& event : done_) {
            if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                event = nullptr;
            }
        }
        cudaSetDevice(previous);
    }
    ~HostRing() {
        int previous = device_;
        cudaGetDevice(&previous);
        cudaSetDevice(device_);
        for (cudaEvent_t event : done_) {
            if (event != nullptr) {
                cudaEventSynchronize(event);
                cudaEventDestroy(event);
            }
        }
        pages_.release();
        cudaSetDevice(previous);
        ++upload_rings_freed;
    }
    HostRing(const HostRing&) = delete;
    HostRing& operator=(const HostRing&) = delete;

    bool usable(size_t bytes) const {
        if (bytes == 0 || bytes < minimum_bytes()) return false;
        return ready();
    }

    // Whether the slots are page-locked and their events exist (uploads of any size can use the ring).
    bool ready() const {
        if (!pages_.locked()) return false;
        for (cudaEvent_t event : done_) if (event == nullptr) return false;
        return true;
    }

    struct Piece {
        void* destination;
        const void* source;
        size_t bytes;
    };

    // Copies several host ranges to the device, queued on `stream`: the slot-sized parts of all pieces are shared
    // by the threads of one round (one start of the threads for all pieces).
    void upload_pieces(const std::vector<Piece>& pieces, cudaStream_t stream) {
        const std::lock_guard<std::mutex> using_slots(use_);
        std::vector<Piece> parts;
        for (const Piece& piece : pieces) {
            for (size_t offset = 0; offset < piece.bytes; offset += kSlotBytes) {
                parts.push_back(Piece{static_cast<uint8_t*>(piece.destination) + offset,
                                      static_cast<const uint8_t*>(piece.source) + offset,
                                      std::min(kSlotBytes, piece.bytes - offset)});
            }
        }
        std::vector<std::exception_ptr> errors(kRingThreads);
        std::vector<std::thread> threads;
        const tenex_threads::JoinOnExit joined_threads(threads);
        threads.reserve(kRingThreads);
        for (int thread = 0; thread < kRingThreads; ++thread) {
            tenex_threads::start(threads, [&, thread] {
                try {
                    TENEX_CUDA_CHECK(cudaSetDevice(device_));
                    int turn = 0;
                    for (size_t part = thread; part < parts.size(); part += kRingThreads, ++turn) {
                        const int slot = thread * 2 + (turn & 1);
                        uint8_t* staging = memory_.data + static_cast<size_t>(slot) * kSlotBytes;
                        if (used_[slot]) TENEX_CUDA_CHECK(cudaEventSynchronize(done_[slot]));
                        std::memcpy(staging, parts[part].source, parts[part].bytes);
                        TENEX_CUDA_CHECK(cudaMemcpyAsync(parts[part].destination, staging, parts[part].bytes,
                                                         cudaMemcpyHostToDevice, stream));
                        TENEX_CUDA_CHECK(cudaEventRecord(done_[slot], stream));
                        used_[slot] = true;
                    }
                } catch (...) {
                    errors[thread] = std::current_exception();
                }
            });
        }
        tenex_threads::join_all(threads);
        for (const std::exception_ptr& error : errors) {
            if (error) std::rethrow_exception(error);
        }
    }

    // Copies `bytes` from `source` (host) to `destination` (device of the ring), queued on `stream`.
    void upload(void* destination, const void* source, size_t bytes, cudaStream_t stream) {
        const std::lock_guard<std::mutex> using_slots(use_);
        const size_t pieces = (bytes + kSlotBytes - 1) / kSlotBytes;
        std::vector<std::exception_ptr> errors(kRingThreads);
        std::vector<std::thread> threads;
        const tenex_threads::JoinOnExit joined_threads(threads);
        threads.reserve(kRingThreads);
        for (int thread = 0; thread < kRingThreads; ++thread) {
            tenex_threads::start(threads, [&, thread] {
                try {
                    TENEX_CUDA_CHECK(cudaSetDevice(device_));
                    int turn = 0;
                    for (size_t piece = thread; piece < pieces; piece += kRingThreads, ++turn) {
                        const int slot = thread * 2 + (turn & 1);
                        uint8_t* staging = memory_.data + static_cast<size_t>(slot) * kSlotBytes;
                        const size_t offset = piece * kSlotBytes;
                        const size_t count = std::min(kSlotBytes, bytes - offset);
                        if (used_[slot]) TENEX_CUDA_CHECK(cudaEventSynchronize(done_[slot]));
                        std::memcpy(staging, static_cast<const uint8_t*>(source) + offset, count);
                        TENEX_CUDA_CHECK(cudaMemcpyAsync(static_cast<uint8_t*>(destination) + offset, staging, count,
                                                         cudaMemcpyHostToDevice, stream));
                        TENEX_CUDA_CHECK(cudaEventRecord(done_[slot], stream));
                        used_[slot] = true;
                    }
                } catch (...) {
                    errors[thread] = std::current_exception();
                }
            });
        }
        tenex_threads::join_all(threads);
        for (const std::exception_ptr& error : errors) {
            if (error) std::rethrow_exception(error);
        }
    }

private:
    int device_;
    HostBytes memory_;
    HostPages pages_;
    cudaEvent_t done_[kRingThreads * 2] = {};
    bool used_[kRingThreads * 2] = {};
    // (one upload at a time: the slots, their events and used_)
    std::mutex use_;
};

// The upload ring of each device of the process, made at the first upload that takes a ring and kept for the later
// calls, so that a call neither allocates, prefaults, registers nor unregisters its 256 MiB of host memory again (on
// a host with fragmented memory the huge-page faults of a new ring can wait for memory compaction, and registering
// and unregistering go through the driver and wait for the devices). A ring whose slots could not be page-locked is
// not kept (the call uses it as before, and the next call makes a new one). The rings stay until
// release_upload_rings (tenex.native.release_upload_rings, which Python also calls at interpreter exit); a call that
// holds a ring keeps it until the call ends. The uploads are those of a new ring (the same slots and copies).
struct UploadRingEntry {
    std::mutex mutex;                   // (the making of the ring of one device)
    std::shared_ptr<HostRing> ring;
};

struct UploadRingPool {
    std::mutex mutex;                   // (the entries)
    std::map<int, std::unique_ptr<UploadRingEntry>> entries;
};

// The pool of the process (never destroyed: the rings are freed from Python while the CUDA runtime is loaded). A
// child made by fork takes a new, empty pool (native_state_after_fork): it may inherit locks that other threads of
// the parent held at the fork, and rings registered with the CUDA context of the parent; it leaves both alone.
UploadRingPool* upload_ring_pool = new UploadRingPool();

// The ring of `device`: the kept one, else a new one (kept when its slots are page-locked). The rings of several
// devices are made at once (each device has its own lock).
std::shared_ptr<HostRing> upload_ring(int device) {
    UploadRingPool* pool = upload_ring_pool;
    UploadRingEntry* entry = nullptr;
    {
        const std::lock_guard<std::mutex> lock(pool->mutex);
        std::unique_ptr<UploadRingEntry>& slot = pool->entries[device];
        if (!slot) slot = std::make_unique<UploadRingEntry>();
        entry = slot.get();
    }
    const std::lock_guard<std::mutex> lock(entry->mutex);
    if (entry->ring) return entry->ring;
    // (The test hook native_ring_make_delay_ms holds the lock of the device that many milliseconds before
    // a ring is made, so that a test can fork while another thread makes one; the hook native_ring_make_delay_file
    // names a file written once the lock is held, before the wait, for the test to know it.)
    const char* delay = tenex_hooks::get("native_ring_make_delay_ms");
    if (delay != nullptr && delay[0] != '\0') {
        const char* marker = tenex_hooks::get("native_ring_make_delay_file");
        if (marker != nullptr && marker[0] != '\0') {
            if (std::FILE* file = std::fopen(marker, "w")) {
                std::fputs("held\n", file);
                std::fclose(file);
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(std::max(0L, std::atol(delay))));
    }
    std::shared_ptr<HostRing> ring = std::make_shared<HostRing>(device);
    if (ring->ready()) entry->ring = ring;
    return ring;
}

// The upload ring of one device for the uploads of one call: the ring of the device (upload_ring) is taken before
// any work of the call is queued when the plan of the call foresees a copy of at least HostRing::minimum_bytes()
// (prepare, from largest_host_copy: whole, a chunk of genes planned as run_pipeline_from plans it, or an array of
// sparse rows). A copy that the plan did not foresee (the memory changed between the plan and the copy, or a block
// halved because its bins do not fit) takes the ring when it comes (for_upload). A call whose uploads are all
// smaller takes no ring and makes none. The call holds the ring until it ends.
struct RingSlot {
    int device = -1;                    // (-1: pageable copies only)
    std::shared_ptr<HostRing> ring;

    // Takes the ring now when the largest foreseen copy, `largest` bytes, reaches the ring size.
    void prepare(size_t largest) {
        if (device >= 0 && !ring && largest > 0 && largest >= HostRing::minimum_bytes()) ring = upload_ring(device);
    }

    // The page-locked ring for an upload of `bytes` bytes, or null for a pageable copy (the same bytes).
    HostRing* for_upload(size_t bytes) {
        if (device < 0 || bytes == 0 || bytes < HostRing::minimum_bytes()) return nullptr;
        if (!ring) ring = upload_ring(device);
        return ring->ready() ? ring.get() : nullptr;
    }
};

// In a child made by fork: new, empty native state. The child has only the thread that forked; a lock of the parent
// that another thread held at the fork stays locked in the child forever, and the rings belong to the CUDA context of
// the parent. The old state is left as it is (never unlocked, freed or unregistered), so the child neither waits on
// an inherited lock (release_upload_rings at its exit, upload_ring_stats, a native call) nor calls CUDA for the rings
// of the parent.
void native_state_after_fork() {
    upload_ring_pool = new UploadRingPool();
}

// (Windows has no fork: no handler)
#if !defined(_WIN32)
[[maybe_unused]] const int native_fork_handler = pthread_atfork(nullptr, nullptr, native_state_after_fork);
#endif

// Source of the pipeline input rows: host memory (one transfer per row block)
// or a device matrix whose ordered cell columns are gathered on the device.
struct InputRows {
    const float* host = nullptr;
    // Host rows in compressed sparse rows (indptr of the first row of this input; see HostCsr).
    HostCsr csr;
    const DeviceMatrix* device = nullptr;
    const int32_t* order = nullptr;
    // The upload ring of the call for the host rows (null: one pageable copy per block).
    RingSlot* ring = nullptr;
    // Host rows of selected cells (host_order: the cells of the n_time columns) and strided host values (the value of
    // row g and cell c at host[g * host_gene_stride + c * host_cell_stride]; 0: the rows of n_time contiguous cells).
    const int32_t* host_order = nullptr;
    int64_t host_gene_stride = 0;
    int64_t host_cell_stride = 0;

    // Rows first_row .. first_row + rows - 1 of the selected cells, gathered on the host (several threads) into
    // pieces of rows that the available host memory holds, each copied to the device.
    void load_gathered(float* destination, int first_row, int rows, int64_t n_time, cudaStream_t stream) const {
        const int64_t gene_stride = host_gene_stride != 0 ? host_gene_stride : n_time;
        const int64_t cell_stride = host_cell_stride != 0 ? host_cell_stride : 1;
        const size_t row_bytes = static_cast<size_t>(n_time) * sizeof(float);
        const int64_t host_room = available_host_bytes();
        const int64_t piece = planned_items(rows, row_bytes,
                                            host_room > 0 ? static_cast<size_t>(host_room) : rows * row_bytes, rows);
        std::vector<float> staging(static_cast<size_t>(std::min<int64_t>(piece, rows)) * static_cast<size_t>(n_time));
        const int threads = static_cast<int>(std::max<unsigned>(1, std::min<unsigned>(
            8, std::thread::hardware_concurrency())));
        for (int64_t first = 0; first < rows; first += piece) {
            const int64_t count = std::min<int64_t>(piece, rows - first);
            std::vector<std::thread> workers;
            const tenex_threads::JoinOnExit joined_workers(workers);
            for (int worker = 0; worker < threads; ++worker) {
                tenex_threads::start(workers, [&, worker]() {
                    for (int64_t row = worker; row < count; row += threads) {
                        const float* values = host + (static_cast<int64_t>(first_row) + first + row) * gene_stride;
                        float* out = staging.data() + row * n_time;
                        for (int64_t column = 0; column < n_time; ++column) {
                            const int64_t cell = host_order != nullptr ? host_order[column] : column;
                            out[column] = values[cell * cell_stride];
                        }
                    }
                });
            }
            tenex_threads::join_all(workers);
            TENEX_CUDA_CHECK(cudaMemcpyAsync(destination + first * n_time, staging.data(),
                                             static_cast<size_t>(count) * row_bytes, cudaMemcpyHostToDevice, stream));
            TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }

    void load(float* destination, int first_row, int rows, int64_t n_time,
              cudaStream_t stream) const {
        const int64_t elements = static_cast<int64_t>(rows) * n_time;
        if (host != nullptr && (host_order != nullptr || host_gene_stride != 0)) {
            load_gathered(destination, first_row, rows, n_time, stream);
            return;
        }
        if (host != nullptr) {
            const size_t bytes = static_cast<size_t>(elements) * sizeof(float);
            const float* source = host + static_cast<int64_t>(first_row) * n_time;
            HostRing* staging = ring != nullptr ? ring->for_upload(bytes) : nullptr;
            if (staging != nullptr) {
                staging->upload(destination, source, bytes, stream);
            } else {
                TENEX_CUDA_CHECK(cudaMemcpyAsync(destination, source, bytes, cudaMemcpyHostToDevice, stream));
            }
            return;
        }
        gather_cells_kernel<<<launch_grid(elements), kBlock, 0, stream>>>(
            device->data + static_cast<int64_t>(first_row) * device->row_stride,
            device->row_stride, device->cell_stride, order, destination, rows, n_time);
        TENEX_CUDA_CHECK(cudaGetLastError());
    }
};

// Final bins of all genes of a run in host memory (genes x row_length, uint8, or uint16 when the run has more than
// 255 bins), the bin count of every gene and the parameters of the whole run.
struct HostBinsView {
    const uint8_t* bins = nullptr;
    bool wide = false;
    const int32_t* n_per_var = nullptr;
    int n_vars = 0;
    int64_t n_time = 0;           // samples of a row (work_time)
    int n_components = 1;
    int bin_max_alg = 0;
    int bin_max = 0;
    int tau = 1;
    // samples of every gene outside its most frequent bin (null: unknown), for the position lists of the class
    // execution that a tile leaves room for
    const int64_t* others = nullptr;
    int64_t row_length() const { return n_time * n_components; }
    int64_t effective_samples() const { return (n_time - tau) * static_cast<int64_t>(n_components); }
    int element_size() const { return wide ? 2 : 1; }
};

// Where the TE of a pair goes: an n x n matrix (row source, column target), or the pair values of the pair order of
// run_pipeline_from (without sources the targets ascending and the sources ascending for each target, with sources
// the sources in the given order and the targets ascending for each source; slot[source] is the position of a source).
struct PairWriter {
    float* matrix = nullptr;
    float* pairs = nullptr;
    const int32_t* slot = nullptr;
    int64_t n_vars = 0;
    void write(int64_t source, int64_t target, float value) const {
        if (matrix != nullptr) matrix[source * n_vars + target] = value;
        if (pairs == nullptr) return;
        if (slot != nullptr) {
            pairs[static_cast<int64_t>(slot[source]) * (n_vars - 1) + (target < source ? target : target - 1)] = value;
        } else {
            pairs[target * (n_vars - 1) + (source < target ? source : source - 1)] = value;
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------
// Several series (options.series_starts, the first cell of every series): the TE of the lag pairs (t, t + tau)
// within the series. The pairs enter every TE route as the bins of the L pairs (genes x 2L x components: the values
// at t in the columns 0 to L - 1, the values at t + tau in the columns L to 2L - 1) with the lag L, so that every
// kernel, plan and tile counts exactly these pairs.

// [first, end) of every series on the time axis of the bins (work_time columns): the cells of the series, or for
// FSBW-I (work_time = 2 n - 1 for n cells) the 2 m - 1 columns of a series of m cells, from column 2 s on (the
// midpoint between the last cell of a series and the first of the next lies in no series).
void series_columns(const Options& options, int64_t work_time, std::vector<int64_t>& first,
                    std::vector<int64_t>& end) {
    const bool interleaved = options.binarization_mode < 0 && options.binning_mode == kFsbwI;
    const int64_t cells = interleaved ? (work_time + 1) / 2 : work_time;
    const size_t count = options.series_starts.size();
    first.resize(count);
    end.resize(count);
    for (size_t g = 0; g < count; ++g) {
        const int64_t a = options.series_starts[g];
        const int64_t b = g + 1 < count ? options.series_starts[g + 1] : cells;
        if ((g == 0 && a != 0) || b <= a || b > cells) {
            throw std::invalid_argument("series_starts must increase from 0 within the cells");
        }
        first[g] = interleaved ? 2 * a : a;
        end[g] = interleaved ? 2 * b - 1 : b;
    }
}

// The samples of the TE of a gene pair: (work_time - tau) x n_components for one series, the lag pairs of every
// series (those of its columns from the first to the last tau before its end) x n_components for several series.
int64_t series_effective_samples(const Options& options, int64_t work_time, int64_t n_components) {
    if (options.series_starts.empty()) return (work_time - options.tau) * n_components;
    std::vector<int64_t> first, end;
    series_columns(options, work_time, first, end);
    int64_t samples = 0;
    for (size_t g = 0; g < first.size(); ++g) samples += std::max<int64_t>(0, end[g] - first[g] - options.tau);
    return samples * n_components;
}

// The column t of every lag pair (t, t + tau) within one series, in the order of the series and of time.
std::vector<int32_t> series_pair_columns(const Options& options, int64_t work_time) {
    std::vector<int64_t> first, end;
    series_columns(options, work_time, first, end);
    std::vector<int32_t> past;
    for (size_t g = 0; g < first.size(); ++g) {
        for (int64_t t = first[g]; t + options.tau < end[g]; ++t) past.push_back(static_cast<int32_t>(t));
    }
    if (past.empty()) {
        throw std::invalid_argument("tau leaves no lag pair: a lag pair lies within one series, and no series is "
                                    "longer than tau");
    }
    return past;
}

// The bins of the lag pairs of `rows` genes: out[g, i, c] = bins[g, past[i], c] for i < L and
// bins[g, past[i - L] + tau, c] for L <= i < 2 L.
template <typename Bin>
__global__ void gather_pair_bins_kernel(const Bin* __restrict__ bins, const int32_t* __restrict__ past,
                                        Bin* __restrict__ out, int64_t rows, int64_t row_length, int64_t L,
                                        int n_components, int tau) {
    const int64_t pair_row = 2 * L * n_components;
    const int64_t total = rows * pair_row;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < total;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t gene = index / pair_row;
        const int64_t within = index % pair_row;
        const int64_t column = within / n_components;
        const int component = static_cast<int>(within % n_components);
        const int64_t t = column < L ? past[column] : static_cast<int64_t>(past[column - L]) + tau;
        out[index] = bins[gene * row_length + t * n_components + component];
    }
}

// The bins of the lag pairs of several series in host memory (bins: genes x 2L x components, the TE of a pair with
// tau = L) and their view, made from the final bins of the genes.
struct HostPairBins {
    std::vector<uint8_t> bins;
    HostBinsView view;
};
HostPairBins series_pair_bins(const HostBinsView& genes, const Options& options) {
    const std::vector<int32_t> past = series_pair_columns(options, genes.n_time);
    const int64_t L = static_cast<int64_t>(past.size());
    const int64_t K = genes.n_components;
    const int64_t width = genes.element_size();
    const int64_t in_row = genes.row_length() * width;
    const int64_t out_row = 2 * L * K * width;
    HostPairBins pairs;
    pairs.bins.resize(static_cast<size_t>(genes.n_vars) * static_cast<size_t>(out_row));
    for (int64_t gene = 0; gene < genes.n_vars; ++gene) {
        const uint8_t* row = genes.bins + gene * in_row;
        uint8_t* out = pairs.bins.data() + gene * out_row;
        for (int64_t i = 0; i < 2 * L; ++i) {
            const int64_t t = i < L ? past[i] : static_cast<int64_t>(past[i - L]) + options.tau;
            std::memcpy(out + i * K * width, row + t * K * width, static_cast<size_t>(K * width));
        }
    }
    pairs.view = genes;
    pairs.view.bins = pairs.bins.data();
    pairs.view.n_time = 2 * L;
    pairs.view.tau = static_cast<int>(L);
    pairs.view.others = nullptr;
    return pairs;
}


// The TE of a run from final bins in host memory, in tiles (see run_pipeline_blocked).
void run_host_tiles(const HostBinsView& view, const Options& options, const std::vector<int>& devices,
                    Result& result);
bool te_stage_fits(const HostBinsView& view, const Options& options, size_t resident = 0);

// Device trajectory stage of run_pipeline_device.
struct DeviceStage {
    const TrajectoryInput* trajectory = nullptr;
    int32_t* order_out = nullptr;
    int64_t* selected_out = nullptr;
    void* upstream_stream = nullptr;
};

Result run_pipeline_from(
    const InputRows& input_rows,
    int n_vars,
    int64_t n_time,
    const Options& options,
    const DeviceStage* device_stage,
    const DeviceBins* bins_input = nullptr);

}  // namespace

int64_t cgroup_room(const std::string& proc_cgroup, const std::string& sys_root) {
    return cgroup_room_bytes(proc_cgroup, sys_root);
}

namespace {

// numpy.add.reduce of a contiguous float32 vector adds the float32 identity
// to the pairwise sum of all values: a block of at most 128 values is a leaf,
// a larger block is split after n/2 values rounded down to a multiple of 8.
// A leaf of fewer than 8 values is added in order from 0; a longer leaf uses
// eight partial sums, combined as ((r0 + r1) + (r2 + r3)) + ((r4 + r5) +
// (r6 + r7)), and adds its last n % 8 values in order.
constexpr int64_t kPairwiseLeaf = 128;
// Subtrees of the recursion of at most kPairwiseTask values are summed by one
// CUDA block each ("tasks"); the tree above them is combined on the host. A
// subtree of more than 128 values splits into parts of at least 64, so a task
// has at most kPairwiseTask / 64 leaves.
constexpr int64_t kPairwiseTask = 16384;
constexpr int kPairwiseTaskLeaves = static_cast<int>(kPairwiseTask / 64);
constexpr int kPairwiseThreads = 128;

int64_t pairwise_half(int64_t count) {
    int64_t half = count / 2;
    return half - half % 8;
}

void pairwise_tasks(int64_t offset, int64_t count, std::vector<int64_t>& offsets, std::vector<int32_t>& sizes) {
    if (count <= kPairwiseTask) {
        offsets.push_back(offset);
        sizes.push_back(static_cast<int32_t>(count));
        return;
    }
    const int64_t half = pairwise_half(count);
    pairwise_tasks(offset, half, offsets, sizes);
    pairwise_tasks(offset + half, count - half, offsets, sizes);
}

float pairwise_combine_tasks(int64_t count, const float*& task_sums) {
    if (count <= kPairwiseTask) return *task_sums++;
    const int64_t half = pairwise_half(count);
    // Left before right, as the recursion evaluates them.
    const volatile float left = pairwise_combine_tasks(half, task_sums);
    const volatile float right = pairwise_combine_tasks(count - half, task_sums);
    return left + right;
}

__device__ __forceinline__ float pairwise_term(
    float value, bool squared_deviation, float center) {
    if (!squared_deviation) return value;
    const float deviation = __fsub_rn(value, center);
    return __fmul_rn(deviation, deviation);
}

// Loaders of the summed values: a contiguous vector, or the pair values of
// tenex.inference.pair_values read in place from an n x n row-major matrix.
struct ContiguousValues {
    const float* values;
    __device__ __forceinline__ float operator()(int64_t i) const { return values[i]; }
};

// Pair p of the rows `sources` (every row when null), in the order of
// tenex.inference.build_pairs: block = p / (n - 1), rest = p % (n - 1),
// row = sources[block] (or block) and column = rest + (rest >= row), the
// off-diagonal entries of each row in column order.
struct PairValues {
    const float* matrix;
    const int64_t* sources;
    int64_t n;
    __device__ __forceinline__ float operator()(int64_t p) const {
        const int64_t width = n - 1;
        const int64_t block = p / width;
        const int64_t rest = p - block * width;
        const int64_t row = sources != nullptr ? sources[block] : block;
        const int64_t column = rest + (rest >= row ? 1 : 0);
        return matrix[row * n + column];
    }
};

// Pair p of tenex.inference.build_pairs (every pair) read from the n (n - 1) pair values of a run without sources,
// which hold the pairs target by target (pair_to_variables: id = target (n - 1) + source - (source > target)): row
// = p / (n - 1), column = rest + (rest >= row), and the value of the pair row -> column.
struct TargetMajorValues {
    const float* values;
    int64_t n;
    __device__ __forceinline__ float operator()(int64_t p) const {
        const int64_t width = n - 1;
        const int64_t row = p / width;
        const int64_t rest = p - row * width;
        const int64_t column = rest + (rest >= row ? 1 : 0);
        return values[column * width + row - (row > column ? 1 : 0)];
    }
};

__device__ float pairwise_combine_leaves(int count, int& cursor, const float* leaf_sums) {
    if (count <= kPairwiseLeaf) return leaf_sums[cursor++];
    int half = count / 2;
    half -= half % 8;
    const float left = pairwise_combine_leaves(half, cursor, leaf_sums);
    const float right = pairwise_combine_leaves(count - half, cursor, leaf_sums);
    return __fadd_rn(left, right);
}

// One task per block: the leaves of the subtree (thread 0, in the order of the
// recursion), their sums (eight lanes per leaf: lane j adds values j, j + 8,
// ... in order, the eight partial sums are combined as ((r0 + r1) + (r2 +
// r3)) + ((r4 + r5) + (r6 + r7)) by exchanges with lanes j ^ 1, j ^ 2 and
// j ^ 4, and lane 0 adds the last n % 8 values in order; a leaf of fewer than
// 8 values adds them in order from 0), then the combination of the leaf sums
// in the order of the recursion (thread 0).
template <class Load>
__global__ void __launch_bounds__(kPairwiseThreads) pairwise_task_kernel(
    Load load,
    const int64_t* __restrict__ offsets,
    const int32_t* __restrict__ sizes,
    float* __restrict__ sums,
    bool squared_deviation,
    float center,
    const float* center_device = nullptr) {
    __shared__ int32_t leaf_start[kPairwiseTaskLeaves];
    __shared__ int32_t leaf_length[kPairwiseTaskLeaves];
    __shared__ float leaf_sums[kPairwiseTaskLeaves];
    __shared__ int n_leaves;
    const int64_t base = offsets[blockIdx.x];
    const int size = sizes[blockIdx.x];
    if (center_device) center = *center_device;
    if (threadIdx.x == 0) {
        int stack_start[16];
        int stack_count[16];
        int top = 0;
        stack_start[0] = 0;
        stack_count[0] = size;
        top = 1;
        int k = 0;
        while (top > 0) {
            --top;
            const int start = stack_start[top];
            const int count = stack_count[top];
            if (count <= kPairwiseLeaf) {
                leaf_start[k] = start;
                leaf_length[k] = count;
                ++k;
                continue;
            }
            int half = count / 2;
            half -= half % 8;
            stack_start[top] = start + half;     // right, visited after the left part
            stack_count[top] = count - half;
            ++top;
            stack_start[top] = start;
            stack_count[top] = half;
            ++top;
        }
        n_leaves = k;
    }
    __syncthreads();
    const int lane = static_cast<int>(threadIdx.x & 7);
    const int group = static_cast<int>(threadIdx.x >> 3);
    constexpr int groups = kPairwiseThreads / 8;
    for (int round = 0; round * groups < n_leaves; ++round) {
        const int leaf = round * groups + group;
        const bool active = leaf < n_leaves;
        const int64_t a = active ? base + leaf_start[leaf] : 0;
        const int n = active ? leaf_length[leaf] : 0;
        const int limit = n - n % 8;
        float r = 0.0f;
        if (n >= 8) {
            r = pairwise_term(load(a + lane), squared_deviation, center);
            for (int i = 8; i < limit; i += 8) {
                r = __fadd_rn(r, pairwise_term(load(a + i + lane), squared_deviation, center));
            }
        }
        r = __fadd_rn(r, __shfl_xor_sync(0xffffffffu, r, 1));
        r = __fadd_rn(r, __shfl_xor_sync(0xffffffffu, r, 2));
        r = __fadd_rn(r, __shfl_xor_sync(0xffffffffu, r, 4));
        if (active && lane == 0) {
            float result;
            if (n < 8) {
                result = 0.0f;
                for (int i = 0; i < n; ++i) {
                    result = __fadd_rn(result, pairwise_term(load(a + i), squared_deviation, center));
                }
            } else {
                result = r;
                for (int i = limit; i < n; ++i) {
                    result = __fadd_rn(result, pairwise_term(load(a + i), squared_deviation, center));
                }
            }
            leaf_sums[leaf] = result;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int cursor = 0;
        sums[blockIdx.x] = pairwise_combine_leaves(size, cursor, leaf_sums);
    }
}

// The task offsets, sizes and sums of a pairwise sum of `tasks` tasks with sums of `sum_bytes` bytes, in the room of
// the current device before any of them is made: a least unit (the tasks fix the order of the additions), refused
// typed with the need of all three buffers together when the room cannot hold them, so that a fresh process at that
// need runs, in place of an allocation that fails and a retry.
void require_pairwise_room(size_t tasks, size_t sum_bytes) {
    const std::vector<size_t> sizes{tasks * sizeof(int64_t), tasks * sizeof(int32_t), tasks * sum_bytes};
    const size_t need = allocated_bytes(sizes);
    const size_t room = device_room_bytes(need);
    if (need > room) {
        // (in the wording of the call, with what it holds)
        throw RefusedArgument(call_refusal(
            "the pairwise sum", need, room,
            " for the offsets, sizes and sums of its " + std::to_string(tasks) + " tasks") +
            "; free device memory or use a GPU with more memory");
    }
}

template <class Load>
float pairwise_sum(
    Load load,
    int64_t count,
    bool squared_deviation,
    float center,
    int device,
    void* upstream_stream) {
    if (count < 0) throw std::invalid_argument("count must not be negative");
    if (count == 0) return 0.0f;
    TENEX_CUDA_CHECK(cudaSetDevice(device));
    StreamGuard stream_guard;
    const cudaStream_t stream = stream_guard.get();
    wait_for_upstream(upstream_stream, stream);
    std::vector<int64_t> offsets;
    std::vector<int32_t> sizes;
    offsets.reserve(static_cast<size_t>(count / (kPairwiseTask / 2) + 2));
    sizes.reserve(offsets.capacity());
    pairwise_tasks(0, count, offsets, sizes);
    const int64_t n_tasks = static_cast<int64_t>(offsets.size());
    require_pairwise_room(offsets.size(), sizeof(float));
    DeviceBuffer<int64_t> offsets_device(offsets.size());
    DeviceBuffer<int32_t> sizes_device(sizes.size());
    DeviceBuffer<float> sums_device(offsets.size());
    TENEX_CUDA_CHECK(cudaMemcpyAsync(
        offsets_device.get(), offsets.data(), offsets.size() * sizeof(int64_t),
        cudaMemcpyHostToDevice, stream));
    TENEX_CUDA_CHECK(cudaMemcpyAsync(
        sizes_device.get(), sizes.data(), sizes.size() * sizeof(int32_t),
        cudaMemcpyHostToDevice, stream));
    pairwise_task_kernel<<<static_cast<unsigned int>(n_tasks), kPairwiseThreads, 0, stream>>>(
        load, offsets_device.get(), sizes_device.get(), sums_device.get(), squared_deviation, center);
    TENEX_CUDA_CHECK(cudaGetLastError());
    std::vector<float> sums(offsets.size());
    TENEX_CUDA_CHECK(cudaMemcpyAsync(
        sums.data(), sums_device.get(), sums.size() * sizeof(float),
        cudaMemcpyDeviceToHost, stream));
    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    const float* cursor = sums.data();
    const volatile float total = pairwise_combine_tasks(count, cursor);
    // numpy adds the result to the identity 0.0f.
    const volatile float identity = 0.0f;
    return identity + total;
}

// The float64 terms of the moments of tenex.inference._float64_zscores, from the float32 value x of element i
// and the pivot (the first value): d = double(x) - pivot, or with squared_deviation (d - center)^2, every
// operation rounded as NumPy rounds it.
template <class Load>
struct Float64Term {
    Load load;
    double pivot;
    double center;
    bool squared_deviation;
    __device__ __forceinline__ double operator()(int64_t i) const {
        const double d = __dsub_rn(static_cast<double>(load(i)), pivot);
        if (!squared_deviation) return d;
        const double deviation = __dsub_rn(d, center);
        return __dmul_rn(deviation, deviation);
    }
};

__device__ double pairwise_combine_leaves_float64(int count, int& cursor, const double* leaf_sums) {
    if (count <= kPairwiseLeaf) return leaf_sums[cursor++];
    int half = count / 2;
    half -= half % 8;
    const double left = pairwise_combine_leaves_float64(half, cursor, leaf_sums);
    const double right = pairwise_combine_leaves_float64(count - half, cursor, leaf_sums);
    return __dadd_rn(left, right);
}

// pairwise_task_kernel in float64: the same leaves, lanes and order of the additions, float64 terms and sums.
template <class Term>
__global__ void __launch_bounds__(kPairwiseThreads) pairwise_task_kernel_float64(
    Term term,
    const int64_t* __restrict__ offsets,
    const int32_t* __restrict__ sizes,
    double* __restrict__ sums) {
    __shared__ int32_t leaf_start[kPairwiseTaskLeaves];
    __shared__ int32_t leaf_length[kPairwiseTaskLeaves];
    __shared__ double leaf_sums[kPairwiseTaskLeaves];
    __shared__ int n_leaves;
    const int64_t base = offsets[blockIdx.x];
    const int size = sizes[blockIdx.x];
    if (threadIdx.x == 0) {
        int stack_start[16];
        int stack_count[16];
        int top = 0;
        stack_start[0] = 0;
        stack_count[0] = size;
        top = 1;
        int k = 0;
        while (top > 0) {
            --top;
            const int start = stack_start[top];
            const int count = stack_count[top];
            if (count <= kPairwiseLeaf) {
                leaf_start[k] = start;
                leaf_length[k] = count;
                ++k;
                continue;
            }
            int half = count / 2;
            half -= half % 8;
            stack_start[top] = start + half;     // right, visited after the left part
            stack_count[top] = count - half;
            ++top;
            stack_start[top] = start;
            stack_count[top] = half;
            ++top;
        }
        n_leaves = k;
    }
    __syncthreads();
    const int lane = static_cast<int>(threadIdx.x & 7);
    const int group = static_cast<int>(threadIdx.x >> 3);
    constexpr int groups = kPairwiseThreads / 8;
    for (int round = 0; round * groups < n_leaves; ++round) {
        const int leaf = round * groups + group;
        const bool active = leaf < n_leaves;
        const int64_t a = active ? base + leaf_start[leaf] : 0;
        const int n = active ? leaf_length[leaf] : 0;
        const int limit = n - n % 8;
        double r = 0.0;
        if (n >= 8) {
            r = term(a + lane);
            for (int i = 8; i < limit; i += 8) {
                r = __dadd_rn(r, term(a + i + lane));
            }
        }
        r = __dadd_rn(r, __shfl_xor_sync(0xffffffffu, r, 1));
        r = __dadd_rn(r, __shfl_xor_sync(0xffffffffu, r, 2));
        r = __dadd_rn(r, __shfl_xor_sync(0xffffffffu, r, 4));
        if (active && lane == 0) {
            double result;
            if (n < 8) {
                result = 0.0;
                for (int i = 0; i < n; ++i) {
                    result = __dadd_rn(result, term(a + i));
                }
            } else {
                result = r;
                for (int i = limit; i < n; ++i) {
                    result = __dadd_rn(result, term(a + i));
                }
            }
            leaf_sums[leaf] = result;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int cursor = 0;
        sums[blockIdx.x] = pairwise_combine_leaves_float64(size, cursor, leaf_sums);
    }
}

double pairwise_combine_tasks_float64(int64_t count, const double*& task_sums) {
    if (count <= kPairwiseTask) return *task_sums++;
    const int64_t half = pairwise_half(count);
    // Left before right, as the recursion evaluates them.
    const volatile double left = pairwise_combine_tasks_float64(half, task_sums);
    const volatile double right = pairwise_combine_tasks_float64(count - half, task_sums);
    return left + right;
}

// numpy.add.reduce of the float64 terms of each block of `block` consecutive elements (the last block may be
// shorter), in block order: one launch for the tasks of every block, the tree of each block above its tasks
// combined on the host, and the identity 0.0 added as numpy adds it.
template <class Load>
std::vector<double> float64_block_sums(
    Load load,
    int64_t count,
    int64_t block,
    double pivot,
    double center,
    bool squared_deviation,
    int device,
    void* upstream_stream) {
    if (count < 0 || block < 1) throw std::invalid_argument("invalid count or block");
    std::vector<double> block_sums;
    if (count == 0) return block_sums;
    TENEX_CUDA_CHECK(cudaSetDevice(device));
    StreamGuard stream_guard;
    const cudaStream_t stream = stream_guard.get();
    wait_for_upstream(upstream_stream, stream);
    std::vector<int64_t> offsets;
    std::vector<int32_t> sizes;
    offsets.reserve(static_cast<size_t>(count / (kPairwiseTask / 2) + (count + block - 1) / block + 2));
    sizes.reserve(offsets.capacity());
    for (int64_t start = 0; start < count; start += block) {
        pairwise_tasks(start, std::min(block, count - start), offsets, sizes);
    }
    const int64_t n_tasks = static_cast<int64_t>(offsets.size());
    require_pairwise_room(offsets.size(), sizeof(double));
    DeviceBuffer<int64_t> offsets_device(offsets.size());
    DeviceBuffer<int32_t> sizes_device(sizes.size());
    DeviceBuffer<double> sums_device(offsets.size());
    TENEX_CUDA_CHECK(cudaMemcpyAsync(
        offsets_device.get(), offsets.data(), offsets.size() * sizeof(int64_t),
        cudaMemcpyHostToDevice, stream));
    TENEX_CUDA_CHECK(cudaMemcpyAsync(
        sizes_device.get(), sizes.data(), sizes.size() * sizeof(int32_t),
        cudaMemcpyHostToDevice, stream));
    pairwise_task_kernel_float64<<<static_cast<unsigned int>(n_tasks), kPairwiseThreads, 0, stream>>>(
        Float64Term<Load>{load, pivot, center, squared_deviation}, offsets_device.get(), sizes_device.get(),
        sums_device.get());
    TENEX_CUDA_CHECK(cudaGetLastError());
    std::vector<double> sums(offsets.size());
    TENEX_CUDA_CHECK(cudaMemcpyAsync(
        sums.data(), sums_device.get(), sums.size() * sizeof(double),
        cudaMemcpyDeviceToHost, stream));
    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    const double* cursor = sums.data();
    for (int64_t start = 0; start < count; start += block) {
        const volatile double total = pairwise_combine_tasks_float64(std::min(block, count - start), cursor);
        const volatile double identity = 0.0;
        block_sums.push_back(identity + total);
    }
    return block_sums;
}

// The z-score of pair p as the float32 tensor operations of
// tenex.inference.fdr compute it: (value - mean) / scale, each rounded.
struct PairZScore {
    PairValues values;
    float mean;
    float scale;
    __device__ __forceinline__ float operator()(int64_t p) const {
        return __fdiv_rn(__fsub_rn(values(p), mean), scale);
    }
};

// PairZScore of element p of a contiguous vector of pair values.
struct ValueZScore {
    ContiguousValues values;
    float mean;
    float scale;
    __device__ __forceinline__ float operator()(int64_t p) const {
        return __fdiv_rn(__fsub_rn(values(p), mean), scale);
    }
};

// PairZScore of pair p of the target-major pair values (TargetMajorValues).
struct TargetMajorZScore {
    TargetMajorValues values;
    float mean;
    float scale;
    __device__ __forceinline__ float operator()(int64_t p) const {
        return __fdiv_rn(__fsub_rn(values(p), mean), scale);
    }
};

// The float32 z-score of tenex.inference._float64_zscores of element p: (double(x) - pivot - center) / scale in
// float64, each operation rounded, then rounded to float32 (round to nearest, as numpy assigns it).
template <class Load>
struct Float64ZScore {
    Load values;
    double pivot;
    double center;
    double scale;
    __device__ __forceinline__ float operator()(int64_t p) const {
        const double deviation = __dsub_rn(__dsub_rn(static_cast<double>(values(p)), pivot), center);
        return __double2float_rn(__ddiv_rn(deviation, scale));
    }
};

// The z-scores of Float64ZScore written over the values (one thread for each value).
__global__ void float64_zscores_kernel(float* __restrict__ values, int64_t count, double pivot, double center,
                                       double scale) {
    const Float64ZScore<ContiguousValues> z{ContiguousValues{values}, pivot, center, scale};
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        values[i] = z(i);
    }
}

// Pairs whose z-score exceeds `threshold`, counted for each chunk of
// consecutive pairs (one CUDA block per chunk).
template <class Score>
__global__ void count_above_kernel(
    Score z, int64_t count, int64_t chunk, float threshold, int64_t* __restrict__ chunk_counts) {
    using BlockReduce = cub::BlockReduce<int64_t, kBlock>;
    __shared__ typename BlockReduce::TempStorage storage;
    const int64_t begin = static_cast<int64_t>(blockIdx.x) * chunk;
    const int64_t end = begin + chunk < count ? begin + chunk : count;
    int64_t local = 0;
    for (int64_t p = begin + threadIdx.x; p < end; p += blockDim.x) local += z(p) > threshold ? 1 : 0;
    const int64_t total = BlockReduce(storage).Sum(local);
    if (threadIdx.x == 0) chunk_counts[blockIdx.x] = total;
}

// The selected pairs and their z-scores in ascending pair order: each chunk
// writes from its offset, tile by tile, with the positions of a block scan.
template <class Score>
__global__ void select_above_kernel(
    Score z, int64_t count, int64_t chunk, float threshold,
    const int64_t* __restrict__ chunk_offsets, int64_t* __restrict__ index, float* __restrict__ scores) {
    using BlockScan = cub::BlockScan<int, kBlock>;
    __shared__ typename BlockScan::TempStorage storage;
    __shared__ int64_t base;
    const int64_t begin = static_cast<int64_t>(blockIdx.x) * chunk;
    const int64_t end = begin + chunk < count ? begin + chunk : count;
    if (threadIdx.x == 0) base = chunk_offsets[blockIdx.x];
    __syncthreads();
    for (int64_t tile = begin; tile < end; tile += blockDim.x) {
        const int64_t p = tile + threadIdx.x;
        float score = 0.0f;
        int flag = 0;
        if (p < end) {
            score = z(p);
            flag = score > threshold ? 1 : 0;
        }
        int position = 0;
        int tile_total = 0;
        BlockScan(storage).ExclusiveSum(flag, position, tile_total);
        if (flag) {
            index[base + position] = p;
            scores[base + position] = score;
        }
        __syncthreads();
        if (threadIdx.x == 0) base += tile_total;
        __syncthreads();
    }
}

// p-values 1.0 - scipy.stats.norm.cdf(z) of the candidates (fdr_select.h):
// stored in `p` when given, and counted by bucket (leading bits,
// tnx_fdr::kBucketShift) when they are below fdr and `buckets` is given.
// Lanes of a warp with the same bucket add their count once. The p-values
// are recomputed by the later passes instead of being stored.
template <class Score>
__global__ void upper_tail_buckets_kernel(
    Score z, int64_t count, bool fused_exp, double fdr,
    double* __restrict__ p, unsigned long long* __restrict__ buckets) {
    const tnx_fdr::PortExp exp_fn{fused_exp};
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t start = static_cast<int64_t>(blockIdx.x) * blockDim.x; start < count; start += stride) {
        const int64_t i = start + threadIdx.x;
        bool counted = false;
        unsigned long long key = 0;
        if (i < count) {
            const double v = tnx_fdr::upper_tail_pvalue(z(i), exp_fn);
            if (p != nullptr) p[i] = v;
            counted = buckets != nullptr && v < fdr;
            key = static_cast<unsigned long long>(__double_as_longlong(v)) >> tnx_fdr::kBucketShift;
        }
        const unsigned active = __ballot_sync(0xffffffffu, counted);
        if (counted) {
            const unsigned peers = __match_any_sync(active, key);
            if (static_cast<int>(threadIdx.x & 31) == __ffs(peers) - 1) {
                atomicAdd(buckets + key, static_cast<unsigned long long>(__popc(peers)));
            }
        }
    }
}

// The p-value of candidate i: stored by upper_tail_buckets_kernel, or computed again from its z-score (a stored
// float32 z-score, or one computed from the pair values where they are).
template <class Score>
struct CandidatePValue {
    Score z;
    const double* stored;
    bool fused_exp;
    __device__ __forceinline__ double operator()(int64_t i) const {
        return stored != nullptr ? stored[i] : tnx_fdr::upper_tail_pvalue(z(i), tnx_fdr::PortExp{fused_exp});
    }
};

// The p-values below fdr whose bits lie in [lo, hi), in any order.
template <class PValue>
__global__ void gather_bucket_values_kernel(
    PValue pvalue, int64_t count, double fdr, unsigned long long lo,
    unsigned long long hi, double* __restrict__ out, unsigned long long* __restrict__ cursor) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const unsigned lane = threadIdx.x & 31;
    for (int64_t start = static_cast<int64_t>(blockIdx.x) * blockDim.x; start < count; start += stride) {
        const int64_t i = start + threadIdx.x;
        double v = 0.0;
        bool hit = false;
        if (i < count) {
            v = pvalue(i);
            const unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(v));
            hit = v < fdr && bits >= lo && bits < hi;
        }
        const unsigned take = __ballot_sync(0xffffffffu, hit);
        if (take == 0) continue;
        const int leader = __ffs(take) - 1;
        unsigned long long base = 0;
        if (static_cast<int>(lane) == leader) base = atomicAdd(cursor, static_cast<unsigned long long>(__popc(take)));
        base = __shfl_sync(0xffffffffu, base, leader);
        if (hit) out[base + __popc(take & ((1u << lane) - 1u))] = v;
    }
}

// The p-values below fdr whose bits lie in [lo, hi), counted by bucket (bits - lo) >> shift (the finer buckets of
// tnx_fdr::bh_search). Lanes of a warp with the same bucket add their count once.
template <class PValue>
__global__ void window_buckets_kernel(
    PValue pvalue, int64_t count, double fdr, unsigned long long lo, unsigned long long hi, int shift,
    unsigned long long* __restrict__ buckets) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t start = static_cast<int64_t>(blockIdx.x) * blockDim.x; start < count; start += stride) {
        const int64_t i = start + threadIdx.x;
        bool counted = false;
        unsigned long long key = 0;
        if (i < count) {
            const double v = pvalue(i);
            const unsigned long long bits = static_cast<unsigned long long>(__double_as_longlong(v));
            counted = v < fdr && bits >= lo && bits < hi;
            key = (bits - lo) >> shift;
        }
        const unsigned active = __ballot_sync(0xffffffffu, counted);
        if (counted) {
            const unsigned peers = __match_any_sync(active, key);
            if (static_cast<int>(threadIdx.x & 31) == __ffs(peers) - 1) {
                atomicAdd(buckets + key, static_cast<unsigned long long>(__popc(peers)));
            }
        }
    }
}

// Candidates with p <= cutoff, counted for each chunk of consecutive candidates.
template <class PValue>
__global__ void count_at_most_kernel(
    PValue pvalue, int64_t count, int64_t chunk, double cutoff, int64_t* __restrict__ chunk_counts) {
    using BlockReduce = cub::BlockReduce<int64_t, kBlock>;
    __shared__ typename BlockReduce::TempStorage storage;
    const int64_t begin = static_cast<int64_t>(blockIdx.x) * chunk;
    const int64_t end = begin + chunk < count ? begin + chunk : count;
    int64_t local = 0;
    for (int64_t i = begin + threadIdx.x; i < end; i += blockDim.x) {
        local += pvalue(i) <= cutoff ? 1 : 0;
    }
    const int64_t total = BlockReduce(storage).Sum(local);
    if (threadIdx.x == 0) chunk_counts[blockIdx.x] = total;
}

// The ids (positions without ids) of the candidates with p <= cutoff, in candidate order.
template <class PValue>
__global__ void select_at_most_kernel(
    PValue pvalue, const int64_t* __restrict__ ids, int64_t count, int64_t chunk,
    double cutoff, const int64_t* __restrict__ chunk_offsets, int64_t* __restrict__ out, int64_t first_chunk = 0,
    int64_t out_base = 0) {
    using BlockScan = cub::BlockScan<int, kBlock>;
    __shared__ typename BlockScan::TempStorage storage;
    __shared__ int64_t base;
    // the chunks first_chunk, first_chunk + 1, ... (one block each), written from out_base of the output
    const int64_t chunk_index = first_chunk + static_cast<int64_t>(blockIdx.x);
    const int64_t begin = chunk_index * chunk;
    const int64_t end = begin + chunk < count ? begin + chunk : count;
    if (threadIdx.x == 0) base = chunk_offsets[chunk_index] - out_base;
    __syncthreads();
    for (int64_t tile = begin; tile < end; tile += blockDim.x) {
        const int64_t i = tile + threadIdx.x;
        const int flag = (i < end && pvalue(i) <= cutoff) ? 1 : 0;
        int position = 0;
        int tile_total = 0;
        BlockScan(storage).ExclusiveSum(flag, position, tile_total);
        if (flag) out[base + position] = ids != nullptr ? ids[i] : i;
        __syncthreads();
        if (threadIdx.x == 0) base += tile_total;
        __syncthreads();
    }
}

__global__ void workflow_sum_tasks(int64_t count, int depth, int64_t* offsets, int32_t* sizes) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= (1u << depth)) return;
    int64_t offset = 0;
    for (int level = depth - 1; level >= 0; --level) {
        int64_t left = count / 2;
        left -= left % 8;
        if (index & (1u << level)) {
            offset += left;
            count -= left;
        } else {
            count = left;
        }
    }
    offsets[index] = offset;
    sizes[index] = static_cast<int32_t>(count);
}

__global__ void workflow_sum_level(const float* input, float* output, int64_t count) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) output[i] = __fadd_rn(input[2 * i], input[2 * i + 1]);
}

__global__ void workflow_moment(const float* sum, int64_t count, bool variance, float* output) {
    const float value = __double2float_rn(static_cast<double>(__fadd_rn(0.0f, *sum)) / count);
    *output = variance ? __fsqrt_rn(value) : value;
}

__global__ void workflow_pair_pvalues(PairValues pairs, int64_t count, const float* mean, const float* scale,
                                      bool fused_exp, double* output) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const PairZScore z{pairs, *mean, *scale};
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        output[i] = z.scale > 0.0f ? tnx_fdr::upper_tail_pvalue(z(i), tnx_fdr::PortExp{fused_exp}) : 1.0;
    }
}

__global__ void workflow_shift_rows(const double* input, int64_t row_stride, int64_t rows,
                                    int64_t length, uint64_t seed, int64_t segment,
                                    bool circular, double* output) {
    const int64_t row = blockIdx.x;
    __shared__ int64_t offset;
    const int64_t period = circular ? length : 2 * length;
    if (threadIdx.x == 0) {
        int64_t lo = max(int64_t{1}, static_cast<int64_t>(ceil(0.1 * length)));
        int64_t upper = min(period - 1, static_cast<int64_t>(floor((circular ? 0.9 : 1.9) * length)));
        if (upper < lo && circular) {
            lo = 1;
            upper = max(int64_t{1}, length - 1);
        }
        const int64_t span = max(int64_t{1}, upper - lo + 1);
        offset = lo + tenex_philox::stream_output(seed, static_cast<uint64_t>(segment) * rows + row, 0) %
            static_cast<uint64_t>(span);
    }
    __syncthreads();
    for (int64_t column = threadIdx.x; column < length; column += blockDim.x) {
        const auto position = (column + offset) % period;
        output[row * length + column] = input[row * row_stride +
            (position < length ? position : period - 1 - position)];
    }
}

}  // namespace

void workflow_shift_segment(const double* input, int64_t row_stride, int64_t rows,
                            int64_t length, uint64_t seed, int64_t segment, bool circular,
                            double* output, void* stream) {
    workflow_shift_rows<<<static_cast<unsigned>(rows), kBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        input, row_stride, rows, length, seed, segment, circular, output);
    TENEX_CUDA_CHECK(cudaGetLastError());
}

void workflow_pvalues(const float* matrix, int64_t n, const int64_t* sources, int64_t rows,
                      bool fused_exp, double* output, void* stream_arg) {
    const int64_t count = rows * (n - 1);
    if (count == 0) return;
    const auto stream = static_cast<cudaStream_t>(stream_arg);
    const PairValues pairs{matrix, sources, n};
    int depth = 0;
    for (int64_t bound = count; bound > kPairwiseTask; bound = (bound + 15) / 2) ++depth;
    if (depth >= 30) throw std::invalid_argument("too many pairs for the CUDA FDR reduction");
    const int tasks = 1 << depth;
    DeviceBuffer<int64_t> offsets(tasks);
    DeviceBuffer<int32_t> sizes(tasks);
    DeviceBuffer<float> first(tasks), second(tasks > 1 ? tasks / 2 : 0), moments(2);
    workflow_sum_tasks<<<(tasks + kBlock - 1) / kBlock, kBlock, 0, stream>>>(count, depth, offsets.get(), sizes.get());
    for (int variance = 0; variance < 2; ++variance) {
        pairwise_task_kernel<<<tasks, kPairwiseThreads, 0, stream>>>(
            pairs, offsets.get(), sizes.get(), first.get(), variance != 0, 0.0f,
            variance ? moments.get() : nullptr);
        float* input = first.get();
        float* reduced = second.get();
        for (int width = tasks / 2; width > 0; width /= 2) {
            workflow_sum_level<<<(width + kBlock - 1) / kBlock, kBlock, 0, stream>>>(input, reduced, width);
            std::swap(input, reduced);
        }
        workflow_moment<<<1, 1, 0, stream>>>(input, count, variance != 0, moments.get() + variance);
    }
    workflow_pair_pvalues<<<launch_grid(count), kBlock, 0, stream>>>(
        pairs, count, moments.get(), moments.get() + 1, fused_exp, output);
    TENEX_CUDA_CHECK(cudaGetLastError());
    // DeviceBuffer owns cudaMalloc storage. Finish the queued work before freeing it.
    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
}

float numpy_pairwise_sum(
    const float* values,
    int64_t count,
    bool squared_deviation,
    float center,
    int device,
    void* upstream_stream) {
    return pairwise_sum(ContiguousValues{values}, count, squared_deviation, center, device,
                        upstream_stream);
}

float numpy_pairwise_sum_pairs(
    const float* matrix,
    int64_t n,
    const int64_t* sources,
    int64_t rows,
    bool squared_deviation,
    float center,
    int device,
    void* upstream_stream) {
    if (n < 1 || rows < 0) throw std::invalid_argument("invalid pair layout");
    return pairwise_sum(PairValues{matrix, sources, n}, rows * (n - 1), squared_deviation, center,
                        device, upstream_stream);
}

namespace {

void check_target_major(int64_t count, int64_t n) {
    if (n < 2 || count != n * (n - 1)) {
        throw std::invalid_argument("target-major pair values of n variables are n (n - 1) values");
    }
}

}  // namespace

float numpy_pairwise_sum_target_major(
    const float* values,
    int64_t n,
    bool squared_deviation,
    float center,
    int device,
    void* upstream_stream) {
    check_target_major(n * (n - 1), n);
    return pairwise_sum(TargetMajorValues{values, n}, n * (n - 1), squared_deviation, center, device,
                        upstream_stream);
}

namespace {

// The elements of `count` whose z-score exceeds `threshold`: their indices (int64) in ascending order and their
// z-scores (float32), in result-owned device memory.
template <class Score>
PairCandidates candidates_above(Score z, int64_t count, float threshold, int device, void* upstream_stream,
                                int64_t limit = -1, bool planned = false) {
    PairCandidates result;
    if (count == 0) return result;
    TENEX_CUDA_CHECK(cudaSetDevice(device));
    StreamGuard stream_guard;
    const cudaStream_t stream = stream_guard.get();
    wait_for_upstream(upstream_stream, stream);
    // Chunks of at least 64 tiles; at most 2^20 of them.
    int64_t chunk = static_cast<int64_t>(kBlock) * 64;
    while ((count + chunk - 1) / chunk > (int64_t{1} << 20)) chunk *= 2;
    const int64_t n_chunks = (count + chunk - 1) / chunk;
    DeviceBuffer<int64_t> chunk_counts(static_cast<size_t>(n_chunks));
    count_above_kernel<<<static_cast<unsigned int>(n_chunks), kBlock, 0, stream>>>(
        z, count, chunk, threshold, chunk_counts.get());
    TENEX_CUDA_CHECK(cudaGetLastError());
    std::vector<int64_t> offsets(static_cast<size_t>(n_chunks));
    TENEX_CUDA_CHECK(cudaMemcpyAsync(
        offsets.data(), chunk_counts.get(), offsets.size() * sizeof(int64_t),
        cudaMemcpyDeviceToHost, stream));
    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    int64_t total = 0;
    for (int64_t& value : offsets) {
        const int64_t c = value;
        value = total;
        total += c;
    }
    result.count = total;
    if (total == 0) return result;
    if (limit >= 0 && total > limit) {
        result.exceeded = true;
        return result;
    }
    if (planned) {
        // the candidates (index and z-score) and the ids that their selection keeps (at most one for each) in the
        // device memory that is plannable now; else none are made (the caller selects with every z-score computed
        // in place, the same pairs)
        const std::vector<size_t> sizes{static_cast<size_t>(total) * sizeof(int64_t),
                                        static_cast<size_t>(total) * sizeof(float),
                                        static_cast<size_t>(total) * sizeof(int64_t)};
        if (allocated_bytes(sizes) > plannable_for(sizes)) {
            result.exceeded = true;
            return result;
        }
    }
    TENEX_CUDA_CHECK(cudaMemcpyAsync(
        chunk_counts.get(), offsets.data(), offsets.size() * sizeof(int64_t),
        cudaMemcpyHostToDevice, stream));
    DeviceBuffer<int64_t> index(static_cast<size_t>(total));
    DeviceBuffer<float> scores(static_cast<size_t>(total));
    select_above_kernel<<<static_cast<unsigned int>(n_chunks), kBlock, 0, stream>>>(
        z, count, chunk, threshold, chunk_counts.get(), index.get(), scores.get());
    TENEX_CUDA_CHECK(cudaGetLastError());
    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    result.index = index.share(device);
    result.z = scores.share(device);
    return result;
}

}  // namespace

PairCandidates pair_candidates(
    const float* matrix,
    int64_t n,
    const int64_t* sources,
    int64_t rows,
    float mean,
    float scale,
    float threshold,
    int device,
    void* upstream_stream,
    int64_t limit,
    bool planned) {
    if (n < 1 || rows < 0) throw std::invalid_argument("invalid pair layout");
    return candidates_above(PairZScore{PairValues{matrix, sources, n}, mean, scale}, rows * (n - 1), threshold,
                            device, upstream_stream, limit, planned);
}

PairCandidates pair_candidates_float64(
    const float* matrix,
    int64_t n,
    const int64_t* sources,
    int64_t rows,
    double pivot,
    double center,
    double scale,
    float threshold,
    int device,
    void* upstream_stream,
    int64_t limit,
    bool planned) {
    if (n < 1 || rows < 0) throw std::invalid_argument("invalid pair layout");
    return candidates_above(Float64ZScore<PairValues>{PairValues{matrix, sources, n}, pivot, center, scale},
                            rows * (n - 1), threshold, device, upstream_stream, limit, planned);
}

std::vector<double> numpy_float64_block_sums(
    const float* values,
    int64_t count,
    int64_t block,
    double pivot,
    double center,
    bool squared_deviation,
    int device,
    void* upstream_stream) {
    return float64_block_sums(ContiguousValues{values}, count, block, pivot, center, squared_deviation, device,
                              upstream_stream);
}

std::vector<double> numpy_float64_block_sums_pairs(
    const float* matrix,
    int64_t n,
    const int64_t* sources,
    int64_t rows,
    int64_t block,
    double pivot,
    double center,
    bool squared_deviation,
    int device,
    void* upstream_stream) {
    if (n < 1 || rows < 0) throw std::invalid_argument("invalid pair layout");
    return float64_block_sums(PairValues{matrix, sources, n}, rows * (n - 1), block, pivot, center,
                              squared_deviation, device, upstream_stream);
}

std::vector<double> numpy_float64_block_sums_target_major(
    const float* values,
    int64_t n,
    int64_t block,
    double pivot,
    double center,
    bool squared_deviation,
    int device,
    void* upstream_stream) {
    check_target_major(n * (n - 1), n);
    return float64_block_sums(TargetMajorValues{values, n}, n * (n - 1), block, pivot, center, squared_deviation,
                              device, upstream_stream);
}

void float64_zscores(
    float* values,
    int64_t count,
    double pivot,
    double center,
    double scale,
    int device,
    void* upstream_stream) {
    if (count < 0) throw std::invalid_argument("count must not be negative");
    if (count == 0) return;
    TENEX_CUDA_CHECK(cudaSetDevice(device));
    StreamGuard stream_guard;
    const cudaStream_t stream = stream_guard.get();
    wait_for_upstream(upstream_stream, stream);
    float64_zscores_kernel<<<launch_grid(count), kBlock, 0, stream>>>(values, count, pivot, center, scale);
    TENEX_CUDA_CHECK(cudaGetLastError());
    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
}

int host_exp_variant() {
    // exp(-0x1.1211c9f0a2641p+1) is 0x1.e15a0c618187dp-4 in the build of the
    // exp of the GNU C library with fused multiply-adds and
    // 0x1.e15a0c618187ep-4 in the build without; the input is volatile so
    // that the compiler does not evaluate the call.
    volatile double x = -0x1.1211c9f0a2641p+1;
    const uint64_t bits = tnx_fdr::double_bits(std::exp(static_cast<double>(x)));
    if (bits == 0x3fbe15a0c618187dULL) return 1;
    if (bits == 0x3fbe15a0c618187eULL) return 0;
    return -1;
}

void upper_tail_pvalues(
    const float* z,
    int64_t count,
    bool fused_exp,
    double* out,
    int device,
    void* upstream_stream) {
    if (count <= 0) return;
    TENEX_CUDA_CHECK(cudaSetDevice(device));
    StreamGuard stream_guard;
    const cudaStream_t stream = stream_guard.get();
    wait_for_upstream(upstream_stream, stream);
    upper_tail_buckets_kernel<<<launch_grid(count), kBlock, 0, stream>>>(
        ContiguousValues{z}, count, fused_exp, 0.0, out, nullptr);
    TENEX_CUDA_CHECK(cudaGetLastError());
    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
}

namespace {

// bh_select of the z-scores z(i) of `count` candidates. With `store`, the p-values are kept for the later passes
// when they fit the device memory that is plannable then, else (and without `store`) computed again from the
// z-scores (the same values).
template <class Score>
BhSelection bh_select_scores(
    Score z,
    const int64_t* ids,
    int64_t count,
    int64_t m,
    double fdr,
    bool fused_exp,
    bool store,
    int device,
    void* upstream_stream,
    int64_t gather_limit) {
    BhSelection result;
    if (count <= 0 || m <= 0 || !(fdr > 0.0)) return result;
    TENEX_CUDA_CHECK(cudaSetDevice(device));
    StreamGuard stream_guard;
    const cudaStream_t stream = stream_guard.get();
    wait_for_upstream(upstream_stream, stream);
    const int64_t n_buckets = tnx_fdr::bh_bucket_count(fdr);
    std::vector<uint64_t> counts(static_cast<size_t>(n_buckets));
    // The p-values are stored (8 bytes each, else recomputed from z with the same bits) when they fit beside the
    // allocations of the selection that follow: the buckets, the chunk counts of the selection (8 bytes for each
    // chunk of at least 64 tiles), one gathered p-value, and the selected ids (at most 8 bytes for each value).
    DeviceBuffer<double> stored;
    const std::vector<size_t> store_sizes{
        static_cast<size_t>(count) * sizeof(double), static_cast<size_t>(n_buckets) * sizeof(unsigned long long),
        static_cast<size_t>(count / (static_cast<int64_t>(kBlock) * 64) + 1) * sizeof(int64_t), sizeof(double),
        sizeof(unsigned long long), static_cast<size_t>(count) * sizeof(int64_t)};
    if (store && allocated_bytes(store_sizes) <= plannable_for(store_sizes)) {
        stored.reset(static_cast<size_t>(count));
    }
    const CandidatePValue<Score> pvalue{z, stored.get(), fused_exp};
    {
        DeviceBuffer<unsigned long long> buckets(static_cast<size_t>(n_buckets));
        TENEX_CUDA_CHECK(cudaMemsetAsync(buckets.get(), 0, buckets.size() * sizeof(unsigned long long), stream));
        upper_tail_buckets_kernel<<<launch_grid(count), kBlock, 0, stream>>>(
            z, count, fused_exp, fdr, stored.get(), buckets.get());
        TENEX_CUDA_CHECK(cudaGetLastError());
        TENEX_CUDA_CHECK(cudaMemcpyAsync(counts.data(), buckets.get(), counts.size() * sizeof(uint64_t),
                                         cudaMemcpyDeviceToHost, stream));
        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    for (const uint64_t c : counts) result.below_fdr += static_cast<int64_t>(c);
    // the finer counts and the gathered p-values of the search (tnx_fdr::bh_search: at most gather_limit p-values
    // in device and host memory at a time)
    auto histogram = [&](uint64_t lo, uint64_t hi, int shift, std::vector<uint64_t>& out) {
        out.assign(static_cast<size_t>(((hi - lo - 1) >> shift) + 1), 0);
        DeviceBuffer<unsigned long long> buckets(out.size());
        TENEX_CUDA_CHECK(cudaMemsetAsync(buckets.get(), 0, buckets.size() * sizeof(unsigned long long), stream));
        window_buckets_kernel<<<launch_grid(count), kBlock, 0, stream>>>(
            pvalue, count, fdr, static_cast<unsigned long long>(lo), static_cast<unsigned long long>(hi), shift,
            buckets.get());
        TENEX_CUDA_CHECK(cudaGetLastError());
        TENEX_CUDA_CHECK(cudaMemcpyAsync(out.data(), buckets.get(), out.size() * sizeof(uint64_t),
                                         cudaMemcpyDeviceToHost, stream));
        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    };
    auto gather = [&](uint64_t lo, uint64_t hi, int64_t expected, std::vector<double>& values) {
        values.assign(static_cast<size_t>(expected), 0.0);
        if (expected == 0) return;
        DeviceBuffer<double> gathered(static_cast<size_t>(expected));
        DeviceBuffer<unsigned long long> cursor(1);
        TENEX_CUDA_CHECK(cudaMemsetAsync(cursor.get(), 0, sizeof(unsigned long long), stream));
        gather_bucket_values_kernel<<<launch_grid(count), kBlock, 0, stream>>>(
            pvalue, count, fdr, static_cast<unsigned long long>(lo), static_cast<unsigned long long>(hi),
            gathered.get(), cursor.get());
        TENEX_CUDA_CHECK(cudaGetLastError());
        unsigned long long found = 0;
        TENEX_CUDA_CHECK(cudaMemcpyAsync(&found, cursor.get(), sizeof(found), cudaMemcpyDeviceToHost, stream));
        TENEX_CUDA_CHECK(cudaMemcpyAsync(values.data(), gathered.get(), values.size() * sizeof(double),
                                         cudaMemcpyDeviceToHost, stream));
        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (found != static_cast<unsigned long long>(expected)) {
            throw std::logic_error("bh_select: the gathered p-values differ from their count");
        }
    };
    result.stored = stored.get() != nullptr;
    // Without a given limit, the search gathers as many p-values at a time as the device memory that is plannable
    // now (a device copy) and the available host memory (a host copy) hold, all the p-values below fdr in one
    // gather when they fit. The cutoff does not depend on the limit.
    if (gather_limit <= 0) {
        // (on the device the gathered p-values and the cursor)
        const int64_t below = std::max<int64_t>(result.below_fdr, 1);
        const auto gather_sizes = [](int64_t values) {
            return std::vector<size_t>{static_cast<size_t>(values) * sizeof(double), sizeof(unsigned long long)};
        };
        gather_limit = fitting_items(below, std::numeric_limits<int64_t>::max(), plannable_for(gather_sizes(below)),
                                     gather_sizes);
        const int64_t host_room = available_host_bytes();      // -1 when unknown
        if (host_room >= 0) {
            gather_limit = std::min(gather_limit, planned_items(below, sizeof(double), static_cast<size_t>(host_room),
                                                                std::numeric_limits<int64_t>::max()));
        }
    }
    // The finer counts of a bucket that holds more p-values than a gather (histogram): 2^refine_bits counts of 8
    // bytes, as many bits as the device memory that is plannable now holds (at most kRefineBits, at least one), so
    // that the least unit of the selection is its first counts; the cutoff does not depend on the bits. The
    // test hook fdr_refine_bits bounds them.
    int refine_bits = tnx_fdr::kRefineBits;
    {
        const auto refine_sizes = [](int bits) {
            return std::vector<size_t>{(size_t{1} << bits) * sizeof(unsigned long long)};
        };
        const size_t refine_room = plannable_for(refine_sizes(refine_bits));
        while (refine_bits > 1 && allocated_bytes(refine_sizes(refine_bits)) > refine_room) --refine_bits;
        const char* bound = tenex_hooks::get("fdr_refine_bits");
        if (bound != nullptr && bound[0] != '\0') refine_bits = std::max(1, std::min(refine_bits, std::atoi(bound)));
    }
    double cutoff = 0.0;
    int64_t rank = 0;
    if (!tnx_fdr::bh_search(histogram, gather, counts, m, fdr, gather_limit, cutoff, rank, result.sorted,
                            result.largest_sort, refine_bits)) {
        return result;
    }
    result.cutoff = cutoff;
    result.rank = rank;
    int64_t chunk = static_cast<int64_t>(kBlock) * 64;
    while ((count + chunk - 1) / chunk > (int64_t{1} << 20)) chunk *= 2;
    const int64_t n_chunks = (count + chunk - 1) / chunk;
    DeviceBuffer<int64_t> chunk_counts(static_cast<size_t>(n_chunks));
    count_at_most_kernel<<<static_cast<unsigned int>(n_chunks), kBlock, 0, stream>>>(
        pvalue, count, chunk, cutoff, chunk_counts.get());
    TENEX_CUDA_CHECK(cudaGetLastError());
    std::vector<int64_t> offsets(static_cast<size_t>(n_chunks));
    TENEX_CUDA_CHECK(cudaMemcpyAsync(offsets.data(), chunk_counts.get(), offsets.size() * sizeof(int64_t),
                                     cudaMemcpyDeviceToHost, stream));
    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    int64_t total = 0;
    for (int64_t& value : offsets) {
        const int64_t c = value;
        value = total;
        total += c;
    }
    result.count = total;
    if (total == 0) return result;
    TENEX_CUDA_CHECK(cudaMemcpyAsync(chunk_counts.get(), offsets.data(), offsets.size() * sizeof(int64_t),
                                     cudaMemcpyHostToDevice, stream));
    // The selected ids stay on the device when they fit the device memory that is plannable now; else they go to
    // the host (host_ids) in groups of whole chunks, each group written to a device buffer of what fits.
    const auto id_sizes = [](int64_t ids) { return std::vector<size_t>{static_cast<size_t>(ids) * sizeof(int64_t)}; };
    const size_t room = plannable_for(id_sizes(total));
    last_network_plan.selection_groups = 0;
    if (allocated_bytes(id_sizes(total)) <= room) {
        DeviceBuffer<int64_t> selected(static_cast<size_t>(total));
        select_at_most_kernel<<<static_cast<unsigned int>(n_chunks), kBlock, 0, stream>>>(
            pvalue, ids, count, chunk, cutoff, chunk_counts.get(), selected.get());
        TENEX_CUDA_CHECK(cudaGetLastError());
        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
        result.ids = selected.share(device);
        return result;
    }
    auto chunk_end = [&](int64_t c) { return c + 1 < n_chunks ? offsets[static_cast<size_t>(c + 1)] : total; };
    int64_t largest = 0;
    for (int64_t c = 0; c < n_chunks; ++c) {
        largest = std::max<int64_t>(largest, chunk_end(c) - offsets[static_cast<size_t>(c)]);
    }
    // a chunk is the unit of a group (at most `chunk` ids)
    const int64_t capacity = std::max<int64_t>(
        largest, fitting_items(total, std::numeric_limits<int64_t>::max(), room, id_sizes));
    result.on_host = true;
    result.host_ids.resize(static_cast<size_t>(total));
    DeviceBuffer<int64_t> staging(static_cast<size_t>(capacity));
    for (int64_t first = 0; first < n_chunks;) {
        const int64_t base = offsets[static_cast<size_t>(first)];
        int64_t last = first;
        while (last < n_chunks && chunk_end(last) - base <= capacity) ++last;
        const int64_t stop = chunk_end(last - 1);
        select_at_most_kernel<<<static_cast<unsigned int>(last - first), kBlock, 0, stream>>>(
            pvalue, ids, count, chunk, cutoff, chunk_counts.get(), staging.get(), first, base);
        TENEX_CUDA_CHECK(cudaGetLastError());
        TENEX_CUDA_CHECK(cudaMemcpyAsync(result.host_ids.data() + base, staging.get(),
                                         static_cast<size_t>(stop - base) * sizeof(int64_t), cudaMemcpyDeviceToHost,
                                         stream));
        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
        ++last_network_plan.selection_groups;
        first = last;
    }
    return result;
}

}  // namespace

BhSelection bh_select(
    const float* z,
    const int64_t* ids,
    int64_t count,
    int64_t m,
    double fdr,
    bool fused_exp,
    int device,
    void* upstream_stream,
    int64_t gather_limit) {
    return bh_select_scores(ContiguousValues{z}, ids, count, m, fdr, fused_exp, true, device, upstream_stream,
                            gather_limit);
}

BhSelection bh_select_pairs(
    const float* matrix,
    int64_t n,
    const int64_t* sources,
    int64_t rows,
    const ZScoreMoments& moments,
    double fdr,
    bool fused_exp,
    int device,
    void* upstream_stream,
    int64_t gather_limit) {
    if (n < 1 || rows < 0) throw std::invalid_argument("invalid pair layout");
    const int64_t count = rows * (n - 1);
    const PairValues values{matrix, sources, n};
    if (moments.float64) {
        return bh_select_scores(Float64ZScore<PairValues>{values, moments.pivot, moments.center, moments.scale},
                                nullptr, count, count, fdr, fused_exp, false, device, upstream_stream, gather_limit);
    }
    return bh_select_scores(PairZScore{values, static_cast<float>(moments.center), static_cast<float>(moments.scale)},
                            nullptr, count, count, fdr, fused_exp, false, device, upstream_stream, gather_limit);
}

BhSelection bh_select_values(
    const float* values,
    int64_t count,
    const ZScoreMoments& moments,
    double fdr,
    bool fused_exp,
    int device,
    void* upstream_stream,
    int64_t gather_limit,
    int64_t target_major) {
    if (count < 0) throw std::invalid_argument("count must not be negative");
    if (target_major > 0) {
        check_target_major(count, target_major);
        const TargetMajorValues load{values, target_major};
        if (moments.float64) {
            return bh_select_scores(
                Float64ZScore<TargetMajorValues>{load, moments.pivot, moments.center, moments.scale},
                nullptr, count, count, fdr, fused_exp, false, device, upstream_stream, gather_limit);
        }
        return bh_select_scores(
            TargetMajorZScore{load, static_cast<float>(moments.center), static_cast<float>(moments.scale)},
            nullptr, count, count, fdr, fused_exp, false, device, upstream_stream, gather_limit);
    }
    if (moments.float64) {
        return bh_select_scores(
            Float64ZScore<ContiguousValues>{ContiguousValues{values}, moments.pivot, moments.center, moments.scale},
            nullptr, count, count, fdr, fused_exp, false, device, upstream_stream, gather_limit);
    }
    return bh_select_scores(
        ValueZScore{ContiguousValues{values}, static_cast<float>(moments.center), static_cast<float>(moments.scale)},
        nullptr, count, count, fdr, fused_exp, false, device, upstream_stream, gather_limit);
}

PairCandidates value_candidates(
    const float* values,
    int64_t count,
    const ZScoreMoments& moments,
    float threshold,
    int device,
    void* upstream_stream,
    int64_t limit,
    bool planned,
    int64_t target_major) {
    if (count < 0) throw std::invalid_argument("count must not be negative");
    if (target_major > 0) {
        check_target_major(count, target_major);
        const TargetMajorValues load{values, target_major};
        if (moments.float64) {
            return candidates_above(
                Float64ZScore<TargetMajorValues>{load, moments.pivot, moments.center, moments.scale},
                count, threshold, device, upstream_stream, limit, planned);
        }
        return candidates_above(
            TargetMajorZScore{load, static_cast<float>(moments.center), static_cast<float>(moments.scale)},
            count, threshold, device, upstream_stream, limit, planned);
    }
    if (moments.float64) {
        return candidates_above(
            Float64ZScore<ContiguousValues>{ContiguousValues{values}, moments.pivot, moments.center, moments.scale},
            count, threshold, device, upstream_stream, limit, planned);
    }
    return candidates_above(
        ValueZScore{ContiguousValues{values}, static_cast<float>(moments.center), static_cast<float>(moments.scale)},
        count, threshold, device, upstream_stream, limit, planned);
}

int64_t order_cells(
    const TrajectoryInput& trajectory,
    int64_t n_cells,
    int32_t* order,
    int device,
    void* upstream_stream) {
    if (order == nullptr) throw std::invalid_argument("order is null");
    if (trajectory.pseudotime == nullptr) {
        throw std::invalid_argument("the pseudotime is null");
    }
    check_trajectory_input(trajectory);
    TENEX_CUDA_CHECK(cudaSetDevice(device));
    StreamGuard stream_guard;
    const cudaStream_t stream = stream_guard.get();
    wait_for_upstream(upstream_stream, stream);
    const int64_t selected = select_and_order_cells(trajectory, n_cells, order, stream);
    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    return selected;
}

namespace {

void check_device_bins(const DeviceBins& bins, int n_vars, const Options& options) {
    if (bins.bins == nullptr || bins.n_per_var == nullptr) {
        throw std::invalid_argument("the bins and the bin counts are required");
    }
    if (options.coarsening || options.bin_max_fix > 0) {
        throw std::invalid_argument("the final bins are not coarsened again");
    }
    if (n_vars < 2 || bins.n_time <= options.tau || bins.n_components < 1) {
        throw std::invalid_argument("invalid bin dimensions or tau");
    }
}

// run_pipeline_bins on bins and bin counts that the stages of this pipeline wrote and synchronized (nothing queued
// on another stream writes them).
Result run_pipeline_complete_bins(const DeviceBins& bins, int n_vars, const Options& options) {
    check_device_bins(bins, n_vars, options);
    TENEX_CUDA_CHECK(cudaSetDevice(options.device));
    InputRows source;
    return run_pipeline_from(source, n_vars, bins.n_time, options, nullptr, &bins);
}

}  // namespace

Result run_pipeline_bins(
    const DeviceBins& bins,
    int n_vars,
    void* upstream_stream,
    const Options& options) {
    check_device_bins(bins, n_vars, options);
    TENEX_CUDA_CHECK(cudaSetDevice(options.device));
    // The bins and the bin counts are written by work queued on the caller's stream, null being the legacy default
    // stream (the default stream of PyTorch): the pipeline reads them on its own non-blocking streams, which do not
    // wait for that stream by themselves.
    TENEX_CUDA_CHECK(cudaStreamSynchronize(upstream_handle(upstream_stream)));
    return run_pipeline_complete_bins(bins, n_vars, options);
}

namespace {

// Host input rows: a dense row-major matrix or compressed sparse rows.
struct HostInput {
    const float* dense = nullptr;
    HostCsr csr;
    // Dense rows of selected cells or strided values (see InputRows; run_pipeline_ordered).
    const int32_t* order = nullptr;
    int64_t gene_stride = 0;
    int64_t cell_stride = 0;

    // The rows from first_gene on.
    HostInput block(int first_gene, int64_t n_time) const {
        HostInput rows = *this;
        if (dense != nullptr) rows.dense = dense + static_cast<int64_t>(first_gene) * (gene_stride != 0 ? gene_stride : n_time);
        else rows.csr.indptr = csr.indptr + first_gene;
        return rows;
    }
    // Bytes transferred for n_vars rows.
    size_t bytes(int n_vars, int64_t n_time) const {
        if (dense != nullptr) return static_cast<size_t>(std::max(n_vars, 0)) * static_cast<size_t>(n_time) * sizeof(float);
        const int64_t nonzeros = csr.indptr[n_vars] - csr.indptr[0];
        return static_cast<size_t>(std::max<int64_t>(nonzeros, 0)) * (sizeof(int32_t) + sizeof(float));
    }
};

// The largest raw span (bins) of a gene that the discretizer of `options` gives for n_time cells and `samples` samples
// of a gene. A value lies at most sqrt(n - 1) population standard deviations from the mean, so a gene spans at most
// 2 sqrt(n - 1) deviations; the raw span of every method follows from that or from its bin count. (binning_bytes and
// the chunk of the chunked FSBW-L discretizer count the mapping rows of a gene with it.)
// The bins of the formula discretizers for n_time cells: num_bins when given, else one more than the deviations that a
// gene spans at most (binning_span_bound).
double binning_formula_bins(const Options& options, int64_t n_time) {
    const double deviations = 2.0 * std::sqrt(static_cast<double>(std::max<int64_t>(n_time, 1))) + 1.0;
    return options.num_bins > 0 ? options.num_bins : std::ceil(deviations) + 1.0;
}

double binning_span_bound(const Options& options, int64_t n_time, size_t samples) {
    const int64_t n = std::max<int64_t>(n_time, 1);
    const double deviations = 2.0 * std::sqrt(static_cast<double>(n)) + 1.0;
    const double kp = std::fabs(static_cast<double>(options.kp));
    const int mode = options.binning_mode;
    const bool binary = options.binarization_mode >= 0;
    const double formula_bins = binning_formula_bins(options, n_time);
    double span = 2.0;
    if (binary || mode == kMedian || mode == kQuantile) span = 2.0;
    else if (mode == kFsbwL) span = deviations + kp + 2.0;
    else if (mode == kFsbw) span = kp > 0.0 ? deviations / kp + 2.0 : static_cast<double>(samples);
    else if (mode == kFsbwR || mode == kFsbwB) span = deviations + 2.0 * kp + 3.0;
    else if (mode == kFsbwT) span = 31.0 * (deviations + kp + 2.0) + 1.0;
    else if (mode == kFsbwI) span = static_cast<double>(samples);
    else if (mode == kFsbn || mode == kLog) span = formula_bins + 1.0;
    else span = formula_bins;
    return std::max(2.0, std::min(span, 4294967295.0 / sizeof(int32_t)));
}

// The allocations that the binning of every discretizer makes before its input: the cell order of a device input
// (`cell_order`: when the call allocates it, a trajectory without an order buffer of the caller), the sources and the
// value flags; and after the input the arrays of every gene (means, deviations, minima, maxima, widths, formula bins,
// raw spans).
std::vector<size_t> binning_head_sizes(const Options& options, int64_t n_time, bool cell_order) {
    std::vector<size_t> sizes;
    if (cell_order) sizes.push_back(static_cast<size_t>(std::max<int64_t>(n_time, 1)) * sizeof(int32_t));
    sizes.push_back(options.sources.size() * sizeof(int32_t));
    sizes.push_back(sizeof(int));
    return sizes;
}

std::vector<size_t> binning_gene_sizes(int64_t genes) {
    return std::vector<size_t>(7, static_cast<size_t>(std::max<int64_t>(genes, 1)) * sizeof(int32_t));
}

// The allocations of the FSBW-L binning of `genes` genes in the order of run_pipeline_from: binning_head_sizes, the
// input (`input`: the compressed rows, or with `whole_rows` one copy of the dense rows), binning_gene_sizes, the rows
// of a chunk of `chunk_genes` genes (0: no chunks), the dense counts, the 8-bit dense bins (`row_length` samples of a
// gene) and the mapping rows of a group of `mapping_genes` genes (a flag for each raw bin of binning_span_bound).
std::vector<size_t> fsbw_l_binning_sizes(const Options& options, int64_t genes, int64_t n_time, int64_t row_length,
                                         int64_t chunk_genes, int64_t mapping_genes, bool cell_order,
                                         bool whole_rows, const std::vector<size_t>& input = std::vector<size_t>()) {
    const size_t g = static_cast<size_t>(std::max<int64_t>(genes, 1));
    const size_t n = static_cast<size_t>(std::max<int64_t>(n_time, 1));
    const size_t samples = static_cast<size_t>(std::max<int64_t>(row_length, 1));
    const size_t span = static_cast<size_t>(binning_span_bound(options, n_time, samples));
    std::vector<size_t> sizes = joined(binning_head_sizes(options, n_time, cell_order), input);
    if (whole_rows) sizes.push_back(g * n * sizeof(float));
    sizes = joined(sizes, binning_gene_sizes(genes));
    sizes.push_back(static_cast<size_t>(std::max<int64_t>(chunk_genes, 0)) * n * sizeof(float));
    sizes.push_back(g * sizeof(int32_t));
    sizes.push_back(g * samples);
    sizes.push_back(static_cast<size_t>(std::max<int64_t>(mapping_genes, 1)) * span * sizeof(int32_t));
    return sizes;
}

// The mapping group of the FSBW-L binning of n_vars dense rows of n_time float32 values from one device copy: the
// most genes (at most n_vars) whose mapping rows fit beside the copy, its bins and the arrays of the genes
// (fsbw_l_binning_sizes) in the memory that is plannable now; 0 when not even one gene fits, or for the tests of the
// chunked discretizer (the hook fsbw_force_chunked), and the rows then go in chunks of genes. run_pipeline_from takes
// its route and its mapping group with it, and largest_host_copy foresees that route with it.
int fsbw_l_whole_group_genes(const Options& options, int n_vars, int64_t n_time, bool cell_order) {
    if (tenex_hooks::get("fsbw_force_chunked") != nullptr) return 0;
    const auto sizes = [&](int64_t group) {
        return fsbw_l_binning_sizes(options, n_vars, n_time, n_time, 0, group, cell_order, true);
    };
    const size_t room = plannable_for(sizes(n_vars));
    if (allocated_bytes(sizes(1)) > room) return 0;
    return static_cast<int>(fitting_items(n_vars, n_vars, room, sizes));
}

// The genes of a chunk of the chunked FSBW-L discretizer for n_vars dense rows of n_time float32 values: one wave of
// its statistics kernel (fsbw_l_stats_wave_genes) as far as the memory that is plannable now holds the binning with
// such chunks (fsbw_l_binning_sizes with the mapping rows of a group as large as a chunk, counted as binning_bytes
// counts them; binning_bytes takes chunks of one gene for each multiprocessor, so the chunk is at least that when the
// binning fits); at least one gene.
// The test hook fsbw_chunk_genes sets it for the tests. run_pipeline_from plans its chunk with it before the call
// allocates anything on the device for the binning, and largest_host_copy foresees the copy of the call with it before
// that, so both read the same memory and get the same chunk.
int fsbw_l_chunk_genes(const Options& options, int n_vars, int64_t n_time, bool cell_order) {
    const char* chunk_override = tenex_hooks::get("fsbw_chunk_genes");     // tests of the chunk boundaries
    if (chunk_override != nullptr) return std::max(1, std::atoi(chunk_override));
    const int chunk_need = std::max(1, std::min(n_vars, fsbw_l_stats_wave_genes()));
    const auto sizes = [&](int64_t genes) {
        return fsbw_l_binning_sizes(options, n_vars, n_time, n_time, genes, genes, cell_order, false);
    };
    return static_cast<int>(fitting_items(chunk_need, chunk_need, plannable_for(sizes(chunk_need)), sizes));
}

// The largest single copy of these host rows of `n_vars` genes that run_pipeline_from makes on options.device,
// foreseen before any work of the call is queued (RingSlot::prepare): each array of sparse rows (4 bytes for each
// entry), the whole dense rows, or for the chunked FSBW-L discretizer (taken by the rule of run_pipeline_from: the
// device does not hold the whole rows beside their bins) the rows of its chunk, planned as run_pipeline_from plans it
// (fsbw_l_chunk_genes); 0 for rows gathered on the host (a selection or another order of the cells), which take no
// ring. Sets options.device current.
size_t largest_host_copy(const HostInput& input, int n_vars, int64_t n_time, const Options& options) {
    if (n_vars <= 0 || n_time <= 0) return 0;
    if (input.dense == nullptr) {
        const int64_t nonzeros = input.csr.indptr[n_vars] - input.csr.indptr[0];
        return static_cast<size_t>(std::max<int64_t>(nonzeros, 0)) * sizeof(float);
    }
    if (input.order != nullptr || input.gene_stride != 0) return 0;
    const size_t row_bytes = static_cast<size_t>(n_time) * sizeof(float);
    const size_t whole = static_cast<size_t>(n_vars) * row_bytes;
    if (!(options.binarization_mode < 0 && options.binning_mode == kFsbwL)) return whole;
    TENEX_CUDA_CHECK(cudaSetDevice(options.device));
    if (fsbw_l_whole_group_genes(options, n_vars, n_time, false) > 0) return whole;
    const int genes = fsbw_l_chunk_genes(options, n_vars, n_time, false);
    return static_cast<size_t>(std::min(genes, n_vars)) * row_bytes;
}

// run_pipeline from host rows uploaded through the ring of `ring` (null: pageable copies).
Result run_pipeline_host(
    const HostInput& input,
    int n_vars,
    int64_t n_time,
    const Options& options,
    RingSlot* ring) {
    if (input.dense == nullptr &&
        (input.csr.indptr == nullptr || input.csr.indices == nullptr || input.csr.values == nullptr)) {
        throw std::invalid_argument("host_data is null");
    }
    InputRows source;
    source.host = input.dense;
    if (input.dense == nullptr) source.csr = input.csr;
    source.ring = ring;
    source.host_order = input.order;
    source.host_gene_stride = input.gene_stride;
    source.host_cell_stride = input.cell_stride;
    return run_pipeline_from(source, n_vars, n_time, options, nullptr);
}

Result run_pipeline_blocked(const HostInput& input, int n_vars, int64_t n_time, const Options& options,
                            const std::vector<int>& devices);
bool binning_fits(const HostInput& input, int n_vars, int64_t n_time, const Options& options, int device);
bool device_binning_fits(int n_vars, int64_t n_cells, const Options& options);
Result run_pipeline_device_blocked(const DeviceMatrix& expression, int n_vars, const TrajectoryInput& trajectory,
                                   int32_t* order_out, int64_t* selected_out, void* upstream_stream,
                                   const Options& options);

Result run_pipeline_input(const HostInput& input, int n_vars, int64_t n_time, const Options& options) {
    // A binning of all genes that does not fit the device memory runs in blocks of genes (run_pipeline_blocked);
    // a TE stage that does not fit runs in tiles (run_pipeline_from hands its bins over).
    if (n_vars >= 2 && n_time > options.tau && options.tau >= 1 && !options.stop_after_binning &&
        !options.compute_network && !binning_fits(input, n_vars, n_time, options, options.device)) {
        return run_pipeline_blocked(input, n_vars, n_time, options, {options.device});
    }
    // Uploads of at least HostRing::minimum_bytes() of contiguous rows of all cells go up through the page-locked
    // ring of the device (RingSlot: taken here, before any work of the call, when the plan foresees such a copy;
    // made at the first one of the process and kept for the later calls, upload_ring).
    RingSlot ring;
    const size_t input_bytes = n_vars > 0 && n_time > 0 ? input.bytes(n_vars, n_time) : 0;
    if (input_bytes > 0 && input_bytes >= HostRing::minimum_bytes() && input.order == nullptr && input.gene_stride == 0) {
        TENEX_CUDA_CHECK(cudaSetDevice(options.device));
        ring.device = options.device;
        ring.prepare(largest_host_copy(input, n_vars, n_time, options));
    }
    Result result;
    try {
        result = run_pipeline_host(input, n_vars, n_time, options, &ring);
    } catch (const BinsDoNotFit&) {
        // bins that do not fit beside the other genes (wider than 8 bits): blocks of genes (an internal binning
        // stage, stop_after_binning, gives the refusal to its caller)
        if (options.compute_network || options.stop_after_binning) throw;
        ring.ring.reset();
        return run_pipeline_blocked(input, n_vars, n_time, options, {options.device});
    }
    ring.ring.reset();
    return result;
}

}  // namespace

Result run_pipeline(
    const float* host_data,
    int n_vars,
    int64_t n_time,
    const Options& options) {
    if (host_data == nullptr) throw std::invalid_argument("host_data is null");
    HostInput input;
    input.dense = host_data;
    return run_pipeline_input(input, n_vars, n_time, options);
}

Result run_pipeline_ordered(
    const float* host_data,
    int n_vars,
    int64_t cells,
    int64_t gene_stride,
    int64_t cell_stride,
    const int32_t* order,
    int64_t n_selected,
    const Options& options) {
    if (host_data == nullptr) throw std::invalid_argument("host_data is null");
    if (gene_stride < 1 || cell_stride < 1) throw std::invalid_argument("the strides of the host matrix must be positive");
    if (order != nullptr) {
        for (int64_t index = 0; index < n_selected; ++index) {
            if (order[index] < 0 || order[index] >= cells) {
                throw std::invalid_argument("the cell order holds an index outside the cells of the matrix");
            }
        }
    } else if (n_selected != cells) {
        throw std::invalid_argument("without a cell order every cell is selected");
    }
    HostInput input;
    input.dense = host_data;
    input.order = order;
    input.gene_stride = gene_stride;
    input.cell_stride = cell_stride;
    return run_pipeline_input(input, n_vars, n_selected, options);
}

Result run_pipeline_csr(
    const HostCsr& csr,
    int n_vars,
    int64_t n_time,
    const Options& options) {
    if (csr.indptr == nullptr || csr.indices == nullptr || csr.values == nullptr) {
        throw std::invalid_argument("the sparse rows are null");
    }
    HostInput input;
    input.csr = csr;
    return run_pipeline_input(input, n_vars, n_time, options);
}

Result run_pipeline_device(
    const DeviceMatrix& expression,
    int n_vars,
    const TrajectoryInput& trajectory,
    int32_t* order_out,
    int64_t* selected_out,
    void* upstream_stream,
    const Options& options) {
    if (expression.data == nullptr) throw std::invalid_argument("the expression matrix is null");
    if (expression.n_cells < 1) throw std::invalid_argument("the expression matrix has no cells");
    if (expression.n_cells > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("the number of cells exceeds the int32 count limit");
    }
    if ((order_out == nullptr) != (selected_out == nullptr)) {
        throw std::invalid_argument("order_out and selected_out must be given together");
    }
    check_trajectory_input(trajectory);
    // A binning of all genes that does not fit the device memory beside the input runs in blocks of genes, and a
    // TE stage that does not fit in tiles (as for host rows).
    if (n_vars >= 2 && options.tau >= 1 && !options.stop_after_binning && !options.compute_network &&
        !device_binning_fits(n_vars, expression.n_cells, options)) {
        return run_pipeline_device_blocked(expression, n_vars, trajectory, order_out, selected_out, upstream_stream,
                                           options);
    }
    InputRows source;
    source.device = &expression;
    DeviceStage stage;
    stage.trajectory = &trajectory;
    stage.order_out = order_out;
    stage.selected_out = selected_out;
    stage.upstream_stream = upstream_stream;
    try {
        return run_pipeline_from(source, n_vars, expression.n_cells, options, &stage);
    } catch (const BinsDoNotFit&) {
        // bins that do not fit beside the other genes (wider than 8 bits): blocks of genes
        if (options.compute_network || options.stop_after_binning) throw;
        return run_pipeline_device_blocked(expression, n_vars, trajectory, order_out, selected_out, nullptr,
                                           options);
    }
}

namespace {

// The multiprocessors of the current device.
int device_multiprocessors() {
    int device = 0;
    int multiprocessors = 0;
    TENEX_CUDA_CHECK(cudaGetDevice(&device));
    TENEX_CUDA_CHECK(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device));
    return std::max(multiprocessors, 1);
}

// The device bytes that run_pipeline_from needs at least from the input upload through the compaction of the bins of
// `genes` genes: the peak when its plans get exactly this much (with more memory it takes larger layouts, never needs
// more). Input rows of `n_time` cells (`input_bytes` on the device for compressed rows; dense rows are read by FSBW-L
// in chunks of one gene for each multiprocessor, the other discretizers hold one copy), bins of `row_length` samples
// per gene, the arrays of every gene, the method's copies and sort space, the mapping rows of one gene (FSBW-L: of a
// group as large as its chunk, fsbw_l_binning_sizes), the cell order when the call allocates it (`cell_order`), and
// the compaction; the allocations of each step counted as cudaMalloc takes them (allocated_bytes). FSBW-L counts 8-bit
// dense bins: a gene above 255 occupied bins widens them when that fits the device, else BinsDoNotFit is raised
// before the widening.
size_t binning_bytes(const Options& options, int64_t genes, int64_t n_time, int64_t row_length, size_t input_bytes,
                     bool dense, bool cell_order) {
    const size_t g = static_cast<size_t>(std::max<int64_t>(genes, 1));
    const int64_t n = std::max<int64_t>(n_time, 1);
    const size_t samples = static_cast<size_t>(std::max<int64_t>(row_length, 1));
    const size_t total = g * samples;
    const size_t rows = g * static_cast<size_t>(n) * sizeof(float);
    // the cell order, the sources and the value flags; the arrays of every gene
    const std::vector<size_t> head = binning_head_sizes(options, n_time, cell_order);
    const std::vector<size_t> arrays = binning_gene_sizes(genes);
    // compressed rows: the offsets ((genes + 1) int64 values) and the cells and the values of the nonzeros (three
    // allocations; `input_bytes` holds them all)
    std::vector<size_t> input;
    if (!dense) {
        const size_t offsets = (g + 1) * sizeof(int64_t);
        const size_t nonzeros = std::max<size_t>(
            input_bytes > offsets ? (input_bytes - offsets) / (sizeof(int32_t) + sizeof(float)) : 0, 1);
        input = {offsets, nonzeros * sizeof(int32_t), nonzeros * sizeof(float)};
    }
    // the raw span of a gene (binning_span_bound) and the mapping rows of one gene
    const int mode = options.binning_mode;
    const bool binary = options.binarization_mode >= 0;
    const double formula_bins = binning_formula_bins(options, n_time);
    const double span = binning_span_bound(options, n_time, samples);
    const size_t mapping = static_cast<size_t>(span) * sizeof(int32_t);
    if (!binary && mode == kFsbwL) {
        // The statistics and dense ranks of a chunk of dense rows, the 8-bit dense bins and the mapping. The chunk
        // holds one gene for each multiprocessor (all genes when fewer): the statistics of a gene are one sequential
        // pass over its row, so a chunk with fewer genes than multiprocessors leaves multiprocessors idle and its
        // sequential pass, not its transfer, sets the time of the chunk.
        const int64_t chunk_genes =
            dense ? static_cast<int64_t>(std::min(g, static_cast<size_t>(device_multiprocessors()))) : 0;
        return allocated_bytes(fsbw_l_binning_sizes(options, genes, n_time, row_length, chunk_genes, chunk_genes,
                                                    cell_order, false, input));
    }
    // The other discretizers: one copy of the dense rows (scattered beside the compressed rows), int32 raw bins and
    // the method's arrays; then the dense remap (mapping rows of one gene) and the compaction into 8-bit bins.
    const auto sort_space = [&](int64_t row_cells) {
        const int64_t at_once = std::max<int64_t>(1, std::numeric_limits<int>::max() / std::max<int64_t>(row_cells, 1));
        const int64_t sorted_rows = std::min<int64_t>(static_cast<int64_t>(g), at_once);
        size_t bytes = 0;
        TENEX_CUDA_CHECK(cub::DeviceSegmentedRadixSort::SortKeys(
            nullptr, bytes, static_cast<const float*>(nullptr), static_cast<float*>(nullptr),
            static_cast<int>(sorted_rows * row_cells), static_cast<int>(sorted_rows), static_cast<const int32_t*>(nullptr),
            static_cast<const int32_t*>(nullptr), 0, sizeof(float) * 8, cudaStream_t{}));
        return std::vector<size_t>{bytes, static_cast<size_t>(sorted_rows + 1) * sizeof(int32_t)};
    };
    std::vector<size_t> extra;
    if (binary) {
        if (options.binarization_mode == kBinaryMedian || options.binarization_mode == kBinaryQuantile) {
            extra = joined({rows, g * sizeof(double)}, sort_space(n));
        } else if (options.binarization_mode == kBinaryMean) {
            extra = {g * sizeof(double)};
        }
    } else if (mode == kFsbwB || mode == kFsbwT) {
        extra = {g * sizeof(int32_t)};
    } else if (mode == kFsbwI) {
        extra = joined(std::vector<size_t>(3, total * sizeof(float)), sort_space(static_cast<int64_t>(samples)));
    } else {
        extra = std::vector<size_t>(3, g * sizeof(float));                       // origins, widths, raw minima
        if (mode == kFsbq || mode == kFsbqPercentages || mode == kMedian || mode == kQuantile) {
            extra = joined(joined(extra, {rows}), sort_space(n));
            if (mode == kMedian || mode == kQuantile) extra.push_back(g * sizeof(double));
        } else if (mode == kKMeans) {
            const size_t clusters = static_cast<size_t>(std::min<double>(std::max(formula_bins, 1.0),
                                                                         static_cast<double>(n)));
            extra = joined(joined(extra, std::vector<size_t>(3, g * clusters * sizeof(float))), {rows});
        }
    }
    const size_t raw = total * sizeof(int32_t);
    // (the dense counts after the arrays of every gene)
    const std::vector<size_t> held = joined(joined(joined(head, input), {rows}), joined(arrays, {g * sizeof(int32_t)}));
    const size_t binning = allocated_bytes(joined(joined(held, {raw}), extra));
    const size_t remap = allocated_bytes(joined(joined(joined(joined(head, input), arrays), {g * sizeof(int32_t)}),
                                                {raw, mapping}));
    const size_t compaction = std::max(
        allocated_bytes({g * sizeof(int32_t), raw, total}),
        allocated_bytes({g * sizeof(int32_t), raw, std::min<size_t>(total, size_t{1} << 24) * sizeof(uint16_t)}));
    return std::max({binning, remap, compaction});
}

// run_pipeline_from for several series once the final bins of all genes exist on the device (`compact` uint8, else
// `wide16` uint16, else `wide32` int32 narrowed to uint16; `counts` the bin counts): the TE stage (and the pooled
// test) of run_pipeline_bins on the bins of the lag pairs with the lag L, on the device when the stage fits there
// beside the bins of all genes, else in tiles from the pair bins in host memory (run_host_tiles). The result has the
// geometry and the bins of the run (the bins of all samples, as the run of one series returns them).
Result run_series_pairs(Result outer, const Options& options, int n_vars, int64_t work_time, int n_components,
                        DeviceBuffer<uint8_t>& compact, DeviceBuffer<uint16_t>& wide16, DeviceBuffer<int32_t>& wide32,
                        DeviceBuffer<int32_t>& counts, cudaStream_t stream) {
    const std::vector<int32_t> past = series_pair_columns(options, work_time);
    const int64_t L = static_cast<int64_t>(past.size());
    if (2 * L * n_components >= std::numeric_limits<int>::max()) {
        throw std::invalid_argument("the effective sample count exceeds int32 histograms");
    }
    const bool wide = compact.get() == nullptr;
    if (wide && outer.bin_max > 65535) {
        throw std::invalid_argument("a gene has more than 65,535 bins; the histogram of one of its pairs exceeds the "
                                    "memory of any device");
    }
    const int64_t row_length = work_time * n_components;
    const int64_t total = static_cast<int64_t>(n_vars) * row_length;
    const int64_t pair_total = static_cast<int64_t>(n_vars) * 2 * L * n_components;
    std::vector<int32_t> counts_host(static_cast<size_t>(n_vars));
    TENEX_CUDA_CHECK(cudaMemcpyAsync(counts_host.data(), counts.get(), counts_host.size() * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, stream));
    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    Options inner = options;
    inner.series_starts.clear();
    inner.tau = static_cast<int>(L);
    inner.coarsening = false;
    inner.bin_max_fix = 0;
    inner.return_bins = false;
    HostBinsView pair_view;
    pair_view.wide = wide;
    pair_view.n_per_var = counts_host.data();
    pair_view.n_vars = n_vars;
    pair_view.n_time = 2 * L;
    pair_view.n_components = n_components;
    pair_view.bin_max_alg = outer.bin_max_alg;
    pair_view.bin_max = outer.bin_max;
    pair_view.tau = static_cast<int>(L);
    const size_t element = wide ? sizeof(uint16_t) : sizeof(uint8_t);
    const size_t resident = static_cast<size_t>(total) * (wide && wide32.get() != nullptr ? 4 : element) +
                            static_cast<size_t>(pair_total) * element;
    Result result;
    // The pooled test: its surrogates rotate every source within each series (shift_sources of the surrogate stage),
    // from the bins of all samples on the device.
    SeriesShift shift;
    DeviceBuffer<int64_t> shift_first, shift_length, shift_guard, shift_counted;
    DeviceBuffer<int32_t> shift_series, shift_position;
    DeviceBuffer<uint16_t> narrow;
    if (options.compute_network || te_stage_fits(pair_view, inner, resident)) {
        // the bins of the pairs on the device (int32 bins of more than 255 values narrowed to uint16 first)
        DeviceBuffer<int32_t> past_device(past.size());
        TENEX_CUDA_CHECK(cudaMemcpyAsync(past_device.get(), past.data(), past.size() * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream));
        DeviceBuffer<uint8_t> pair8(wide ? 0 : static_cast<size_t>(pair_total));
        DeviceBuffer<uint16_t> pair16(wide ? static_cast<size_t>(pair_total) : 0);
        if (!wide) {
            gather_pair_bins_kernel<uint8_t><<<launch_grid(pair_total), kBlock, 0, stream>>>(
                compact.get(), past_device.get(), pair8.get(), n_vars, row_length, L, n_components, options.tau);
        } else {
            const uint16_t* source = wide16.get();
            if (source == nullptr) {
                narrow.reset(static_cast<size_t>(total));
                narrow_bins_kernel<<<launch_grid(total), kBlock, 0, stream>>>(wide32.get(), narrow.get(), total);
                TENEX_CUDA_CHECK(cudaGetLastError());
                source = narrow.get();
            }
            gather_pair_bins_kernel<uint16_t><<<launch_grid(pair_total), kBlock, 0, stream>>>(
                source, past_device.get(), pair16.get(), n_vars, row_length, L, n_components, options.tau);
        }
        TENEX_CUDA_CHECK(cudaGetLastError());
        if (options.compute_network) {
            std::vector<int64_t> first, end;
            series_columns(options, work_time, first, end);
            const size_t n_series = first.size();
            std::vector<int64_t> length(n_series), guard(n_series), counted(n_series);
            for (size_t g = 0; g < n_series; ++g) {
                length[g] = end[g] - first[g];
                int64_t lower = 0, upper = 0;
                shift_offset_range(length[g], false, lower, upper);   // the guard of a rotation of the series
                guard[g] = lower;
                counted[g] = length[g] > options.tau ? 1 : 0;
            }
            std::vector<int32_t> pair_series(past.size()), pair_position(past.size());
            for (size_t i = 0; i < past.size(); ++i) {
                const size_t g = static_cast<size_t>(std::upper_bound(first.begin(), first.end(), past[i]) -
                                                     first.begin()) - 1;
                pair_series[i] = static_cast<int32_t>(g);
                pair_position[i] = static_cast<int32_t>(past[i] - first[g]);
            }
            const auto upload64 = [&](DeviceBuffer<int64_t>& to, const std::vector<int64_t>& from) {
                to.reset(from.size());
                TENEX_CUDA_CHECK(cudaMemcpyAsync(to.get(), from.data(), from.size() * sizeof(int64_t),
                                                 cudaMemcpyHostToDevice, stream));
            };
            const auto upload32 = [&](DeviceBuffer<int32_t>& to, const std::vector<int32_t>& from) {
                to.reset(from.size());
                TENEX_CUDA_CHECK(cudaMemcpyAsync(to.get(), from.data(), from.size() * sizeof(int32_t),
                                                 cudaMemcpyHostToDevice, stream));
            };
            upload64(shift_first, first);
            upload64(shift_length, length);
            upload64(shift_guard, guard);
            upload64(shift_counted, counted);
            upload32(shift_series, pair_series);
            upload32(shift_position, pair_position);
            shift.samples = !wide ? static_cast<const void*>(compact.get())
                                  : static_cast<const void*>(wide16.get() != nullptr ? wide16.get() : narrow.get());
            shift.wide = wide;
            shift.sample_row = row_length;
            shift.n_series = static_cast<int>(n_series);
            shift.L = L;
            shift.tau = options.tau;
            shift.first = shift_first.get();
            shift.length = shift_length.get();
            shift.guard = shift_guard.get();
            shift.counted = shift_counted.get();
            shift.pair_series = shift_series.get();
            shift.pair_position = shift_position.get();
            inner.series_shift = &shift;
        }
        DeviceBins bins;
        bins.bins = wide ? reinterpret_cast<const uint8_t*>(pair16.get()) : pair8.get();
        bins.n_per_var = counts.get();
        bins.n_time = 2 * L;
        bins.n_components = n_components;
        bins.bin_max_alg = outer.bin_max_alg;
        bins.wide = wide;
        result = run_pipeline_bins(bins, n_vars, stream, inner);
    } else {
        // the final bins of all genes to host memory (uint8, or uint16), then the tiles of the pairs
        std::vector<uint8_t> host8;
        std::vector<uint16_t> host16;
        if (!wide) {
            host8.resize(static_cast<size_t>(total));
            TENEX_CUDA_CHECK(cudaMemcpyAsync(host8.data(), compact.get(), host8.size(), cudaMemcpyDeviceToHost,
                                             stream));
        } else {
            host16.resize(static_cast<size_t>(total));
            if (wide16.get() != nullptr) {
                TENEX_CUDA_CHECK(cudaMemcpyAsync(host16.data(), wide16.get(), host16.size() * sizeof(uint16_t),
                                                 cudaMemcpyDeviceToHost, stream));
            } else {
                const int64_t chunk = narrowing_chunk(total);
                DeviceBuffer<uint16_t> narrow(static_cast<size_t>(std::min<int64_t>(total, chunk)));
                for (int64_t start = 0; start < total; start += chunk) {
                    const int64_t count = std::min<int64_t>(chunk, total - start);
                    narrow_bins_kernel<<<launch_grid(count), kBlock, 0, stream>>>(wide32.get() + start,
                                                                                    narrow.get(), count);
                    TENEX_CUDA_CHECK(cudaGetLastError());
                    TENEX_CUDA_CHECK(cudaMemcpyAsync(host16.data() + start, narrow.get(),
                                                     static_cast<size_t>(count) * sizeof(uint16_t),
                                                     cudaMemcpyDeviceToHost, stream));
                    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
                }
            }
        }
        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
        // the device bins are released for the tiles; the bins of the result are then host arrays
        compact.release();
        wide16.release();
        wide32.release();
        counts.release();
        HostBinsView genes = pair_view;
        genes.bins = wide ? reinterpret_cast<const uint8_t*>(host16.data()) : host8.data();
        genes.n_time = work_time;
        genes.tau = options.tau;
        {
            const HostPairBins pairs = series_pair_bins(genes, options);
            result.n_vars = n_vars;
            run_host_tiles(pairs.view, inner, {options.device}, result);
        }
        result.device = options.device;
        if (options.return_bins) {
            result.bin_arrs_u8 = std::move(host8);
            result.bin_arrs_u16 = std::move(host16);
            result.n_per_var = counts_host;
        }
    }
    // The run of several series: the bins and the geometry of its binning, the bins of all samples as outputs.
    result.n_time = work_time;
    result.n_components = n_components;
    result.bin_max_alg = outer.bin_max_alg;
    result.bin_max = outer.bin_max;
    result.bin_max_dev = outer.bin_max_dev;
    for (const auto& timing : outer.timings) result.timings.insert(timing);
    if (options.return_bins && options.device_outputs && counts.get() != nullptr) {
        if (!wide) {
            result.bins_device = compact.share(options.device);
        } else if (wide16.get() != nullptr) {
            result.bins_device = wide16.share(options.device);
        } else {
            result.bins_device = wide32.share(options.device);
        }
        result.n_per_var_device = counts.share(options.device);
    } else if (options.return_bins && counts.get() != nullptr) {
        result.bin_arrs_u8 = std::move(outer.bin_arrs_u8);
        result.bin_arrs_u16 = std::move(outer.bin_arrs_u16);
        result.bin_arrs = std::move(outer.bin_arrs);
        result.n_per_var = counts_host;
    }
    return result;
}

// The rotated sources of surrogate `surrogate` of a pooled test, rows [0, rows) of `output` (genes x work_time x K):
// row r is variable first_row + r of a run of n_vars variables.
// - One series (series == nullptr): the circular shift of the rows of `input` by `offsets` (offsets[r] for row r),
//   or with mirror the windows of their mirrored series at these offsets, circular_shift_kernel with its launch.
// - Several series: the rows of the lag-pair layout of `input` (2 L columns, work_time = 2 L), column i < L read from
//   series->samples (the bins of all samples of the same rows, row r at series->samples + r * series->sample_row, in
//   the type of `input`) at the column of its pair rotated within its series by the offset of series_offsets_kernel,
//   the columns from L on copied from `input`. `offsets` is not read; `scratch` holds rows x n_series offsets.
template <typename Bin>
void shift_sources(const Bin* input, const int32_t* offsets, Bin* output, int rows, int64_t work_time,
                   int n_components, const SeriesShift* series, int first_row, int n_vars, uint64_t seed,
                   int surrogate, DeviceBuffer<int32_t>& scratch, cudaStream_t stream, bool mirror) {
    const int64_t total = static_cast<int64_t>(rows) * work_time * n_components;
    if (series == nullptr) {
        circular_shift_kernel<Bin><<<launch_grid(total), kBlock, 0, stream>>>(
            input, offsets, output, rows, work_time, n_components, mirror);
        return;
    }
    if (mirror) {
        throw std::invalid_argument("the mirrored window of several series runs on the established path");
    }
    if (sizeof(Bin) != (series->wide ? sizeof(uint16_t) : sizeof(uint8_t)) || work_time != 2 * series->L) {
        throw std::logic_error("the shifts of several series need the pair bins and the samples in one type");
    }
    const size_t combinations = static_cast<size_t>(rows) * static_cast<size_t>(series->n_series);
    if (scratch.size() < combinations) scratch.reset(combinations);
    series_offsets_kernel<<<launch_grid(rows), kBlock, 0, stream>>>(
        surrogate_key(seed, static_cast<uint64_t>(surrogate)), rows, first_row, n_vars, series->n_series,
        series->length, series->guard, series->counted, scratch.get());
    series_shift_kernel<Bin><<<launch_grid(total), kBlock, 0, stream>>>(
        static_cast<const Bin*>(series->samples), series->sample_row, input, scratch.get(), output, rows,
        series->n_series, series->L, n_components, series->first, series->length, series->pair_series,
        series->pair_position);
}

// The surrogates of a pooled test: the offsets of one series (shift_surrogates_used), or n_surrogates with
// several series (independent draws for every series).
int series_surrogates_used(const Options& options, bool mirror, int n_surrogates, int64_t work_time) {
    return options.series_shift == nullptr ? shift_surrogates_used(n_surrogates, work_time, mirror)
                                           : n_surrogates;
}


Result run_pipeline_from(
    const InputRows& input_rows,
    int n_vars,
    int64_t n_time,
    const Options& options,
    const DeviceStage* device_stage,
    const DeviceBins* bins_input) {
    // (the binning of a call without bins launches the kernels of its mode, kernel_stack_stage.h)
    const tenex_stack::StageKernels stage(bins_input == nullptr ? binning_stack_groups(options.binning_mode) : 0u);
    const bool device_input = device_stage != nullptr;
    if (device_input) {
        if (n_vars < 2 || options.tau < 1) {
            throw std::invalid_argument("invalid data dimensions or tau");
        }
    } else {
        // A block of genes binned for run_pipeline_multi may hold one gene.
        const int minimum_vars = options.stop_after_binning ? 1 : 2;
        if (n_vars < minimum_vars || n_time <= options.tau || options.tau < 1) {
            throw std::invalid_argument("invalid data dimensions or tau");
        }
        if (n_time > std::numeric_limits<int>::max()) {
            throw std::invalid_argument("the number of time points exceeds the int32 count limit");
        }
    }
    if (!(options.kp >= 0.0f) || !std::isfinite(options.kp)) {
        throw std::invalid_argument("kp must be finite and not negative");
    }
    // FSBW takes kp standard deviations as the bin width.
    if (options.binarization_mode < 0 && options.binning_mode == kFsbw && !(options.kp > 0.0f)) {
        throw std::invalid_argument("binning_method='FSBW' needs kp > 0");
    }
    if (options.num_bins < 0 || options.num_bins == 1) {
        throw std::invalid_argument("num_bins must be zero or at least 2");
    }
    if (options.bin_max_fix < 0 || options.bin_max_fix == 1 ||
        options.bin_max_fix > 255) {
        throw std::invalid_argument(
            "bin_max_fix must be zero or lie in [2, 255]");
    }
    if (!(options.fdr > 0.0f && options.fdr <= 1.0f)) {
        throw std::invalid_argument("fdr must lie in (0, 1]");
    }
    if (options.binarization_mode < -1 ||
        options.binarization_mode > kBinaryQuantile) {
        throw std::invalid_argument("unsupported native binarization mode");
    }
    if (options.binarization_mode < 0 &&
        (options.binning_mode < kFsbwL || options.binning_mode > kFsbqPercentages)) {
        throw std::invalid_argument("unsupported native binning mode");
    }
    if (!(options.quantile >= 0.0 && options.quantile <= 1.0)) {
        throw std::invalid_argument("quantile must lie in [0, 1]");
    }
    if (options.min_distinct < 1) {
        throw std::invalid_argument("min_distinct must be positive");
    }
    // The network of a run is that of the pooled surrogate test. The z-score test of the edges is the 'fdr'
    // method of tenex.inference.fdr, which reads the TE matrix of a run without the network.
    if (options.compute_network && !options.stop_after_binning && options.n_surrogates == 0) {
        throw std::invalid_argument(
            "the network of the native pipeline needs n_surrogates in [3, 1024]; the z-score test is the 'fdr' "
            "method of tenex.inference.fdr on the TE matrix of a run with compute_network=False");
    }
    for (int32_t source : options.sources) {
        if (source < 0 || source >= n_vars) {
            throw std::invalid_argument("source index is out of range");
        }
    }

    TENEX_CUDA_CHECK(cudaSetDevice(options.device));
    StreamGuard stream_guard;
    const cudaStream_t stream = stream_guard.get();
    const auto wall_start = std::chrono::steady_clock::now();
    EventTimer timer;

    // Device input: select and order the cells of the trajectory, then gather
    // their columns below in place of the host transfer.
    InputRows rows = input_rows;
    DeviceBuffer<int32_t> cell_order;
    if (device_input) {
        wait_for_upstream(device_stage->upstream_stream, stream);
        const TrajectoryInput& trajectory = *device_stage->trajectory;
        if (trajectory.pseudotime != nullptr || trajectory.selector != nullptr) {
            timer.start(stream);
            int32_t* order = device_stage->order_out;
            if (order == nullptr) {
                cell_order.reset(static_cast<size_t>(n_time));
                order = cell_order.get();
            }
            n_time = select_and_order_cells(trajectory, n_time, order, stream);
            timer.stop(stream, "cell_order");
            rows.order = order;
        } else if (device_stage->order_out != nullptr) {
            initialize_ids_kernel<<<launch_grid(n_time), kBlock, 0, stream>>>(
                device_stage->order_out, n_time);
            TENEX_CUDA_CHECK(cudaGetLastError());
        }
        if (device_stage->selected_out != nullptr) *device_stage->selected_out = n_time;
        if (n_time <= options.tau) {
            std::ostringstream message;
            message << "the trajectory selects " << n_time
                    << " cells; more than tau (" << options.tau << ") are required";
            throw std::invalid_argument(message.str());
        }
    }

    Result result;
    result.n_vars = n_vars;
    const int64_t input_total = static_cast<int64_t>(n_vars) * n_time;
    const int64_t work_time = bins_input != nullptr
        ? bins_input->n_time
        : (options.binarization_mode < 0 && options.binning_mode == kFsbwI
               ? 2 * n_time - 1
               : n_time);
    const int n_components = bins_input != nullptr
        ? bins_input->n_components
        : (options.binarization_mode < 0 &&
           (options.binning_mode == kFsbwB || options.binning_mode == kFsbwT) ? 3 : 1);
    result.n_components = n_components;
    const int64_t row_length = work_time * n_components;
    if ((work_time - options.tau) * n_components >=
        std::numeric_limits<int>::max()) {
        throw std::invalid_argument("the effective sample count exceeds int32 histograms");
    }
    const uint64_t maximum_elements = std::min<uint64_t>(
        static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
        static_cast<uint64_t>(
            std::numeric_limits<size_t>::max() / sizeof(int32_t)));
    if (row_length <= 0 ||
        static_cast<uint64_t>(n_vars) >
            maximum_elements / static_cast<uint64_t>(row_length)) {
        throw std::overflow_error("the binned input size exceeds the host address space");
    }
    const int64_t total = static_cast<int64_t>(n_vars) * row_length;
    result.n_time = work_time;
    const int n_sources = static_cast<int>(options.sources.size());
    const int64_t n_pairs = static_cast<int64_t>(n_sources == 0 ? n_vars : n_sources) *
        static_cast<int64_t>(n_vars - 1);
    if (n_pairs > std::numeric_limits<int>::max()) {
        throw std::runtime_error(
            "the initial native backend supports at most INT_MAX tested pairs per device");
    }

    const bool default_fsbw_l = options.binarization_mode < 0 &&
        options.binning_mode == kFsbwL;
    // bin_max_fix without coarsening caps the FSBW-L bins during binning;
    // with coarsening it is the coarsening limit applied after binning.
    const int binning_limit =
        !options.coarsening && options.bin_max_fix > 0 ? options.bin_max_fix : 0;
    if (binning_limit > 0 && !default_fsbw_l) {
        throw std::invalid_argument(
            "bin_max_fix without coarsening is available for FSBW-L only");
    }
    // The FSBW-L binning of a dense input reads it from one device copy when the binning with that copy and a mapping
    // group of one gene at least fits in the memory that is plannable now (its mapping group is then the largest that
    // fits: whole_group_genes), else in chunks of genes (the same bits; fsbw_l_whole_group_genes, which also takes
    // the hook fsbw_force_chunked for the tests). Without a binning limit (which assigns the bins again from the input)
    // the input copies are released when the binning ends, before the bin mapping.
    const bool csr_input = bins_input == nullptr && rows.csr.indptr != nullptr;
    const bool allocated_order = cell_order.get() != nullptr;
    const int whole_group_genes = bins_input == nullptr && !csr_input && default_fsbw_l
        ? fsbw_l_whole_group_genes(options, n_vars, n_time, allocated_order) : 0;
    const bool chunked_fsbw_l = bins_input == nullptr && !csr_input && default_fsbw_l && whole_group_genes == 0;
    // The chunk of the chunked discretizer, planned now, before the call allocates anything for the binning (counting
    // what it keeps beside the chunks), as largest_host_copy foresees it for the ring of the call.
    const int planned_chunk_genes = chunked_fsbw_l ? fsbw_l_chunk_genes(options, n_vars, n_time, allocated_order) : 0;
    if (bins_input == nullptr) {
        // The binning of these genes needs binning_bytes at least: when the device does not hold it, the call stops
        // before any input transfer (BinsDoNotFit, for the routes that bin the genes in blocks).
        const size_t input_bytes = csr_input
            ? static_cast<size_t>(n_vars + 1) * sizeof(int64_t) +
                  static_cast<size_t>(rows.csr.indptr[n_vars] - rows.csr.indptr[0]) * (sizeof(int32_t) + sizeof(float))
            : 0;
        const size_t need = binning_bytes(options, n_vars, n_time, row_length, input_bytes, !csr_input,
                                          allocated_order);
        const size_t room = device_room_bytes(need);
        if (need > room) {
            throw BinsDoNotFit(tenex_memory::refusal("the binning of " + std::to_string(n_vars) + " genes", need,
                                                     static_cast<int64_t>(room), current_device_or_none()));
        }
    }

    DeviceBuffer<float> data;
    DeviceBuffer<int32_t> source_ids(n_sources);
    // The input values are checked on the device while they are transferred:
    // no NaN or infinite value, and positive values for the log method.
    DeviceBuffer<int> value_flags(bins_input == nullptr ? 1 : 0);
    const auto flag_values = [&](const float* values, int64_t count) {
        input_value_flags_kernel<<<launch_grid(count), kBlock, 0, stream>>>(
            values, count, value_flags.get());
        TENEX_CUDA_CHECK(cudaGetLastError());
    };
    const auto check_values = [&]() {
        int flags = 0;
        TENEX_CUDA_CHECK(cudaMemcpyAsync(
            &flags, value_flags.get(), sizeof(int), cudaMemcpyDeviceToHost, stream));
        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
        if ((flags & 1) != 0) {
            throw std::invalid_argument("data contains NaN or infinite values");
        }
        if ((flags & 4) != 0) {
            throw std::invalid_argument(
                "the sparse rows need increasing cell indices inside [0, n_time) without repeats");
        }
        if (options.binning_mode == kLog && (flags & 2) != 0) {
            throw std::invalid_argument(
                "FastTENET log discretization requires positive values");
        }
    };
    timer.start(stream);
    if (bins_input == nullptr) {
        TENEX_CUDA_CHECK(cudaMemsetAsync(value_flags.get(), 0, sizeof(int), stream));
    }
    if (n_sources != 0) {
        TENEX_CUDA_CHECK(cudaMemcpyAsync(
            source_ids.get(), options.sources.data(),
            static_cast<size_t>(n_sources) * sizeof(int32_t),
            cudaMemcpyHostToDevice, stream));
    }
    // CSR input: the entries go to the device (O(nonzeros)); FSBW-L reads them directly, the other discretizers
    // read the rows made dense on the device.
    DeviceBuffer<int64_t> csr_indptr;
    DeviceBuffer<int32_t> csr_indices;
    DeviceBuffer<float> csr_values;
    if (csr_input) {
        const int64_t first = rows.csr.indptr[0];
        const int64_t nonzeros = rows.csr.indptr[n_vars] - first;
        if (nonzeros < 0 || nonzeros > static_cast<int64_t>(n_vars) * n_time) {
            throw std::invalid_argument("the sparse rows need non-decreasing offsets");
        }
        if (n_time > std::numeric_limits<int32_t>::max()) {
            throw std::invalid_argument("the sparse rows need fewer than 2^31 cells");
        }
        std::vector<int64_t> offsets(static_cast<size_t>(n_vars) + 1);
        for (int gene = 0; gene <= n_vars; ++gene) offsets[gene] = rows.csr.indptr[gene] - first;
        csr_indptr.reset(offsets.size());
        csr_indices.reset(static_cast<size_t>(std::max<int64_t>(nonzeros, 1)));
        csr_values.reset(static_cast<size_t>(std::max<int64_t>(nonzeros, 1)));
        TENEX_CUDA_CHECK(cudaMemcpyAsync(csr_indptr.get(), offsets.data(), offsets.size() * sizeof(int64_t),
                                         cudaMemcpyHostToDevice, stream));
        const auto upload = [&](void* destination, const void* source, size_t bytes) {
            HostRing* staging = rows.ring != nullptr ? rows.ring->for_upload(bytes) : nullptr;
            if (staging != nullptr) {
                staging->upload(destination, source, bytes, stream);
            } else if (bytes > 0) {
                TENEX_CUDA_CHECK(cudaMemcpyAsync(destination, source, bytes, cudaMemcpyHostToDevice, stream));
            }
        };
        upload(csr_indices.get(), rows.csr.indices + first, static_cast<size_t>(nonzeros) * sizeof(int32_t));
        upload(csr_values.get(), rows.csr.values + first, static_cast<size_t>(nonzeros) * sizeof(float));
        if (nonzeros > 0) flag_values(csr_values.get(), nonzeros);
        csr_check_kernel<<<(n_vars + kCsrWarps - 1) / kCsrWarps, kCsrWarps * 32, 0, stream>>>(
            csr_indptr.get(), csr_indices.get(), n_vars, n_time, value_flags.get());
        TENEX_CUDA_CHECK(cudaGetLastError());
        check_values();
        // offsets is read by the copy above before it goes out of scope (check_values synchronizes the stream)
        if (!default_fsbw_l) {
            data.reset(input_total);
            TENEX_CUDA_CHECK(cudaMemsetAsync(data.get(), 0, static_cast<size_t>(input_total) * sizeof(float),
                                             stream));
            csr_scatter_kernel<<<n_vars, kBlock, 0, stream>>>(
                csr_indptr.get(), csr_indices.get(), csr_values.get(), data.get(), n_time);
            TENEX_CUDA_CHECK(cudaGetLastError());
        }
    } else if (!chunked_fsbw_l && bins_input == nullptr) {
        data.reset(input_total);
        rows.load(data.get(), 0, n_vars, n_time, stream);
        flag_values(data.get(), input_total);
        check_values();
    }
    timer.stop(stream, device_input ? "input_gather" : "input_upload");

    timer.start(stream);
    DeviceBuffer<float> means(n_vars);
    DeviceBuffer<float> stds(n_vars);
    DeviceBuffer<float> mins(n_vars);
    DeviceBuffer<float> maxs(n_vars);
    DeviceBuffer<float> fsbw_l_widths(n_vars);
    DeviceBuffer<int32_t> n_bins(n_vars);
    DeviceBuffer<int32_t> raw_spans(n_vars);
    DeviceBuffer<int32_t> bins;
    DeviceBuffer<uint16_t> fsbw_l_bins;
    bool use_u16_fsbw_l = false;
    int max_span = 0;

    // The genes of a chunk of the chunked discretizer: planned before the allocations of the call (planned_chunk_genes,
    // fsbw_l_chunk_genes).
    const int wave_genes = chunked_fsbw_l ? fsbw_l_stats_wave_genes() : 0;
    const int kGenesPerChunk = chunked_fsbw_l ? planned_chunk_genes : n_vars;
    DeviceBuffer<float> data_chunk(
        default_fsbw_l && chunked_fsbw_l
            ? static_cast<size_t>(std::min(kGenesPerChunk, n_vars)) * n_time
            : 0);
    last_binning_plan = default_fsbw_l && chunked_fsbw_l
        ? BinningPlanStats{std::min(kGenesPerChunk, n_vars), wave_genes, 0, 0} : BinningPlanStats{};
    last_binning_plan.group_genes = whole_group_genes;
    // A gene without a float32 FSBW-L geometry (the statistics kernels mark it with the raw span
    // tenex_numpy::kNoGeometrySpan and the formula bins tenex_numpy::kNoGeometryBins) stops the run; any other raw
    // span below that value needs no further read.
    const auto require_geometry = [&](int largest_span) {
        if (largest_span != tenex_numpy::kNoGeometrySpan) return;
        std::vector<int32_t> formula(static_cast<size_t>(n_vars));
        TENEX_CUDA_CHECK(cudaMemcpyAsync(formula.data(), n_bins.get(), formula.size() * sizeof(int32_t),
                                         cudaMemcpyDeviceToHost, stream));
        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto marked = std::find(formula.begin(), formula.end(), tenex_numpy::kNoGeometryBins);
        if (marked == formula.end()) return;
        throw std::invalid_argument(
            "no float32 bin width represents the values of the gene in row " +
            std::to_string(marked - formula.begin()) + " of the binned rows: their standard deviation rounds to 0 "
            "or to infinity in float32, or their maximum - minimum exceeds the float32 range; scale the data");
    };
    // The statistics of genes [first, first + count) on the host: minima, maxima and the float32 widths (`widths`:
    // the FSBW-L widths, or the standard deviations).
    const auto host_statistics = [&](const float* widths, int first, int count, std::vector<float>& low,
                                     std::vector<float>& high, std::vector<float>& width) {
        low.resize(static_cast<size_t>(count));
        high.resize(static_cast<size_t>(count));
        width.resize(static_cast<size_t>(count));
        TENEX_CUDA_CHECK(cudaMemcpyAsync(low.data(), mins.get() + first, low.size() * sizeof(float),
                                         cudaMemcpyDeviceToHost, stream));
        TENEX_CUDA_CHECK(cudaMemcpyAsync(high.data(), maxs.get() + first, high.size() * sizeof(float),
                                         cudaMemcpyDeviceToHost, stream));
        TENEX_CUDA_CHECK(cudaMemcpyAsync(width.data(), widths + first, width.size() * sizeof(float),
                                         cudaMemcpyDeviceToHost, stream));
        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    };
    // A gene of genes [first, first + count) with more than one value whose FSBW-L raw bins are not representable
    // (tenex_numpy::raw_bins_representable, the test of every route) stops the run with ValueError. The raw span of
    // such a gene is at least 2^24 (the float32 sum of a floored quotient above 2^24 and 1, or the saturated int32 of
    // an infinite quotient), so only genes of a span that large are tested, from their statistics on the host.
    const auto require_representable_fsbw_l = [&](int largest_span, int first, int count) {
        if (largest_span < static_cast<int>(tenex_numpy::kRawBinLimit)) return;
        std::vector<int32_t> spans(static_cast<size_t>(count));
        TENEX_CUDA_CHECK(cudaMemcpyAsync(spans.data(), raw_spans.get() + first, spans.size() * sizeof(int32_t),
                                         cudaMemcpyDeviceToHost, stream));
        std::vector<float> low, high, width;
        host_statistics(fsbw_l_widths.get(), first, count, low, high, width);
        for (int gene = 0; gene < count; ++gene) {
            if (spans[gene] < static_cast<int>(tenex_numpy::kRawBinLimit)) continue;
            const float origin = low[gene] - options.kp * width[gene];
            if (!tenex_numpy::raw_bins_representable(low[gene], high[gene], origin, width[gene])) {
                throw std::invalid_argument(
                    tenex_numpy::unrepresentable_bins_message("FSBW-L", first + gene, " of the binned rows"));
            }
        }
    };
    // The same test for the origins and widths of FSBW (the origin at the minimum, kp standard deviations wide),
    // FSBW-R (one standard deviation wide from kp standard deviations above the minimum) and FSBW-B and FSBW-T (one
    // standard deviation wide from the minimum and from kp standard deviations above and below it), with the float32
    // operations of their kernels, for every gene.
    const auto require_representable_shifts = [&](int mode) {
        std::vector<float> low, high, deviation;
        host_statistics(stds.get(), 0, n_vars, low, high, deviation);
        const char* method = mode == kFsbw ? "FSBW" : mode == kFsbwR ? "FSBW-R" : mode == kFsbwB ? "FSBW-B" : "FSBW-T";
        for (int gene = 0; gene < n_vars; ++gene) {
            const float minimum = low[gene], maximum = high[gene], spread = deviation[gene];
            bool representable;
            if (mode == kFsbw) {
                representable = tenex_numpy::raw_bins_representable(minimum, maximum, minimum, options.kp * spread);
            } else if (mode == kFsbwR) {
                representable = tenex_numpy::raw_bins_representable(minimum, maximum, minimum + options.kp * spread,
                                                                    spread);
            } else {
                representable = tenex_numpy::raw_bins_representable(minimum, maximum, minimum, spread) &&
                                tenex_numpy::raw_bins_representable(minimum, maximum,
                                                                    minimum + options.kp * spread, spread) &&
                                tenex_numpy::raw_bins_representable(minimum, maximum,
                                                                    minimum - options.kp * spread, spread);
            }
            if (!representable) {
                throw std::invalid_argument(
                    tenex_numpy::unrepresentable_bins_message(method, gene, " of the binned rows"));
            }
        }
    };

    // Dense FSBW-L bins made during the binning (dense rows): 8-bit while every gene occupies at most 255 bins.
    DeviceBuffer<int32_t> n_per_var(n_vars);
    DeviceBuffer<uint8_t> dense_u8;
    bool direct_dense = false;
    int direct_alg = 0;          // the largest number of occupied bins of a gene (bin_max_alg)
    int direct_binned = 0;       // the same after a binning limit

    // An earlier run's final bins start the pipeline after binning (bins_input).
    if (bins_input == nullptr) {
    if (default_fsbw_l) {
        // FSBW-L: the bins of a block of genes go straight to their dense ranks (the occupied raw bins of each gene
        // in increasing order), into 8-bit bins while every gene occupies at most 255 bins, from dense rows (one
        // device copy or chunks of genes) or compressed rows (by groups of genes). So neither the raw bins of all
        // genes nor a second, compact copy of the dense bins are held. The kernels compute the raw bin of a value
        // where they need it (fsbw_l_raw_bin). A gene that occupies more than 255 bins moves the dense bins to 16 bits
        // (above 65,535 to 32 bits), the genes before it widened once; when the wider bins do not fit the device the
        // call stops with BinsDoNotFit before allocating them. A binning limit bins the genes above it again with
        // wider bins from the same block of input. The bins are those of raw bins followed by a dense remap.
        direct_dense = true;
        dense_u8.reset(total);
        int width = 1;
        // The dense bins of genes [0, genes) into `bytes` per bin.
        const auto widen_to = [&](int bytes, int genes) {
            const size_t wider = allocated_bytes({static_cast<size_t>(total) * static_cast<size_t>(bytes)});
            const size_t room = device_room_bytes(wider);
            if (wider > room) {
                throw BinsDoNotFit(call_refusal(
                    "the widening of the dense bins of " + std::to_string(n_vars) + " genes with more than " +
                        std::string(bytes == 2 ? "255" : "65,535") + " occupied bins",
                    wider, room, ""));
            }
            const int64_t done = static_cast<int64_t>(genes) * n_time;
            if (bytes == 2) {
                fsbw_l_bins.reset(total);
                if (done > 0) {
                    widen_dense_kernel<uint8_t, uint16_t><<<launch_grid(done), kBlock, 0, stream>>>(
                        dense_u8.get(), fsbw_l_bins.get(), done);
                }
                dense_u8.release();
                use_u16_fsbw_l = true;
            } else {
                bins.reset(total);
                if (done > 0 && width == 1) {
                    widen_dense_kernel<uint8_t, int32_t><<<launch_grid(done), kBlock, 0, stream>>>(
                        dense_u8.get(), bins.get(), done);
                } else if (done > 0) {
                    widen_dense_kernel<uint16_t, int32_t><<<launch_grid(done), kBlock, 0, stream>>>(
                        fsbw_l_bins.get(), bins.get(), done);
                }
                dense_u8.release();
                fsbw_l_bins.release();
                use_u16_fsbw_l = false;
            }
            TENEX_CUDA_CHECK(cudaGetLastError());
            width = bytes;
        };
        DeviceBuffer<int32_t> block_mapping;
        // The occupied raw bins of genes [first, first + count) and their dense counts; returns the largest count.
        // `input`: their dense rows on the device, or null for the compressed rows.
        const auto occupy = [&](const float* input, int first, int count, int span) {
            TENEX_CUDA_CHECK(cudaMemsetAsync(block_mapping.get(), 0,
                                             static_cast<size_t>(count) * span * sizeof(int32_t), stream));
            if (input != nullptr) {
                const int64_t elements = static_cast<int64_t>(count) * n_time;
                fsbw_l_mark_kernel<<<launch_grid(elements), kBlock, 0, stream>>>(
                    input, fsbw_l_widths.get() + first, mins.get() + first, raw_spans.get() + first,
                    block_mapping.get(), count, n_time, span, options.kp);
            } else {
                csr_fsbw_l_mark_kernel<<<(count + kCsrWarps - 1) / kCsrWarps, kCsrWarps * 32, 0, stream>>>(
                    csr_indptr.get() + first, csr_indices.get(), csr_values.get(), fsbw_l_widths.get() + first,
                    mins.get() + first, raw_spans.get() + first, block_mapping.get(), count, n_time, span, options.kp);
            }
            prefix_occupancy_kernel<<<count, 1, 0, stream>>>(block_mapping.get(), n_per_var.get() + first, count, span);
            TENEX_CUDA_CHECK(cudaGetLastError());
            return maximum_host_range(n_per_var.get() + first, count, stream);
        };
        // The dense bins of `count` genes from `first` (their rows at `input`, or the compressed rows when null).
        const auto assign_dense = [&](const float* input, int first, int count, int span, auto* output) {
            using Bin = std::remove_pointer_t<decltype(output)>;
            if (input != nullptr) {
                const int64_t elements = static_cast<int64_t>(count) * n_time;
                fsbw_l_dense_assign_kernel<Bin><<<launch_grid(elements), kBlock, 0, stream>>>(
                    input, fsbw_l_widths.get() + first, mins.get() + first, raw_spans.get() + first,
                    block_mapping.get(), output, count, n_time, span, options.kp);
            } else {
                const int tiles = static_cast<int>((n_time + kCsrTile - 1) / kCsrTile);
                csr_fsbw_l_dense_assign_kernel<Bin><<<static_cast<unsigned int>(static_cast<int64_t>(count) * tiles),
                                                     kBlock, 0, stream>>>(
                    csr_indptr.get() + first, csr_indices.get(), csr_values.get(), fsbw_l_widths.get() + first,
                    mins.get() + first, raw_spans.get() + first, block_mapping.get(), output, n_time, tiles, span,
                    options.kp);
            }
            TENEX_CUDA_CHECK(cudaGetLastError());
        };
        // The dense bins of genes [first, first + count), whose values are on the device at `input` (null: the
        // compressed rows), in groups of genes whose mapping rows (a flag for each raw bin) the plannable memory
        // holds.
        // (dense rows: the group planned with the route, a chunk or whole_group_genes, unless
        // the hook binning_group_genes sets it for the tests)
        const int planned_group = chunked_fsbw_l ? planned_chunk_genes : whole_group_genes;
        const char* forced_group = tenex_hooks::get("binning_group_genes");
        const bool group_forced = forced_group != nullptr && forced_group[0] != '\0';
        const auto dense_block = [&](const float* input, int first, int count, int span) {
            require_geometry(span);
            require_representable_fsbw_l(span, first, count);
            max_span = std::max(max_span, span);
            const size_t gene_bytes = static_cast<size_t>(span) * sizeof(int32_t);
            const int group = input != nullptr && planned_group > 0 && !group_forced
                ? std::min(count, planned_group) : mapping_group_genes(count, gene_bytes);
            if (block_mapping.size() < static_cast<size_t>(group) * span) {
                block_mapping.reset(static_cast<size_t>(group) * span);
            }
            for (int offset = 0; offset < count; offset += group) {
                const int genes = std::min(group, count - offset);
                const int gene = first + offset;
                const float* values = input == nullptr ? nullptr : input + static_cast<int64_t>(offset) * n_time;
                int dense = occupy(values, gene, genes, span);
                direct_alg = std::max(direct_alg, dense);
                if (binning_limit > 0 && dense > binning_limit) {
                    // The limited raw spans are at most binning_limit, below the span of the group.
                    fsbw_l_limit_kernel<<<launch_grid(genes), kBlock, 0, stream>>>(
                        mins.get() + gene, maxs.get() + gene, n_per_var.get() + gene, fsbw_l_widths.get() + gene,
                        n_bins.get() + gene, raw_spans.get() + gene, genes, options.kp, binning_limit);
                    TENEX_CUDA_CHECK(cudaGetLastError());
                    dense = occupy(values, gene, genes, span);
                }
                direct_binned = std::max(direct_binned, dense);
                if (dense > 65535 && width < 4) widen_to(4, gene);
                else if (dense > 255 && width < 2) widen_to(2, gene);
                const int64_t at = static_cast<int64_t>(gene) * n_time;
                if (width == 1) assign_dense(values, gene, genes, span, dense_u8.get() + at);
                else if (width == 2) assign_dense(values, gene, genes, span, fsbw_l_bins.get() + at);
                else assign_dense(values, gene, genes, span, bins.get() + at);
            }
        };
        if (csr_input) {
            fsbw_l_stats_csr_kernel<<<(n_vars + kCsrWarps - 1) / kCsrWarps, kCsrWarps * 32, 0, stream>>>(
                csr_indptr.get(), csr_indices.get(), csr_values.get(), means.get(), stds.get(), mins.get(),
                maxs.get(), fsbw_l_widths.get(), n_bins.get(), raw_spans.get(), n_vars, n_time, options.kp);
            TENEX_CUDA_CHECK(cudaGetLastError());
            dense_block(nullptr, 0, n_vars, maximum_host_range(raw_spans.get(), n_vars, stream));
        } else if (chunked_fsbw_l) {
            for (int start = 0; start < n_vars; start += kGenesPerChunk) {
                const int count = std::min(kGenesPerChunk, n_vars - start);
                const int64_t elements = static_cast<int64_t>(count) * n_time;
                rows.load(data_chunk.get(), start, count, n_time, stream);
                flag_values(data_chunk.get(), elements);
                launch_fsbw_l_stats(
                    data_chunk.get(), means.get() + start, stds.get() + start,
                    mins.get() + start, maxs.get() + start,
                    fsbw_l_widths.get() + start, n_bins.get() + start,
                    raw_spans.get() + start, count, n_time, options.kp, stream);
                TENEX_CUDA_CHECK(cudaGetLastError());
                // The value flags and the raw spans of the chunk in one synchronization.
                std::vector<int32_t> chunk_spans(static_cast<size_t>(count));
                TENEX_CUDA_CHECK(cudaMemcpyAsync(chunk_spans.data(), raw_spans.get() + start,
                                                 static_cast<size_t>(count) * sizeof(int32_t),
                                                 cudaMemcpyDeviceToHost, stream));
                check_values();
                const int span = *std::max_element(chunk_spans.begin(), chunk_spans.end());
                if (span == tenex_numpy::kNoGeometrySpan) {
                    // A gene without a geometry stops the run after the values of every chunk are checked.
                    for (int later = start + count; later < n_vars; later += kGenesPerChunk) {
                        const int rows_later = std::min(kGenesPerChunk, n_vars - later);
                        rows.load(data_chunk.get(), later, rows_later, n_time, stream);
                        flag_values(data_chunk.get(), static_cast<int64_t>(rows_later) * n_time);
                    }
                    check_values();
                }
                dense_block(data_chunk.get(), start, count, span);
            }
        } else {
            launch_fsbw_l_stats(
                data.get(), means.get(), stds.get(), mins.get(), maxs.get(),
                fsbw_l_widths.get(), n_bins.get(), raw_spans.get(), n_vars, n_time,
                options.kp, stream);
            TENEX_CUDA_CHECK(cudaGetLastError());
            dense_block(data.get(), 0, n_vars, maximum_host_range(raw_spans.get(), n_vars, stream));
        }
        last_binning_plan.dense_bytes = width;
    } else {
        bins.reset(total);
        launch_fsbw_l_stats(
            data.get(), means.get(), stds.get(), mins.get(), maxs.get(),
            fsbw_l_widths.get(), n_bins.get(), raw_spans.get(), n_vars, n_time,
            options.kp, stream);
        TENEX_CUDA_CHECK(cudaGetLastError());
        // The methods whose bins or bin counts follow from the standard deviation need its float32 geometry.
        const int mode = options.binning_mode;
        const bool fixed_count = options.num_bins > 0 && mode != kFsbw && mode != kFsbwR && mode != kFsbwB &&
                                 mode != kFsbwI && mode != kFsbwT;
        if (options.binarization_mode < 0 && mode != kMedian && mode != kQuantile && !fixed_count) {
            require_geometry(maximum_host(raw_spans, n_vars, stream));
            if (mode == kFsbw || mode == kFsbwR || mode == kFsbwB || mode == kFsbwT) require_representable_shifts(mode);
        } else if (options.binarization_mode < 0 && fixed_count && mode != kMedian && mode != kQuantile) {
            // A fixed bin count needs no width, but its edges, quantiles or clusters need the float32 spread.
            std::vector<float> minimum_host(static_cast<size_t>(n_vars));
            std::vector<float> maximum_host_values(static_cast<size_t>(n_vars));
            TENEX_CUDA_CHECK(cudaMemcpyAsync(minimum_host.data(), mins.get(), minimum_host.size() * sizeof(float),
                                             cudaMemcpyDeviceToHost, stream));
            TENEX_CUDA_CHECK(cudaMemcpyAsync(maximum_host_values.data(), maxs.get(),
                                             maximum_host_values.size() * sizeof(float), cudaMemcpyDeviceToHost,
                                             stream));
            TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
            for (int gene = 0; gene < n_vars; ++gene) {
                const float spread = maximum_host_values[gene] - minimum_host[gene];
                if (!(spread <= FLT_MAX)) {
                    throw std::invalid_argument(
                        "the values of the gene in row " + std::to_string(gene) + " of the binned rows span more "
                        "than the float32 range (their maximum - minimum exceeds the largest float32), which no "
                        "fixed bin count represents; scale the data");
                }
            }
        }
    }

    if (default_fsbw_l) {
        // The default CUDA discretizer was completed above. Its raw labels are
        // held in uint16 whenever their observed range permits it.
    } else if (options.binarization_mode >= 0) {
        binary_metadata_kernel<<<launch_grid(n_vars), kBlock, 0, stream>>>(
            n_bins.get(), raw_spans.get(), n_vars);
        if (options.binarization_mode == kBinaryMedian ||
            options.binarization_mode == kBinaryQuantile) {
            DeviceBuffer<float> sorted(input_total);
            cub_segmented_sort_rows(data, sorted, n_vars, n_time, stream);
            DeviceBuffer<double> thresholds(n_vars);
            const double q = options.binarization_mode == kBinaryMedian
                ? 0.5
                : options.quantile;
            quantile_threshold_kernel<<<launch_grid(n_vars), kBlock, 0, stream>>>(
                sorted.get(), thresholds.get(), n_vars, n_time, q);
            binary_assign_kernel<<<launch_grid(input_total), kBlock, 0, stream>>>(
                data.get(), thresholds.get(), bins.get(), input_total, n_time,
                options.binarization_mode);
        } else {
            DeviceBuffer<double> thresholds(options.binarization_mode == kBinaryMean ? n_vars : 0);
            if (options.binarization_mode == kBinaryMean) {
                mean_threshold_kernel<<<n_vars, kBlock, 0, stream>>>(
                    data.get(), thresholds.get(), n_vars, n_time);
            }
            binary_assign_kernel<<<launch_grid(input_total), kBlock, 0, stream>>>(
                data.get(), thresholds.get(), bins.get(), input_total, n_time,
                options.binarization_mode);
        }
    } else if (options.binning_mode == kFsbwB ||
               options.binning_mode == kFsbwT) {
        DeviceBuffer<int32_t> raw_minimum(n_vars);
        const bool tagged = options.binning_mode == kFsbwT;
        fsbw_multi_metadata_kernel<<<launch_grid(n_vars), kBlock, 0, stream>>>(
            stds.get(), mins.get(), maxs.get(), n_bins.get(), raw_spans.get(),
            raw_minimum.get(), n_vars, options.kp, tagged);
        fsbw_multi_assign_kernel<<<launch_grid(input_total), kBlock, 0, stream>>>(
            data.get(), stds.get(), mins.get(), maxs.get(), raw_minimum.get(),
            bins.get(), n_vars, n_time, options.kp, tagged);
    } else if (options.binning_mode == kFsbwI) {
        fsbw_interpolation_metadata_kernel<<<launch_grid(n_vars), kBlock, 0, stream>>>(
            stds.get(), mins.get(), maxs.get(), n_bins.get(), n_vars);
        DeviceBuffer<float> interpolation_values(total);
        DeviceBuffer<float> sorted_interpolation(total);
        DeviceBuffer<int32_t> sorted_ranks(total);
        fsbw_interpolation_values_kernel<<<launch_grid(total), kBlock, 0, stream>>>(
            data.get(), stds.get(), mins.get(), interpolation_values.get(),
            n_vars, n_time);
        cub_segmented_sort_rows(
            interpolation_values, sorted_interpolation, n_vars, work_time, stream);
        interpolation_sorted_ranks_kernel<<<n_vars, 1, 0, stream>>>(
            sorted_interpolation.get(), sorted_ranks.get(), raw_spans.get(),
            n_vars, work_time);
        interpolation_dense_assign_kernel<<<launch_grid(total), kBlock, 0, stream>>>(
            interpolation_values.get(), sorted_interpolation.get(),
            sorted_ranks.get(), bins.get(), n_vars, work_time);
    } else {
        DeviceBuffer<float> origins(n_vars);
        DeviceBuffer<float> widths(n_vars);
        DeviceBuffer<int32_t> raw_minimum(n_vars);
        alternative_metadata_kernel<<<launch_grid(n_vars), kBlock, 0, stream>>>(
            stds.get(), mins.get(), maxs.get(), n_bins.get(), raw_spans.get(),
            origins.get(), widths.get(), raw_minimum.get(), n_vars,
            options.binning_mode, options.num_bins, options.kp);

        const bool fsbq = options.binning_mode == kFsbq ||
            options.binning_mode == kFsbqPercentages;
        if (fsbq ||
            options.binning_mode == kMedian ||
            options.binning_mode == kQuantile) {
            DeviceBuffer<float> sorted(input_total);
            cub_segmented_sort_rows(data, sorted, n_vars, n_time, stream);
            if (fsbq) {
                fsbq_assign_kernel<<<launch_grid(input_total), kBlock, 0, stream>>>(
                    data.get(), sorted.get(), n_bins.get(), bins.get(), n_vars, n_time,
                    options.binning_mode == kFsbqPercentages);
            } else {
                DeviceBuffer<double> thresholds(n_vars);
                const double q = options.binning_mode == kMedian ? 0.5 : options.quantile;
                quantile_threshold_kernel<<<launch_grid(n_vars), kBlock, 0, stream>>>(
                    sorted.get(), thresholds.get(), n_vars, n_time, q);
                alternative_assign_kernel<<<launch_grid(input_total), kBlock, 0, stream>>>(
                    data.get(), mins.get(), maxs.get(), origins.get(), widths.get(),
                    raw_minimum.get(), n_bins.get(), thresholds.get(), bins.get(),
                    n_vars, n_time, options.binning_mode);
            }
        } else if (options.binning_mode == kKMeans) {
            const int maximum_bins = maximum_host(n_bins, n_vars, stream);
            if (maximum_bins > n_time) {
                throw std::invalid_argument(
                    "k-means takes at most one cluster for each value: " + std::to_string(maximum_bins) +
                    " clusters exceed the " + std::to_string(n_time) + " values of a gene");
            }
            const int64_t center_count = static_cast<int64_t>(n_vars) * maximum_bins;
            DeviceBuffer<float> centers(center_count);
            DeviceBuffer<float> center_sums(center_count);
            DeviceBuffer<int32_t> center_counts(center_count);
            DeviceBuffer<float> closest(input_total);
            tenex_stack::note_launch(tenex_stack::groups::kNativeKmeans);
            native_kmeans_kernel<<<n_vars, 1, 0, stream>>>(
                data.get(), n_bins.get(), centers.get(), center_sums.get(),
                center_counts.get(), closest.get(), bins.get(), n_vars,
                n_time, maximum_bins);
        } else {
            alternative_assign_kernel<<<launch_grid(input_total), kBlock, 0, stream>>>(
                data.get(), mins.get(), maxs.get(), origins.get(), widths.get(),
                raw_minimum.get(), n_bins.get(), nullptr, bins.get(),
                n_vars, n_time, options.binning_mode);
        }
    }
    TENEX_CUDA_CHECK(cudaGetLastError());
    if (!default_fsbw_l) max_span = maximum_host(raw_spans, n_vars, stream, options.device_workflow);
    }
    timer.stop(stream, "binning");
    if (binning_limit == 0 || direct_dense) {
        // no second assignment reads the input: its copies go before the bin mapping is allocated
        data.release();
        data_chunk.release();
    }

    timer.start(stream);
    // Replaces the raw bins of every gene (the other discretizers: int32) with dense ranks of the occupied bins, in
    // groups of genes whose mapping rows (a flag for each raw bin) the plannable memory holds, and returns the largest
    // number of occupied bins.
    const auto dense_remap = [&]() {
        const size_t gene_bytes = static_cast<size_t>(std::max(max_span, 1)) * sizeof(int32_t);
        const int group = mapping_group_genes(n_vars, gene_bytes);
        DeviceBuffer<int32_t> mapping(static_cast<size_t>(group) * std::max(max_span, 1));
        int largest = 0;
        for (int first = 0; first < n_vars; first += group) {
            const int genes = std::min(group, n_vars - first);
            const int64_t elements = static_cast<int64_t>(genes) * row_length;
            int32_t* rows_bins = bins.get() + static_cast<int64_t>(first) * row_length;
            TENEX_CUDA_CHECK(cudaMemsetAsync(mapping.get(), 0, static_cast<size_t>(genes) * gene_bytes, stream));
            mark_occupancy_kernel<int32_t><<<launch_grid(elements), kBlock, 0, stream>>>(
                rows_bins, mapping.get(), elements, row_length, max_span);
            prefix_occupancy_kernel<<<genes, 1, 0, stream>>>(mapping.get(), n_per_var.get() + first, genes, max_span);
            apply_dense_mapping_kernel<int32_t><<<launch_grid(elements), kBlock, 0, stream>>>(
                rows_bins, mapping.get(), elements, row_length, max_span);
            TENEX_CUDA_CHECK(cudaGetLastError());
            largest = std::max(largest, maximum_host_range(n_per_var.get() + first, genes, stream));
        }
        return largest;
    };
    bool borrow_input_bins = false;
    if (direct_dense) {
        result.bin_max_alg = direct_alg;        // the dense bins were made during the binning
    } else if (bins_input == nullptr) {
        result.bin_max_alg = dense_remap();
    } else {
        // The bins are already dense and final (uint8), with their bin counts
        // and the bin_max_alg of the run that made them, which sets the kernel
        // geometry. With at most 255 bins for every gene (the compact bins of
        // the stages below) and no output of the bins, the caller's bins are
        // read in place: every later stage only reads them (the surrogate
        // passes write shifted copies). Otherwise they enter as the uint16
        // FSBW-L bins.
        TENEX_CUDA_CHECK(cudaMemcpyAsync(
            n_per_var.get(), bins_input->n_per_var,
            static_cast<size_t>(n_vars) * sizeof(int32_t),
            cudaMemcpyDeviceToDevice, stream));
        result.bin_max_alg = bins_input->bin_max_alg;
        borrow_input_bins = !options.return_bins && !bins_input->wide &&
            maximum_host(n_per_var, n_vars, stream) <= 255;
        if (bins_input->wide) {
            // uint16 bins (more than 255 bins in the run) are read in place as the uint16 FSBW-L bins
            use_u16_fsbw_l = true;
            fsbw_l_bins.borrow(reinterpret_cast<uint16_t*>(const_cast<uint8_t*>(bins_input->bins)),
                               static_cast<size_t>(total));
        } else if (!borrow_input_bins) {
            use_u16_fsbw_l = true;
            fsbw_l_bins.reset(total);
            widen_bins_kernel<<<launch_grid(total), kBlock, 0, stream>>>(
                bins_input->bins, fsbw_l_bins.get(), total);
            TENEX_CUDA_CHECK(cudaGetLastError());
        }
    }
    timer.stop(stream, "dense_remap");

    // Largest number of bins of a gene after binning, before coarsening.
    // A binning limit (FSBW-L only) was applied during the binning.
    const int b_binned = direct_dense ? direct_binned : result.bin_max_alg;
    if (options.stop_after_binning) {
        // The binned rows before coarsening, for run_pipeline_multi: the dense
        // raw bins (uint8, uint16 or int32), their counts and the largest counts.
        result.bin_max_binned = b_binned;
        result.device = options.device;
        result.raw_bins_device = dense_u8.size() > 0
            ? dense_u8.share(options.device)
            : use_u16_fsbw_l ? fsbw_l_bins.share(options.device) : bins.share(options.device);
        result.n_per_var_device = n_per_var.share(options.device);
        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
        timer.collect(result.timings);
        result.timings["total"] = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - wall_start).count();
        return result;
    }

    // Preprocessing storage is no longer needed after the compact binned
    // representation has been created. Releasing it here is important for
    // exact mode, whose overflow histograms use the recovered device memory.
    data.release();
    data_chunk.release();
    csr_indptr.release();
    csr_indices.release();
    csr_values.release();
    means.release();
    stds.release();
    fsbw_l_widths.release();
    mins.release();
    maxs.release();
    n_bins.release();
    raw_spans.release();

    cudaDeviceProp properties{};
    TENEX_CUDA_CHECK(cudaGetDeviceProperties(&properties, options.device));
    const int64_t effective_samples = series_effective_samples(options, work_time, n_components);
    int adaptive_block_size = 128;
    while (adaptive_block_size < effective_samples &&
           adaptive_block_size < kMaximumBlock) {
        adaptive_block_size <<= 1;
    }
    const size_t shared_limit = device_shared_limit(properties);
    int full_block_size = adaptive_block_size;
    // The kernel follows from bin_max_alg in every mode, so a bin limit or
    // coarsening does not change it.
    const int64_t full_reduction_work =
        2LL * result.bin_max_alg * result.bin_max_alg;
    while (full_block_size < full_reduction_work &&
           full_block_size < kMaximumBlock) {
        full_block_size <<= 1;
    }
    const int full_warps = full_block_size / 32;
    const int64_t raw_cube = static_cast<int64_t>(result.bin_max_alg) *
        result.bin_max_alg * result.bin_max_alg;
    // The layout (Full-SMEM or Adaptive-SMEM) sets the order of the TE sums: it follows kOrderSharedBytes on every
    // GPU (a GPU with less shared memory keeps the counts of the Full-SMEM order in a global workspace).
    const bool use_full_smem = raw_cube <= 65536 &&
        pair_shared_bytes(result.bin_max_alg, result.bin_max_alg, full_warps) <=
            kOrderSharedBytes;
    const int te_block_size = use_full_smem
        ? full_block_size
        : adaptive_block_size;
    // The established exact overflow kernel also expands the block for the
    // two b_max^2 marginal reductions. Keeping that launch geometry is
    // required for the same floating-point reduction order.
    const int gmem_block_size = full_block_size;
    const int warps = te_block_size / 32;
    const int device_safe = safe_bin_count(shared_limit, warps);
    const int coarsening_limit = !options.coarsening
        ? 0
        : (options.bin_max_fix > 0 ? options.bin_max_fix : device_safe);
    if (coarsening_limit < 0) {
        throw std::invalid_argument("bin_max_fix must be positive when specified");
    }
    result.bin_max_dev = device_safe;

    timer.start(stream);
    if (coarsening_limit > 0 && b_binned > coarsening_limit) {
        if (dense_u8.size() > 0) {
            coarsen_kernel<uint8_t><<<launch_grid(total), kBlock, 0, stream>>>(
                dense_u8.get(), n_per_var.get(), total, row_length, coarsening_limit);
        } else if (use_u16_fsbw_l) {
            coarsen_kernel<uint16_t><<<launch_grid(total), kBlock, 0, stream>>>(
                fsbw_l_bins.get(), n_per_var.get(), total, row_length,
                coarsening_limit);
        } else {
            coarsen_kernel<int32_t><<<launch_grid(total), kBlock, 0, stream>>>(
                bins.get(), n_per_var.get(), total, row_length, coarsening_limit);
        }
        update_bin_counts_kernel<<<launch_grid(n_vars), kBlock, 0, stream>>>(
            n_per_var.get(), n_vars, coarsening_limit);
        TENEX_CUDA_CHECK(cudaGetLastError());
    }
    result.bin_max = maximum_host(n_per_var, n_vars, stream);
    // The shift of the pooled test: the given one, or the default of one series from the series length and the bins
    // (default_mirror); several series rotate their sources.
    const bool mirror = options.series_shift != nullptr ? false
        : (options.mirror_auto ? default_mirror(work_time, result.bin_max) : options.mirror);
    if (options.compute_network && options.n_surrogates > 0 && options.mirror_auto) {
        result.timings["pooled_mirror"] = mirror ? 1.0 : 0.0;
    }
    // (the uint16 bins of a tile of a run with more than 255 bins stay uint16, as in that run)
    const bool use_compact_bins = result.bin_max <= 255 && !(bins_input != nullptr && bins_input->wide);
    DeviceBuffer<uint8_t> compact_bins;
    if (use_compact_bins && borrow_input_bins) {
        compact_bins.borrow(const_cast<uint8_t*>(bins_input->bins), static_cast<size_t>(total));
    } else if (use_compact_bins && dense_u8.size() > 0) {
        compact_bins = std::move(dense_u8);     // the 8-bit dense bins of the binning are the compact bins
    } else if (use_compact_bins) {
        compact_bins.reset(total);
        if (use_u16_fsbw_l) {
            compact_bins_kernel<uint16_t><<<
                launch_grid(total), kBlock, 0, stream>>>(
                fsbw_l_bins.get(), compact_bins.get(), total);
        } else {
            compact_bins_kernel<int32_t><<<
                launch_grid(total), kBlock, 0, stream>>>(
                bins.get(), compact_bins.get(), total);
        }
        TENEX_CUDA_CHECK(cudaGetLastError());
    }
    if (options.return_bins && !options.device_outputs) {
        // The final bins in the narrowest exact type: the 8-bit compact copy or the 16-bit FSBW-L bins as they
        // are, and 32-bit bins narrowed to 16 bits when their values allow it, in one copy when the plannable
        // memory holds it, else in chunks of what it holds.
        if (use_compact_bins) {
            result.bin_arrs_u8.resize(static_cast<size_t>(total));
            TENEX_CUDA_CHECK(cudaMemcpyAsync(
                result.bin_arrs_u8.data(), compact_bins.get(), static_cast<size_t>(total),
                cudaMemcpyDeviceToHost, stream));
        } else if (use_u16_fsbw_l) {
            result.bin_arrs_u16.resize(static_cast<size_t>(total));
            TENEX_CUDA_CHECK(cudaMemcpyAsync(
                result.bin_arrs_u16.data(), fsbw_l_bins.get(),
                static_cast<size_t>(total) * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        } else if (result.bin_max <= 65535) {
            const int64_t kChunk = narrowing_chunk(total);
            result.bin_arrs_u16.resize(static_cast<size_t>(total));
            DeviceBuffer<uint16_t> narrow(static_cast<size_t>(std::min<int64_t>(total, kChunk)));
            for (int64_t start = 0; start < total; start += kChunk) {
                const int64_t count = std::min<int64_t>(kChunk, total - start);
                narrow_bins_kernel<<<launch_grid(count), kBlock, 0, stream>>>(
                    bins.get() + start, narrow.get(), count);
                TENEX_CUDA_CHECK(cudaGetLastError());
                TENEX_CUDA_CHECK(cudaMemcpyAsync(
                    result.bin_arrs_u16.data() + start, narrow.get(),
                    static_cast<size_t>(count) * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
        } else {
            result.bin_arrs.resize(static_cast<size_t>(total));
            TENEX_CUDA_CHECK(cudaMemcpyAsync(
                result.bin_arrs.data(), bins.get(), static_cast<size_t>(total) * sizeof(int32_t),
                cudaMemcpyDeviceToHost, stream));
        }
        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    timer.stop(stream, "coarsening");
    if (use_compact_bins) {
        // Recover the raw-bin storage before pair values and the final TE
        // matrix are allocated. This keeps atlas-scale inputs within 11 GiB.
        fsbw_l_bins.release();
        bins.release();
    }
    if (!options.series_starts.empty()) {
        // Several series: the TE stage (and the network) of the lag pairs within the series (run_series_pairs).
        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
        timer.collect(result.timings);
        DeviceBuffer<uint8_t> no_compact;
        DeviceBuffer<uint16_t> no_wide16;
        DeviceBuffer<int32_t> no_wide32;
        Result series = run_series_pairs(
            result, options, n_vars, work_time, n_components, use_compact_bins ? compact_bins : no_compact,
            !use_compact_bins && use_u16_fsbw_l ? fsbw_l_bins : no_wide16,
            !use_compact_bins && !use_u16_fsbw_l ? bins : no_wide32, n_per_var, stream);
        series.timings["total"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();
        return series;
    }

    timer.start(stream);
    TeExecutionPlan te_plan;
    if (options.device_workflow) {
        // A uniform launch is sized by a single maximum rather than downloading
        // the bin count of every variable to build a host-side pair schedule.
        const size_t bytes = pair_shared_bytes(result.bin_max, result.bin_max, warps);
        if (bytes > kOrderSharedBytes) {
            throw std::runtime_error("the CUDA workflow needs histogram coarsening or a smaller bin_max_fix "
                                     "for a device-only pair schedule");
        }
        te_plan.implicit_all_smem = true;
        te_plan.use_full_smem = use_full_smem;
        te_plan.global_bins = result.bin_max;
        te_plan.n_pairs = n_pairs;
        te_plan.smem_bytes = bytes;
        te_plan.shared_limit = shared_limit;
        te_plan.warps = warps;
        // The bin counts stay on the device; the kernel that clears the pairs of one-bin genes reads them there.
        te_plan.one_bin_genes = true;
    } else {
        std::vector<int32_t> n_per_var_host(n_vars);
        TENEX_CUDA_CHECK(cudaMemcpyAsync(
            n_per_var_host.data(), n_per_var.get(),
            static_cast<size_t>(n_vars) * sizeof(int32_t),
            cudaMemcpyDeviceToHost, stream));
        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
        // A TE stage that does not fit the device memory beside these bins runs in tiles of genes from the final bins in
        // host memory (run_host_tiles), with the values of this stage.
        if (bins_input == nullptr && !options.compute_network && !options.stop_after_binning &&
            options.observed_matrix == nullptr) {
            HostBinsView view;
            view.wide = !use_compact_bins;
            view.n_per_var = n_per_var_host.data();
            view.n_vars = n_vars;
            view.n_time = work_time;
            view.n_components = n_components;
            view.bin_max_alg = result.bin_max_alg;
            view.bin_max = result.bin_max;
            view.tau = options.tau;
            const size_t resident = static_cast<size_t>(total) * (use_compact_bins ? 1 : (use_u16_fsbw_l ? 2 : 4));
            if (!te_stage_fits(view, options, resident)) {
                if (result.bin_max > 65535) {
                    throw std::invalid_argument("a gene has more than 65,535 bins; the histogram of one of its pairs "
                                                "exceeds the memory of any device");
                }
                // the final bins go to host memory (as the host output of the bins when that was made above)
                if (use_compact_bins && result.bin_arrs_u8.empty()) {
                    result.bin_arrs_u8.resize(static_cast<size_t>(total));
                    TENEX_CUDA_CHECK(cudaMemcpyAsync(result.bin_arrs_u8.data(), compact_bins.get(),
                                                     static_cast<size_t>(total), cudaMemcpyDeviceToHost, stream));
                } else if (!use_compact_bins && use_u16_fsbw_l && result.bin_arrs_u16.empty()) {
                    result.bin_arrs_u16.resize(static_cast<size_t>(total));
                    TENEX_CUDA_CHECK(cudaMemcpyAsync(result.bin_arrs_u16.data(), fsbw_l_bins.get(),
                                                     static_cast<size_t>(total) * sizeof(uint16_t),
                                                     cudaMemcpyDeviceToHost, stream));
                } else if (!use_compact_bins && !use_u16_fsbw_l && result.bin_arrs_u16.empty()) {
                    const int64_t chunk = narrowing_chunk(total);
                    result.bin_arrs_u16.resize(static_cast<size_t>(total));
                    DeviceBuffer<uint16_t> narrow(static_cast<size_t>(std::min<int64_t>(total, chunk)));
                    for (int64_t start = 0; start < total; start += chunk) {
                        const int64_t count = std::min<int64_t>(chunk, total - start);
                        narrow_bins_kernel<<<launch_grid(count), kBlock, 0, stream>>>(bins.get() + start, narrow.get(),
                                                                                        count);
                        TENEX_CUDA_CHECK(cudaGetLastError());
                        TENEX_CUDA_CHECK(cudaMemcpyAsync(result.bin_arrs_u16.data() + start, narrow.get(),
                                                         static_cast<size_t>(count) * sizeof(uint16_t),
                                                         cudaMemcpyDeviceToHost, stream));
                        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
                    }
                }
                // the samples of every gene outside its most frequent bin (the position lists of the tiles)
                std::vector<int64_t> others_host;
                if (use_compact_bins) {
                    DeviceBuffer<int32_t> dominant(static_cast<size_t>(n_vars));
                    DeviceBuffer<int64_t> others(static_cast<size_t>(n_vars));
                    dominant_bin_kernel<uint8_t><<<n_vars, kBlock, result.bin_max * sizeof(int32_t), stream>>>(
                        compact_bins.get(), n_per_var.get(), row_length, effective_samples, dominant.get(), others.get());
                    TENEX_CUDA_CHECK(cudaGetLastError());
                    others_host.resize(static_cast<size_t>(n_vars));
                    TENEX_CUDA_CHECK(cudaMemcpyAsync(others_host.data(), others.get(), others_host.size() * sizeof(int64_t),
                                                     cudaMemcpyDeviceToHost, stream));
                    view.others = others_host.data();
                }
                TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
                result.bin_arrs.clear();
                result.bin_arrs.shrink_to_fit();
                compact_bins.release();
                fsbw_l_bins.release();
                bins.release();
                n_per_var.release();
                timer.stop(stream, "planning");
                TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
                timer.collect(result.timings);
                // (the tiles hold the device alone: the other buffers and the stream of the binning stage end first, so
                // that this route takes no more device memory than the route of blocks of genes, whose binning ends
                // before its tiles)
                cell_order.release();
                data.release();
                source_ids.release();
                value_flags.release();
                csr_indptr.release();
                csr_indices.release();
                csr_values.release();
                means.release();
                stds.release();
                mins.release();
                maxs.release();
                fsbw_l_widths.release();
                n_bins.release();
                raw_spans.release();
                data_chunk.release();
                stream_guard.end();
                view.bins = use_compact_bins ? result.bin_arrs_u8.data()
                                             : reinterpret_cast<const uint8_t*>(result.bin_arrs_u16.data());
                run_host_tiles(view, options, {options.device}, result);
                result.device = options.device;
                result.timings["statistics"] = 0.0;
                result.timings["surrogate"] = 0.0;
                result.timings["fdr"] = 0.0;
                result.timings["dpi"] = 0.0;
                if (options.return_bins) {
                    result.n_per_var = n_per_var_host;
                } else {
                    result.bin_arrs_u8.clear();
                    result.bin_arrs_u8.shrink_to_fit();
                    result.bin_arrs_u16.clear();
                    result.bin_arrs_u16.shrink_to_fit();
                }
                result.timings["total"] = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - wall_start).count();
                return result;
            }
        }
        // A mixed plan runs by classes when the class execution's exactness and layout conditions hold for the
        // whole run (8-bit bins with at most 255 values, at most 2^24 samples, both replayed blocks supported); the
        // parts whose layout exceeds the shared memory run in a global workspace.
        int replay_P = 0;
        int replay_J = 0;
        // The bins of a tile of a larger run (bins_input->plan_bins) take the plan of that run.
        const int plan_maximum = std::max(result.bin_max, bins_input != nullptr ? bins_input->plan_bins : 0);
        const bool mixed_classes = !established_histogram_kernels() && effective_samples > 0 &&
            effective_samples <= kClassExactLimit && plan_maximum <= 255 &&
            replay_geometry(te_block_size, replay_P, replay_J) && replay_geometry(gmem_block_size, replay_P, replay_J);
        te_plan = build_te_plan(
            n_per_var_host, n_vars, options.sources, n_pairs,
            shared_limit, warps, use_full_smem, stream, mixed_classes, {static_cast<size_t>(n_pairs) * sizeof(float)},
            plan_maximum);
    }
    result.shared_memory_pairs = static_cast<int64_t>(
        te_plan.implicit_all_smem
            ? n_pairs
            : te_plan.smem_pair_count);
    result.global_memory_pairs = te_plan.implicit_all_smem ? 0 : te_plan.gmem_pair_count;
    timer.stop(stream, "planning");

    timer.start(stream);
    {
        // The TE values of the pairs and, with a network, their p-values, which do not split: refused before they are
        // made when the device cannot hold them (in the wording of the call, with what it holds).
        std::vector<size_t> values{static_cast<size_t>(n_pairs) * sizeof(float)};
        if (options.compute_network) values.push_back(static_cast<size_t>(n_pairs) * sizeof(float));
        const size_t need = allocated_bytes(values);
        const size_t room = device_room_bytes(need);
        if (need > room) {
            throw RefusedArgument(
                call_refusal("the TE values of " + std::to_string(n_pairs) + " gene pairs", need, room,
                             options.compute_network ? " (the values and their p-values)" : "") +
                "; free device memory or use a GPU with more memory");
        }
    }
    DeviceBuffer<float> pair_te(n_pairs);
    bool class_execution = false;
    last_class_plan = ClassPlanStats{};
    if (options.observed_matrix != nullptr) {
        // The observed TE of these bins is given (the matrix of the run that made them): no TE pass.
        gather_pair_te_kernel<<<launch_grid(n_pairs), kBlock, 0, stream>>>(
            options.observed_matrix, pair_te.get(), source_ids.get(), n_vars, n_sources, n_pairs);
        TENEX_CUDA_CHECK(cudaGetLastError());
        clear_one_bin_pairs(te_plan, n_per_var.get(), source_ids.get(), pair_te.get(), n_vars, n_sources, 0, n_vars,
                            0, stream);
    } else if (use_compact_bins) {
        class_execution = launch_te_plan(
            te_plan, compact_bins.get(), n_per_var.get(), source_ids.get(),
            pair_te.get(), n_vars, work_time, n_components, options.tau,
            n_sources, te_block_size, gmem_block_size, stream);
    } else if (use_u16_fsbw_l) {
        class_execution = launch_te_plan(
            te_plan, fsbw_l_bins.get(), n_per_var.get(), source_ids.get(),
            pair_te.get(), n_vars, work_time, n_components, options.tau,
            n_sources, te_block_size, gmem_block_size, stream);
    } else {
        class_execution = launch_te_plan(
            te_plan, bins.get(), n_per_var.get(), source_ids.get(), pair_te.get(),
            n_vars, work_time, n_components, options.tau, n_sources,
            te_block_size, gmem_block_size, stream);
    }
    result.timings["te_class_execution"] = class_execution ? 1.0 : 0.0;
    timer.stop(stream, "te");
    result.device = options.device;
    // Releases the bins once no stage needs them. With device outputs and
    // return_bins, the final bins and the bin counts leave with the result.
    auto retire_bins = [&]() {
        if (options.device_outputs && options.return_bins && result.bins_device.empty()) {
            if (use_compact_bins) {
                result.bins_device = compact_bins.share(options.device);
            } else if (use_u16_fsbw_l) {
                result.bins_device = fsbw_l_bins.share(options.device);
            } else {
                result.bins_device = bins.share(options.device);
            }
            result.n_per_var_device = n_per_var.share(options.device);
        }
        compact_bins.release();
        fsbw_l_bins.release();
        bins.release();
        n_per_var.release();
    };
    DeviceBuffer<float> te_matrix;
    if (!options.compute_network) {
        te_plan.release_workspaces();
        retire_bins();

        timer.start(stream);
        if (options.return_te) {
            te_matrix.reset(static_cast<size_t>(n_vars) * n_vars);
            TENEX_CUDA_CHECK(cudaMemsetAsync(
                te_matrix.get(), 0,
                static_cast<size_t>(n_vars) * n_vars * sizeof(float), stream));
            assemble_te_kernel<<<launch_grid(n_pairs), kBlock, 0, stream>>>(
                pair_te.get(), te_matrix.get(), source_ids.get(), n_vars,
                n_sources, n_pairs);
            TENEX_CUDA_CHECK(cudaGetLastError());
        }
        timer.stop(stream, "assembly");

        result.timings["statistics"] = 0.0;
        result.timings["surrogate"] = 0.0;
        result.timings["fdr"] = 0.0;
        result.timings["dpi"] = 0.0;
        timer.start(stream);
        if (options.return_pair_te && options.pair_te_device) {
            result.te_pairs_device = pair_te.share(options.device);
        } else if (options.return_pair_te) {
            result.te_pairs.resize(static_cast<size_t>(n_pairs));
            TENEX_CUDA_CHECK(cudaMemcpyAsync(
                result.te_pairs.data(), pair_te.get(),
                result.te_pairs.size() * sizeof(float),
                cudaMemcpyDeviceToHost, stream));
        }
        if (options.return_te && options.device_outputs) {
            result.te_matrix_device = te_matrix.share(options.device);
        } else if (options.return_te) {
            result.te_matrix.resize(static_cast<size_t>(n_vars) * n_vars);
            TENEX_CUDA_CHECK(cudaMemcpyAsync(
                result.te_matrix.data(), te_matrix.get(),
                result.te_matrix.size() * sizeof(float),
                cudaMemcpyDeviceToHost, stream));
        }
        timer.stop(stream, "finalize");
        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
        timer.collect(result.timings);
        result.timings["total"] = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - wall_start).count();
        return result;
    }
    DeviceBuffer<float> pvalues(n_pairs);
    DeviceBuffer<float> mean_surrogate;
    DeviceBuffer<float> std_surrogate;
    DeviceBuffer<float> effective;
    DeviceBuffer<float> mean_surrogate_matrix;
    DeviceBuffer<float> std_surrogate_matrix;
    DeviceBuffer<float> effective_matrix;
    DeviceBuffer<float> pvalue_matrix;
    // The effective TE of the pooled test, the values of the edges (set by the test below).
    const float* score_values = nullptr;
    // Streamed pooled test: host copies of the per-pair outputs (filled only in that mode), in one host
    // allocation (observed TE, mean and std when the dense outputs are requested, effective TE, p-values; n_pairs
    // floats each).
    bool streamed_surrogates = false;
    std::unique_ptr<PlainHostArray> streamed_host;
    float* host_te = nullptr;
    float* host_mean = nullptr;
    float* host_std = nullptr;
    float* host_effective = nullptr;
    float* host_pvalues = nullptr;

    {
        // The pooled surrogate test: a run with a network has surrogates (checked at the start).
        if (options.n_surrogates < 3 || options.n_surrogates > 1024) {
            throw std::invalid_argument("native pooled null needs 3 to 1024 surrogates");
        }
        if (options.n_strata < 1) {
            throw std::invalid_argument("n_strata must be positive");
        }
        // The tail cells of every stratum (kTailCells + 1 counters of 8 bytes, 32 KiB) are kept on the device and on
        // the host, so 1024 strata take 32 MiB on each (the bound of tenex.inference.surrogate_testing).
        if (options.n_strata > 1024) {
            throw std::invalid_argument("n_strata must be at most 1024");
        }
        // With n_surrogates at or above the number of source rotations the test uses every rotation once.
        const int n_surrogates_used = series_surrogates_used(options, mirror, options.n_surrogates, work_time);
        // the offsets of the shifts of several series (shift_sources)
        DeviceBuffer<int32_t> series_scratch;
        // Fewer than 3 rotations (at most 3 time points) allow no leave-one-out standardization: no pair is valid.
        const int min_distinct_used = n_surrogates_used < 3 ? 3 : options.min_distinct;
        const int64_t n_null = n_pairs * static_cast<int64_t>(n_surrogates_used);
        {
            // The in-memory path holds the pair-major store (4 bytes for each null value), about 72 bytes for every
            // pair (keys, statistics, outputs) and the null values of its largest stratum twice with the workspace
            // of their sort (8 bytes each for the values, their sorted copy and the sort, at most a sort chunk). The
            // strata are known before the surrogates: the pairs of each stratum follow from the sparsity of the genes
            // (counted as the streamed path counts them), so the largest stratum is the one of the data, not a tenth
            // of the pairs. The streamed path is taken when that does not fit in the device memory that is plannable
            // now (the test hook native_pooled_streamed=1 / 0 forces it on / off).
            uint64_t largest_stratum_pairs = 0;
            {
                DeviceBuffer<double> gene_sparsity(n_vars);
                if (use_compact_bins) {
                    bin_sparsity_kernel<uint8_t><<<n_vars, kBlock,
                        static_cast<size_t>(result.bin_max) * sizeof(int32_t), stream>>>(
                        compact_bins.get(), n_per_var.get(), gene_sparsity.get(), n_vars, work_time, n_components,
                        result.bin_max);
                } else if (use_u16_fsbw_l) {
                    bin_sparsity_kernel<uint16_t><<<n_vars, kBlock,
                        static_cast<size_t>(result.bin_max) * sizeof(int32_t), stream>>>(
                        fsbw_l_bins.get(), n_per_var.get(), gene_sparsity.get(), n_vars, work_time, n_components,
                        result.bin_max);
                } else {
                    bin_sparsity_kernel<int32_t><<<n_vars, kBlock,
                        static_cast<size_t>(result.bin_max) * sizeof(int32_t), stream>>>(
                        bins.get(), n_per_var.get(), gene_sparsity.get(), n_vars, work_time, n_components,
                        result.bin_max);
                }
                TENEX_CUDA_CHECK(cudaGetLastError());
                std::vector<double> gene_sparsity_host(n_vars);
                TENEX_CUDA_CHECK(cudaMemcpyAsync(gene_sparsity_host.data(), gene_sparsity.get(),
                                                 n_vars * sizeof(double), cudaMemcpyDeviceToHost, stream));
                TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<double> lower_values;
                std::vector<double> upper_values;
                quantile_edge_values(gene_sparsity_host, options.sources, n_pairs, options.n_strata, lower_values,
                                     upper_values);
                DeviceBuffer<double> edge_inputs(2 * static_cast<size_t>(options.n_strata + 1));
                TENEX_CUDA_CHECK(cudaMemcpyAsync(edge_inputs.get(), lower_values.data(),
                                                 (options.n_strata + 1) * sizeof(double), cudaMemcpyHostToDevice,
                                                 stream));
                TENEX_CUDA_CHECK(cudaMemcpyAsync(edge_inputs.get() + options.n_strata + 1, upper_values.data(),
                                                 (options.n_strata + 1) * sizeof(double), cudaMemcpyHostToDevice,
                                                 stream));
                DeviceBuffer<double> edges(options.n_strata + 1);
                quantile_edges_from_values_kernel<<<1, 1, 0, stream>>>(
                    edge_inputs.get(), edge_inputs.get() + options.n_strata + 1, edges.get(), n_pairs,
                    options.n_strata);
                DeviceBuffer<unsigned long long> counts(options.n_strata);
                TENEX_CUDA_CHECK(cudaMemsetAsync(counts.get(), 0, options.n_strata * sizeof(unsigned long long),
                                                 stream));
                const size_t shared = static_cast<size_t>(options.n_strata) * sizeof(unsigned int);
                const bool in_shared = shared <= 48 * 1024;
                count_strata_kernel<<<launch_grid(n_pairs), kBlock, in_shared ? shared : 0, stream>>>(
                    gene_sparsity.get(), edges.get(), source_ids.get(), n_vars, n_sources, n_pairs, options.n_strata,
                    in_shared, counts.get());
                TENEX_CUDA_CHECK(cudaGetLastError());
                std::vector<unsigned long long> counts_host(options.n_strata);
                TENEX_CUDA_CHECK(cudaMemcpyAsync(counts_host.data(), counts.get(),
                                                 options.n_strata * sizeof(unsigned long long), cudaMemcpyDeviceToHost,
                                                 stream));
                TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
                largest_stratum_pairs = *std::max_element(counts_host.begin(), counts_host.end());
            }
            // The in-memory test when its arrays fit in the memory that is plannable now (the same bits as the
            // streamed test). (The test hook native_pooled_free_bytes sets the memory of this decision.)
            const double largest_null = static_cast<double>(largest_stratum_pairs) * n_surrogates_used;
            // The surrogate passes hold the rotation offsets (4 bytes per gene and surrogate), the bin counts of the
            // 2 n rows, the rotated sources (one row of bins for each gene), the TE of one pass and the store; the
            // strata and the statistics that follow hold the store with the arrays of the pairs (the keys and their
            // sorted copy, the strata, the three result arrays, the z-scores, means and sums of squares, the valid
            // flags, the pairs beyond the pooled null), the pooled null of the largest stratum with its sorted copy
            // and the space of its sort.
            const size_t pairs = static_cast<size_t>(n_pairs);
            const size_t bin_bytes = use_compact_bins ? 1 : (use_u16_fsbw_l ? 2 : 4);
            const size_t null_values = static_cast<size_t>(std::min(largest_null, 1.8e19 / 16));
            const std::vector<size_t> surrogate_passes{
                static_cast<size_t>(n_surrogates_used) * n_vars * sizeof(int32_t), 2 * static_cast<size_t>(n_vars) *
                sizeof(int32_t), static_cast<size_t>(total) * bin_bytes, pairs * sizeof(float),
                static_cast<size_t>(n_null) * sizeof(float)};
            // With the dense outputs (return_te) the four statistics matrices of n x n floats are allocated beside
            // the store and the arrays of the ranking at the end of the statistics, and the TE matrix after the
            // store is released; the streamed test puts them together on the host instead.
            const size_t dense = options.return_te ? static_cast<size_t>(n_vars) * n_vars * sizeof(float) : 0;
            std::vector<size_t> statistics{static_cast<size_t>(n_null) * sizeof(float), pairs * sizeof(double),
                                           pairs * sizeof(double), pairs * sizeof(int32_t)};
            for (size_t size : {pairs * sizeof(float), pairs * sizeof(float), pairs * sizeof(float),
                                pairs * sizeof(double), pairs * sizeof(double), pairs * sizeof(double), pairs,
                                pairs * sizeof(int32_t), null_values * sizeof(double), null_values * sizeof(double),
                                std::min<size_t>(null_values, pooled_sort_chunk_size()) * sizeof(double),
                                dense, dense, dense, dense}) {
                statistics.push_back(size);
            }
            const std::vector<size_t> outputs{dense, dense, dense, dense, dense, pairs * sizeof(uint64_t),
                                              pairs * sizeof(uint64_t)};
            const size_t in_memory = std::max({allocated_bytes(surrogate_passes), allocated_bytes(statistics),
                                               allocated_bytes(outputs)});
            result.timings["pooled_in_memory_bytes"] = static_cast<double>(in_memory);
            size_t free_bytes = plannable_device_bytes(in_memory);
            const char* free_override = tenex_hooks::get("native_pooled_free_bytes");
            if (free_override != nullptr && free_override[0] != '\0') {
                free_bytes = static_cast<size_t>(std::max<long long>(0, std::atoll(free_override)));
            }
            streamed_surrogates = in_memory > free_bytes;
            const char* forced = tenex_hooks::get("native_pooled_streamed");
            if (forced != nullptr && forced[0] != '\0') streamed_surrogates = std::string(forced) != "0";
        }
        if (streamed_surrogates && options.device_workflow) {
            throw RefusedRuntime(
                "the pooled surrogate test of the CUDA workflow needs its whole workspace on the GPU, which does not "
                "hold it: reduce the number of genes, sources or surrogates");
        }
        if (streamed_surrogates) {
            timer.start(stream);
            const int S = n_surrogates_used;
            // The p-values of the streamed test are put together on the host; the device copy is made for BH.
            pvalues.release();
            // Wall time of the phases of the streamed test (seconds, at the synchronized ends of the phases).
            auto phase_clock = std::chrono::steady_clock::now();
            const auto phase_end = [&](const char* name) {
                const auto now = std::chrono::steady_clock::now();
                result.timings[name] += std::chrono::duration<double>(now - phase_clock).count();
                phase_clock = now;
            };
            const int64_t available = available_host_bytes();
            // Where the surrogate TE lives between the passes: a surrogate-major host store (one surrogate pass), or
            // nowhere: the statistics sweep recomputes the surrogates of each tile for its targets, and the ranking
            // recomputes them for blocks of targets, one surrogate at a time, each group of strata only its own pairs
            // (2 surrogate passes for any number of groups; see block_ranking), or with the symmetric guard for the
            // tiles of each sweep (S passes for each sweep). The store is used when it fits in the
            // available host memory beside the other host arrays of the test (the test hook
            // native_pooled_store=host / recompute forces it);
            // this recomputation needs the class execution of all pairs with 8-bit bins, and without it every tile takes
            // its pairs out of full surrogate passes (1 + groups sweeps of S passes over the tiles; nothing is stored
            // either). Host bytes per pair besides the
            // store: 12 for the outputs (observed and effective TE, p-values; 20 with the mean and std of the
            // surrogates, kept only for the dense outputs), at most 8 for the sorted queries of a group and their
            // p-values, 9 for the observed z and validity (with the ranking by blocks or several groups), 16 for the
            // moments of the ranking by blocks.
            const bool host_moments = options.return_te;
            bool recompute = false;
            // Without the class execution (with sources, bins above 255 values or another plan) a store that does not
            // fit is not allocated either: every tile then takes its pairs out of full surrogate passes, the launches
            // of the store pass (recompute_by_passes, the same values; the ranking sweeps over the tiles).
            bool recompute_by_passes = false;
            {
                const char* mode = tenex_hooks::get("native_pooled_store");
                const double host_need = static_cast<double>(n_null) * 4.0 +
                    static_cast<double>(n_pairs) * (host_moments ? 40.0 : 32.0);
                // (Host memory of unknown size is taken as too small for the store.)
                recompute = available < 0 || host_need > static_cast<double>(available);
                if (mode != nullptr && mode[0] != '\0') recompute = std::string(mode) == "recompute";
                if (recompute) {
                    // A probe: the class execution of one target into a scratch buffer.
                    DeviceBuffer<float> probe(static_cast<size_t>(n_vars - 1));
                    recompute = n_sources == 0 && use_compact_bins &&
                        (te_plan.implicit_all_smem || te_plan.mixed_classes) &&
                        launch_te_classes(te_plan, compact_bins.get(), n_per_var.get(), probe.get(), n_vars,
                                          work_time, n_components, options.tau, te_block_size, stream, 0, 1, 0,
                                          nullptr, gmem_block_size);
                    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
                    recompute_by_passes = !recompute;
                }
            }
            // The symmetric guard of the pooled null (one series) standardizes each surrogate value with the other
            // values of its pair, so a ranking needs every surrogate of a pair at once: the recomputation by classes
            // then ranks over the statistics tiles, whose surrogates it recomputes for the targets of each tile (S
            // passes over all pairs for each sweep, whatever the number of tiles), instead of the ranking by blocks of
            // one surrogate (block_ranking below).
            const bool guarded = options.series_shift == nullptr;
            // No surrogate store in either recomputation.
            const bool no_store = recompute || recompute_by_passes;
            result.timings["pooled_recompute"] = no_store ? 1.0 : 0.0;
            result.timings["pooled_recompute_passes"] = recompute_by_passes ? 1.0 : 0.0;
            // Host outputs and the surrogate-major host store (surrogate s of pair p at s * n_pairs + p), in ordinary
            // pages touched on several threads before the first copy.
            const size_t pairs_bytes = static_cast<size_t>(n_pairs) * sizeof(float);
            streamed_host.reset(new PlainHostArray((host_moments ? 5 : 3) * pairs_bytes));
            streamed_host->touch();
            host_te = reinterpret_cast<float*>(streamed_host->data.get());
            host_effective = host_te + n_pairs;
            if (host_moments) {
                host_mean = host_te + n_pairs;
                host_std = host_mean + n_pairs;
                host_effective = host_std + n_pairs;
            }
            host_pvalues = host_effective + n_pairs;
            std::unique_ptr<PlainHostArray> store_memory(
                no_store ? nullptr : new PlainHostArray(static_cast<size_t>(n_null) * sizeof(float)));
            if (store_memory) store_memory->touch();
            float* store = no_store ? nullptr : reinterpret_cast<float*>(store_memory->data.get());
            // Observed TE to the host: the device keeps only the bins and one surrogate pass.
            TENEX_CUDA_CHECK(cudaMemcpyAsync(host_te, pair_te.get(), pairs_bytes, cudaMemcpyDeviceToHost, stream));
            TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
            pair_te.release();
            // The tiles of a host store of at least HostRing::minimum_bytes() go to the device through the
            // page-locked ring of the device (upload_ring: the kept ring, or made here when the device has none yet;
            // here the stream of the call has finished all its work, the copy of the observed TE above, and no other
            // call works on the device, DeviceCalls); a smaller store takes one pageable 2-D copy per tile, as an
            // input below that size does, so that no ring is made for it. The test hook native_pooled_ring=0 keeps
            // the pageable copies. Both copy the same bytes.
            std::shared_ptr<HostRing> tile_ring;
            {
                const char* ring_switch = tenex_hooks::get("native_pooled_ring");
                const uint64_t store_bytes = static_cast<uint64_t>(n_null) * sizeof(float);
                if (!no_store && !(ring_switch != nullptr && std::string(ring_switch) == "0") &&
                    store_bytes >= HostRing::minimum_bytes()) {
                    tile_ring = upload_ring(options.device);
                    if (!tile_ring->ready()) tile_ring.reset();
                }
                result.timings["pooled_ring"] = tile_ring ? 1.0 : 0.0;
            }
            phase_end("pooled_host_setup");
            DeviceBuffer<int32_t> all_offsets;
            GuardTables guard_tables;
            upload_shift_offsets(all_offsets, n_vars, work_time, mirror, options.seed, S, stream,
                                 guarded ? &guard_tables : nullptr);
            // Surrogate s of a pair: the TE of its source rotated by the offset of the source in s to its unshifted
            // target. The TE launches read the observed bins (the targets) and n rows of rotated sources (rows of 2 n
            // genes, source row offset n), and the bin counts of those rows (the same counts twice).
            DeviceBuffer<int32_t> pair_n_per_var(2 * static_cast<size_t>(n_vars));
            for (int half = 0; half < 2; ++half) {
                TENEX_CUDA_CHECK(cudaMemcpyAsync(pair_n_per_var.get() + static_cast<size_t>(half) * n_vars,
                                                 n_per_var.get(), n_vars * sizeof(int32_t), cudaMemcpyDeviceToDevice,
                                                 stream));
            }
            // The rotated sources of a surrogate (n rows beside the observed bins, which the TE launches read as the
            // targets): the recomputation keeps them for the whole test.
            DeviceBuffer<uint8_t> recompute_bins(recompute ? total : 0);
            // Recomputation by passes: the rotated sources of the store pass and one full surrogate pass, kept for
            // the sweeps.
            DeviceBuffer<uint8_t> passes_compact_bins;
            DeviceBuffer<uint16_t> passes_u16_bins;
            DeviceBuffer<int32_t> passes_bins;
            DeviceBuffer<float> pass_te;
            if (recompute_by_passes) {
                if (use_compact_bins) {
                    passes_compact_bins.reset(total);
                } else if (use_u16_fsbw_l) {
                    passes_u16_bins.reset(total);
                } else {
                    passes_bins.reset(total);
                }
                pass_te.reset(n_pairs);
            }
            if (!no_store) {
                DeviceBuffer<uint8_t> shifted_compact_bins;
                DeviceBuffer<uint16_t> shifted_u16_bins;
                DeviceBuffer<int32_t> shifted_bins;
                if (use_compact_bins) {
                    shifted_compact_bins.reset(total);
                } else if (use_u16_fsbw_l) {
                    shifted_u16_bins.reset(total);
                } else {
                    shifted_bins.reset(total);
                }
                DeviceBuffer<float> surrogate_te(n_pairs);
                for (int surrogate = 0; surrogate < S; ++surrogate) {
                    const int32_t* offsets = all_offsets.get() + static_cast<size_t>(surrogate) * n_vars;
                    if (use_compact_bins) {
                        shift_sources<uint8_t>(
                            compact_bins.get(), offsets, shifted_compact_bins.get(), n_vars, work_time, n_components,
                            options.series_shift, 0, n_vars, options.seed, surrogate, series_scratch, stream, mirror);
                        launch_te_plan_shifted(
                            te_plan, compact_bins.get(), pair_n_per_var.get(),
                            source_ids.get(), surrogate_te.get(), n_vars, work_time,
                            n_components, options.tau, n_sources, te_block_size,
                            gmem_block_size, stream, n_vars, shifted_compact_bins.get());
                    } else if (use_u16_fsbw_l) {
                        shift_sources<uint16_t>(
                            fsbw_l_bins.get(), offsets, shifted_u16_bins.get(), n_vars, work_time, n_components,
                            options.series_shift, 0, n_vars, options.seed, surrogate, series_scratch, stream, mirror);
                        launch_te_plan_shifted(
                            te_plan, fsbw_l_bins.get(), pair_n_per_var.get(),
                            source_ids.get(), surrogate_te.get(), n_vars, work_time,
                            n_components, options.tau, n_sources, te_block_size,
                            gmem_block_size, stream, n_vars, shifted_u16_bins.get());
                    } else {
                        shift_sources<int32_t>(
                            bins.get(), offsets, shifted_bins.get(), n_vars, work_time, n_components,
                            options.series_shift, 0, n_vars, options.seed, surrogate, series_scratch, stream, mirror);
                        launch_te_plan_shifted(
                            te_plan, bins.get(), pair_n_per_var.get(), source_ids.get(),
                            surrogate_te.get(), n_vars, work_time, n_components,
                            options.tau, n_sources, te_block_size, gmem_block_size,
                            stream, n_vars, shifted_bins.get());
                    }
                    TENEX_CUDA_CHECK(cudaMemcpyAsync(
                        store + static_cast<size_t>(surrogate) * n_pairs, surrogate_te.get(),
                        n_pairs * sizeof(float), cudaMemcpyDeviceToHost, stream));
                }
                TENEX_CUDA_CHECK(cudaGetLastError());
                TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
                all_offsets.release();
            }
            phase_end("pooled_surrogate_passes");
            if (!no_store) te_plan.release_workspaces();

            // Strata: gene sparsity on the device, the quantile edges by counting on the host.
            DeviceBuffer<double> sparsity(n_vars);
            if (use_compact_bins) {
                bin_sparsity_kernel<uint8_t><<<n_vars, kBlock,
                    static_cast<size_t>(result.bin_max) * sizeof(int32_t), stream>>>(
                    compact_bins.get(), n_per_var.get(), sparsity.get(), n_vars,
                    work_time, n_components, result.bin_max);
            } else if (use_u16_fsbw_l) {
                bin_sparsity_kernel<uint16_t><<<n_vars, kBlock,
                    static_cast<size_t>(result.bin_max) * sizeof(int32_t), stream>>>(
                    fsbw_l_bins.get(), n_per_var.get(), sparsity.get(), n_vars,
                    work_time, n_components, result.bin_max);
            } else {
                bin_sparsity_kernel<int32_t><<<n_vars, kBlock,
                    static_cast<size_t>(result.bin_max) * sizeof(int32_t), stream>>>(
                    bins.get(), n_per_var.get(), sparsity.get(), n_vars, work_time,
                    n_components, result.bin_max);
            }
            TENEX_CUDA_CHECK(cudaGetLastError());
            if (!no_store) retire_bins();
            std::vector<double> sparsity_host(n_vars);
            TENEX_CUDA_CHECK(cudaMemcpyAsync(sparsity_host.data(), sparsity.get(), n_vars * sizeof(double),
                                             cudaMemcpyDeviceToHost, stream));
            TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<double> lower_values;
            std::vector<double> upper_values;
            quantile_edge_values(sparsity_host, options.sources, n_pairs, options.n_strata,
                                 lower_values, upper_values);
            DeviceBuffer<double> edge_inputs(2 * static_cast<size_t>(options.n_strata + 1));
            TENEX_CUDA_CHECK(cudaMemcpyAsync(edge_inputs.get(), lower_values.data(),
                                             (options.n_strata + 1) * sizeof(double), cudaMemcpyHostToDevice,
                                             stream));
            TENEX_CUDA_CHECK(cudaMemcpyAsync(edge_inputs.get() + options.n_strata + 1, upper_values.data(),
                                             (options.n_strata + 1) * sizeof(double), cudaMemcpyHostToDevice,
                                             stream));
            DeviceBuffer<double> stratum_edges(options.n_strata + 1);
            quantile_edges_from_values_kernel<<<1, 1, 0, stream>>>(
                edge_inputs.get(), edge_inputs.get() + options.n_strata + 1, stratum_edges.get(), n_pairs,
                options.n_strata);
            TENEX_CUDA_CHECK(cudaGetLastError());

            const int n_strata = options.n_strata;
            // Pairs of every stratum, valid or not: the sizes that bound the query segments before the
            // statistics are known.
            std::vector<uint64_t> stratum_pairs(static_cast<size_t>(n_strata), 0);
            {
                DeviceBuffer<unsigned long long> counts(n_strata);
                TENEX_CUDA_CHECK(cudaMemsetAsync(counts.get(), 0, n_strata * sizeof(unsigned long long), stream));
                const size_t shared = static_cast<size_t>(n_strata) * sizeof(unsigned int);
                const bool in_shared = shared <= 48 * 1024;
                count_strata_kernel<<<launch_grid(n_pairs), kBlock, in_shared ? shared : 0, stream>>>(
                    sparsity.get(), stratum_edges.get(), source_ids.get(), n_vars, n_sources, n_pairs, n_strata,
                    in_shared, counts.get());
                TENEX_CUDA_CHECK(cudaGetLastError());
                TENEX_CUDA_CHECK(cudaMemcpyAsync(stratum_pairs.data(), counts.get(),
                                                 n_strata * sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
                TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
            }

            // Tiles of pairs (surrogate-major, stride = tile pairs). Device bytes of a pair of a tile: the S
            // surrogate values, the observed TE, mean, std, effective TE (4 each), z, moment mean and sum of
            // squares (8 each), validity (1) and stratum (4).
            // With the host store, the surrogate values and the observed TE of the next tile are copied while the
            // kernels of this tile run (two copies of those buffers); recomputation computes them on the stream.
            const bool overlap = !no_store;
            // The copy stream of the sweeps (with the host store, and only then), made before the plans read the room:
            // a stream takes device memory of its own (on an RTX PRO 6000 a page of 2 MiB for some of them), which the
            // plans then see as taken.
            std::optional<StreamGuard> copy_stream_guard;
            if (overlap) copy_stream_guard.emplace();
            const int64_t valid_words = (n_pairs + 31) / 32;
            // The allocations of the validity bits of all pairs and of a tile of `tile` pairs, and their device bytes
            // (tile_memory); the most pairs of a tile whose memory fits `bytes`, at least `least` (tile_fitting).
            const auto tile_sizes = [&](int64_t tile) {
                const size_t t = static_cast<size_t>(std::max<int64_t>(tile, 0));
                std::vector<size_t> sizes{static_cast<size_t>(valid_words) * sizeof(unsigned int)};
                for (int slot = 0; slot < (overlap ? 2 : 1); ++slot) {
                    sizes.push_back(t * static_cast<size_t>(S) * sizeof(float));
                    sizes.push_back(t * sizeof(float));
                }
                for (size_t size : {t * sizeof(float), t * sizeof(float), t * sizeof(float), t * sizeof(double),
                                    t * sizeof(double), t * sizeof(double), t, t * sizeof(int32_t)}) {
                    sizes.push_back(size);
                }
                return sizes;
            };
            const auto tile_memory = [&](int64_t tile) {
                return static_cast<int64_t>(allocated_bytes(tile_sizes(tile)));
            };
            const auto tile_fitting = [&](int64_t bytes, int64_t least) {
                return fitting_items(n_pairs, n_pairs, static_cast<size_t>(std::max<int64_t>(bytes, 0)), tile_sizes,
                                     least);
            };
            const auto sort_workspace = [&](int64_t items) {
                size_t bytes = 0;
                TENEX_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
                    nullptr, bytes, static_cast<const double*>(nullptr), static_cast<double*>(nullptr),
                    static_cast<const int32_t*>(nullptr), static_cast<int32_t*>(nullptr),
                    static_cast<int>(items), 0, sizeof(double) * 8, stream));
                return static_cast<int64_t>(bytes);
            };
            // Bytes of a group of strata with `queries` queries, `n_group` strata and a sort space of `space` queries
            // (a copy of its largest segment; the staged sort gathers a value range into the space and sorts it into a
            // second buffer): 12 bytes per query while they are gathered and sorted (z and pair) and 8 + the counter
            // width while they are ranked (z and counter; 16 with the 64-bit counters of `wide` groups), the sort copy
            // and its workspace (the null buffers of the ranking take the same bytes), the segment bounds and the rank
            // samples.
            // As allocations: the queries (z, and the pair while gathered or the counter while ranked), the segment
            // bounds and the counters, the rank samples (query_sizes); the sort copy (z and pair, twice when staged)
            // and its workspace, with the staged sort its range counts and scalars (sort_sizes); each list counted as
            // cudaMalloc takes it.
            const auto query_sizes = [&](int64_t queries, int n_group, bool wide) {
                return std::vector<size_t>{
                    static_cast<size_t>(queries) * sizeof(double),
                    static_cast<size_t>(std::max<int64_t>(queries + n_group, 1)) * (wide ? 8 : 4),
                    static_cast<size_t>(n_group + 1) * sizeof(int64_t), static_cast<size_t>(n_group + 1) *
                    sizeof(int64_t), static_cast<size_t>(n_group) * (wide ? 8 : 4),
                    static_cast<size_t>(queries / kRankSampleSpacing + n_group) * sizeof(double)};
            };
            const auto sort_sizes = [&](bool staged, int64_t space) {
                std::vector<size_t> sizes{static_cast<size_t>(space) * sizeof(double),
                                          static_cast<size_t>(space) * sizeof(int32_t)};
                if (staged) {
                    sizes.push_back(static_cast<size_t>(space) * sizeof(double));
                    sizes.push_back(static_cast<size_t>(space) * sizeof(int32_t));
                }
                sizes.push_back(static_cast<size_t>(sort_workspace(std::max<int64_t>(space, 1))));
                if (staged) {
                    sizes.push_back(static_cast<size_t>(kRankBuckets) * sizeof(unsigned int));
                    sizes.push_back(64);
                }
                return sizes;
            };
            const auto group_bytes = [&](int64_t queries, int n_group, bool staged, int64_t space, bool wide) {
                return static_cast<int64_t>(allocated_bytes(joined(query_sizes(queries, n_group, wide),
                                                                   sort_sizes(staged, space))));
            };
            // A stratum ranks with 64-bit counters when its nulls may reach 2^32 (all its pairs valid; the test
            // hook native_pooled_counters=64 selects them for every stratum).
            const char* counter_switch = tenex_hooks::get("native_pooled_counters");
            const bool all_wide = counter_switch != nullptr && std::string(counter_switch) == "64";
            const auto wide_stratum = [&](int k) {
                return all_wide || stratum_pairs[k] * static_cast<uint64_t>(S) >= (uint64_t{1} << 32);
            };
            // The radix sort addresses its items with int (a bound of correctness).
            const int64_t sort_limit = std::numeric_limits<int>::max();
            // The least bytes of a group of one stratum of `queries` queries: sorted whole, or staged in its least
            // space (least_space, kStagedRanges).
            const auto least_space = [&](int64_t widest) {
                return std::max<int64_t>(2, (widest + kStagedRanges - 1) / kStagedRanges);
            };
            const auto least_bytes = [&](int64_t queries, bool wide) {
                const int64_t staged = group_bytes(queries, 1, true, least_space(queries), wide);
                return queries <= sort_limit ? std::min(staged, group_bytes(queries, 1, false, queries, wide)) : staged;
            };
            int64_t all_queries = 0;
            int64_t all_widest = 0;
            bool any_wide = false;
            // The least group of the largest stratum.
            int64_t least_group = 0;
            for (int k = 0; k < n_strata; ++k) {
                const int64_t pairs = static_cast<int64_t>(stratum_pairs[k]);
                all_queries += pairs;
                all_widest = std::max<int64_t>(all_widest, pairs);
                any_wide = any_wide || wide_stratum(k);
                least_group = std::max(least_group, least_bytes(pairs, wide_stratum(k)));
            }
            // The class launches of a recomputation (each tile, block and pass of surrogates) take their statistics,
            // plan and source lists beside the stages of this plan; their need, measured on the bins of the first
            // rotation, is kept for them (their target lists take what is left). The store pass is over here.
            int64_t class_need = 0;
            if (recompute || (recompute_by_passes && use_compact_bins)) {
                uint8_t* need_bins = recompute ? recompute_bins.get() : passes_compact_bins.get();
                shift_sources<uint8_t>(
                    compact_bins.get(), all_offsets.get(), need_bins, n_vars, work_time, n_components,
                    options.series_shift, 0, n_vars, options.seed, 0, series_scratch, stream, mirror);
                TENEX_CUDA_CHECK(cudaGetLastError());
                class_need = std::max<int64_t>(0, class_execution_need_shifted(
                    te_plan, static_cast<const uint8_t*>(compact_bins.get()), pair_n_per_var.get(), n_vars, work_time,
                    n_components, options.tau, te_block_size, stream, 0, n_vars, gmem_block_size,
                    static_cast<const uint8_t*>(need_bins)));
            }
            result.timings["pooled_class_need_bytes"] = static_cast<double>(class_need);
            // The tiles of all pairs and one group of all strata when they fit beside the class launches in the memory
            // that is plannable now; otherwise both split, each to the same share of its whole need (as many tiles as
            // groups, about), the tiles in whole targets with the recomputation.
            const int64_t tiles_whole = tile_memory(n_pairs);
            const int64_t group_whole = group_bytes(all_queries, n_strata, false, std::min(all_widest, sort_limit),
                                                    any_wide);
            result.timings["pooled_whole_bytes"] = static_cast<double>(tiles_whole + group_whole);
            // The least unit of the streamed test: the class launches, the validity bits of every pair, a tile of one pair
            // (one target with the recomputation) and the ranking of one query. The plans take at least it (the bound of
            // the plans, the hook native_plan_bytes, never refuses); only a device room below it refuses, before the
            // sweeps.
            const int64_t tile_least = recompute ? n_vars - 1 : 1;
            const int64_t least_unit = class_need + tile_memory(tile_least) + least_bytes(1, any_wide);
            {
                const size_t device_room = device_room_bytes(static_cast<size_t>(least_unit));
                if (static_cast<size_t>(least_unit) > device_room) {
                    // (in the wording of the call, with what it holds)
                    throw RefusedArgument(
                        call_refusal(
                            "the pooled surrogate test", static_cast<size_t>(least_unit), device_room,
                            " for its smallest unit (the class launches, the validity bits of every pair, a tile of " +
                                std::to_string(tile_least) + " pairs and the ranking of one query)") +
                        "; free device memory or use a GPU with more memory");
                }
            }
            const size_t free_bytes = std::max<size_t>(
                static_cast<size_t>(least_unit),
                plannable_device_bytes(static_cast<size_t>(tiles_whole + group_whole + class_need)));
            const int64_t room = std::max<int64_t>(0, static_cast<int64_t>(free_bytes) - class_need);
            // (The test hook native_pooled_tile_pairs sets the tile size.)
            const char* tile_override = tenex_hooks::get("native_pooled_tile_pairs");
            int64_t tile = n_pairs;
            const bool whole_plan = tiles_whole + group_whole <= room && all_widest <= sort_limit;
            if (!whole_plan) {
                const double share = static_cast<double>(room) / static_cast<double>(tiles_whole + group_whole);
                tile = static_cast<int64_t>(share * static_cast<double>(n_pairs));
            }
            if (tile_override != nullptr && tile_override[0] != '\0') tile = std::atoll(tile_override);
            tile = std::max<int64_t>(1, std::min<int64_t>(tile, n_pairs));
            // The tiles leave the groups at least the smallest group of the largest stratum (fewer pairs per tile, down
            // to one pair, or one target with the recomputation); when even the smallest tiles do not leave it, the tiles
            // keep their share and the stratum is ranked in windows (below).
            // When the tiles and the group of a stratum take the room only with windows (below) or with tiles that make
            // more ranking units than windows would, the tiles and the windows take equal shares of the room: a window
            // ranks in one sweep over all tiles, so the units (windows x tiles of a sweep) are fewest when their memory
            // is equal.
            if (!whole_plan && !(tile_override != nullptr && tile_override[0] != '\0')) {
                const int64_t left = tile_fitting(room - least_group, 0);
                const int64_t even = std::max<int64_t>(tile_least,
                                                       tile_fitting(tile_memory(0) + (room - tile_memory(0)) / 2, 0));
                int64_t window = 0;
                {
                    int64_t low = 0;
                    int64_t high = all_widest;
                    const int64_t capacity = room - tile_memory(even);
                    while (low < high) {
                        const int64_t middle = low + (high - low + 1) / 2;
                        if (least_bytes(middle, any_wide) <= capacity) low = middle;
                        else high = middle - 1;
                    }
                    window = std::max<int64_t>(1, low);
                }
                int64_t windows = 0;
                int64_t strata_used = 0;
                for (int k = 0; k < n_strata; ++k) {
                    windows += (static_cast<int64_t>(stratum_pairs[k]) + window - 1) / window;
                    strata_used += stratum_pairs[k] > 0;
                }
                const double units_even = static_cast<double>(windows) * std::ceil(static_cast<double>(n_pairs) / even);
                const double units_left = left >= tile_least
                    ? static_cast<double>(strata_used) * std::ceil(static_cast<double>(n_pairs) / std::min(tile, left))
                    : std::numeric_limits<double>::infinity();
                if (units_left <= units_even) tile = std::max<int64_t>(1, std::min(tile, left));
                else tile = std::min<int64_t>(even, n_pairs);
                // (the tiles leave at least the ranking of one query: the least unit)
                tile = std::min(tile, std::max(tile_least, tile_fitting(room - least_bytes(1, any_wide), 0)));
            }
            if (recompute) {
                // Whole targets per tile: pairs [t0 (n - 1), t1 (n - 1)).
                tile = std::max<int64_t>(1, tile / (n_vars - 1)) * (n_vars - 1);
                tile = std::min<int64_t>(tile, n_pairs);
            }
            const size_t pairs_size = static_cast<size_t>(n_pairs);
            // The S surrogate values of pairs [begin, begin + count) as a surrogate-major tile (stride count): a
            // 2-D copy from the host store, or a recomputation for the targets of the tile (the same launches as
            // the full pass, restricted to those targets; the TE of a pair does not depend on the others).
            const auto load_store_tile = [&](int64_t begin, int64_t count, float* destination, cudaStream_t on) {
                if (recompute_by_passes) {
                    // The launches of the store pass for every pair, then the pairs of the tile (on `stream`: no
                    // overlap without a store).
                    for (int surrogate = 0; surrogate < S; ++surrogate) {
                        const int32_t* offsets = all_offsets.get() + static_cast<size_t>(surrogate) * n_vars;
                        if (use_compact_bins) {
                            shift_sources<uint8_t>(
                                compact_bins.get(), offsets, passes_compact_bins.get(), n_vars, work_time,
                                n_components, options.series_shift, 0, n_vars, options.seed, surrogate, series_scratch,
                                stream, mirror);
                            launch_te_plan_shifted(
                                te_plan, compact_bins.get(), pair_n_per_var.get(),
                                source_ids.get(), pass_te.get(), n_vars, work_time,
                                n_components, options.tau, n_sources, te_block_size,
                                gmem_block_size, stream, n_vars, passes_compact_bins.get());
                        } else if (use_u16_fsbw_l) {
                            shift_sources<uint16_t>(
                                fsbw_l_bins.get(), offsets, passes_u16_bins.get(), n_vars, work_time, n_components,
                                options.series_shift, 0, n_vars, options.seed, surrogate, series_scratch, stream,
                                mirror);
                            launch_te_plan_shifted(
                                te_plan, fsbw_l_bins.get(), pair_n_per_var.get(),
                                source_ids.get(), pass_te.get(), n_vars, work_time,
                                n_components, options.tau, n_sources, te_block_size,
                                gmem_block_size, stream, n_vars, passes_u16_bins.get());
                        } else {
                            shift_sources<int32_t>(
                                bins.get(), offsets, passes_bins.get(), n_vars, work_time, n_components,
                                options.series_shift, 0, n_vars, options.seed, surrogate, series_scratch, stream,
                                mirror);
                            launch_te_plan_shifted(
                                te_plan, bins.get(), pair_n_per_var.get(), source_ids.get(),
                                pass_te.get(), n_vars, work_time, n_components,
                                options.tau, n_sources, te_block_size, gmem_block_size,
                                stream, n_vars, passes_bins.get());
                        }
                        TENEX_CUDA_CHECK(cudaMemcpyAsync(
                            destination + static_cast<int64_t>(surrogate) * count, pass_te.get() + begin,
                            static_cast<size_t>(count) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                    }
                    TENEX_CUDA_CHECK(cudaGetLastError());
                    return;
                }
                if (!recompute && tile_ring) {
                    std::vector<HostRing::Piece> rows(static_cast<size_t>(S));
                    for (int surrogate = 0; surrogate < S; ++surrogate) {
                        rows[surrogate] = HostRing::Piece{destination + static_cast<int64_t>(surrogate) * count,
                                                          store + static_cast<int64_t>(surrogate) * n_pairs + begin,
                                                          static_cast<size_t>(count) * sizeof(float)};
                    }
                    tile_ring->upload_pieces(rows, on);
                    return;
                }
                if (!recompute) {
                    TENEX_CUDA_CHECK(cudaMemcpy2DAsync(
                        destination, count * sizeof(float), store + begin, pairs_size * sizeof(float),
                        count * sizeof(float), S, cudaMemcpyHostToDevice, on));
                    return;
                }
                const int first_target = static_cast<int>(begin / (n_vars - 1));
                const int end_target = static_cast<int>((begin + count) / (n_vars - 1));
                for (int surrogate = 0; surrogate < S; ++surrogate) {
                    shift_sources<uint8_t>(
                        compact_bins.get(), all_offsets.get() + static_cast<size_t>(surrogate) * n_vars,
                        recompute_bins.get(), n_vars, work_time, n_components, options.series_shift, 0, n_vars,
                        options.seed, surrogate, series_scratch, stream, mirror);
                    TENEX_CUDA_CHECK(cudaGetLastError());
                    if (!launch_te_classes_shifted(te_plan, static_cast<const uint8_t*>(compact_bins.get()),
                                           pair_n_per_var.get(),
                                           destination + static_cast<size_t>(surrogate) * count, n_vars,
                                           work_time, n_components, options.tau, te_block_size, stream,
                                           first_target, end_target, begin, nullptr, gmem_block_size, nullptr,
                                           n_vars, static_cast<const uint8_t*>(recompute_bins.get()))) {
                        throw DeviceOutOfMemory("the class execution declined a recomputed surrogate block (its "
                                                "lists do not fit the memory left)", current_device_or_none());
                    }
                }
            };

            // Groups of consecutive strata whose queries (the observed z of the valid pairs) fit beside the tile:
            // 12 bytes per query while they are gathered and sorted (z and pair), a sort copy of the largest
            // segment and its workspace; while ranking 8 bytes (sorted z) and a 4- or 8-byte counter. The sorted
            // pairs go to the host. One group covers all strata when it fits (2 surrogate passes in the
            // recomputation mode: the statistics sweep gathers the queries); with several groups the statistics
            // sweep also keeps the observed z and validity on the host (9 bytes per pair) for the later gathers.
            // The validity bits of all pairs stay on the device from the statistics sweep to the ranking. The groups
            // take the room that the tiles leave beside the class launches.
            // (The test hook native_pooled_group_bytes sets the group capacity.)
            const char* group_override = tenex_hooks::get("native_pooled_group_bytes");
            // The plan of the ranking beside tiles of `tile` pairs (plan_ranking below): the capacity of the groups,
            // the windows, the groups and their sort spaces.
            int64_t tile_bytes = 0;
            int64_t planned_capacity = 0;
            int64_t group_capacity = 0;
            // A stratum whose least group (alone, sorted whole or staged in its least space) does not fit the planned
            // capacity (the room left by the tiles) is ranked in windows of consecutive pairs, each window a group
            // of its own whose valid queries fit: the count of a query is the number of nulls of its stratum at or
            // above it, whatever other queries share its group, so the windows give the counts of the whole stratum (every
            // window ranks all nulls of the stratum). The windows follow from the valid queries of the stratum,
            // counted after the statistics sweep. (The test hook native_pooled_window_queries sets the
            // queries of a window.)
            int64_t window_queries = 0;
            std::vector<uint8_t> split_stratum(static_cast<size_t>(n_strata), 0);
            bool any_split = false;
            // (probe: a plan of the search below, which returns false where the final plan refuses)
            const auto plan_windows = [&](bool probe) {
                window_queries = 0;
                std::fill(split_stratum.begin(), split_stratum.end(), 0);
                const char* window_switch = tenex_hooks::get("native_pooled_window_queries");
                const bool planned = group_override == nullptr || group_override[0] == '\0';
                if (window_switch != nullptr && window_switch[0] != '\0') {
                    window_queries = std::max<int64_t>(1, std::atoll(window_switch));
                } else if (planned && least_group > group_capacity) {
                    // The most queries of a window: its least group fits the capacity.
                    int64_t low = 0;
                    int64_t high = all_widest;
                    while (low < high) {
                        const int64_t middle = low + (high - low + 1) / 2;
                        if (least_bytes(middle, any_wide) <= group_capacity) low = middle;
                        else high = middle - 1;
                    }
                    if (low < 1) {
                        if (probe) return false;
                        throw RefusedArgument(
                            call_refusal(
                                "the ranking of one query of the pooled surrogate test",
                                static_cast<size_t>(least_bytes(1, any_wide)), static_cast<size_t>(group_capacity),
                                " beside the smallest tiles of the test") +
                            "; free device memory or use a GPU with more memory");
                    }
                    window_queries = low;
                }
                for (int k = 0; k < n_strata && window_queries > 0; ++k) {
                    split_stratum[k] = static_cast<int64_t>(stratum_pairs[k]) > window_queries;
                }
                any_split = std::find(split_stratum.begin(), split_stratum.end(), 1) != split_stratum.end();
                return true;
            };
            // Sort space of a group: a copy of its largest segment, or with the staged sort (a segment larger than the
            // space is sorted by value ranges of at most that many queries, the sorted values passing through the
            // host) the largest space that the capacity holds beside the queries of the group, at least 2 queries and
            // 1 / kStagedRanges of its largest segment.
            // The staged sort is used when it needs fewer groups (the test hook
            // native_pooled_staged_sort=1 forces it).
            // (The whole largest segment when it is sorted whole within the capacity: no staging, unless the staged
            // sort is forced by its test-only switch.)
            const char* staged_switch = tenex_hooks::get("native_pooled_staged_sort");
            const bool staged_forced = staged_switch != nullptr && std::string(staged_switch) == "1";
            const auto staged_space = [&](int64_t queries, int n_group, int64_t widest, int64_t capacity, bool wide) {
                if (!staged_forced && widest <= sort_limit &&
                    group_bytes(queries, n_group, false, widest, wide) <= capacity) {
                    return widest;
                }
                int64_t high = std::max<int64_t>(2, std::min(widest, sort_limit));
                int64_t low = std::min(high, least_space(widest));
                while (low < high) {
                    const int64_t middle = low + (high - low + 1) / 2;
                    if (group_bytes(queries, n_group, true, middle, wide) <= capacity) low = middle;
                    else high = middle - 1;
                }
                return low;
            };
            // (over_capacity: set when a group of one stratum exceeds the capacity.)
            const auto plan_groups = [&](bool staged, int64_t capacity, std::vector<int64_t>* spaces = nullptr,
                                         bool* over_capacity = nullptr) {
                std::vector<std::pair<int, int>> planned;
                if (spaces != nullptr) spaces->clear();
                if (over_capacity != nullptr) *over_capacity = false;
                int first = 0;
                while (first < n_strata) {
                    int last = first;
                    int64_t queries = 0;
                    int64_t largest = 0;
                    int64_t space_taken = 0;
                    bool wide = false;
                    while (last < n_strata) {
                        const int64_t more = queries + static_cast<int64_t>(stratum_pairs[last]);
                        const int64_t widest = std::max<int64_t>(largest, static_cast<int64_t>(stratum_pairs[last]));
                        const bool wider = wide || wide_stratum(last);
                        const int n_group = last - first + 1;
                        const int64_t space = staged ? staged_space(more, n_group, widest, capacity, wider)
                                                     : std::min(widest, sort_limit);
                        const bool over = group_bytes(more, n_group, staged && space < widest, space, wider) > capacity ||
                            (!staged && widest > sort_limit);
                        // (a stratum ranked in windows is a group of its own; its windows fit)
                        if (last > first && (over || split_stratum[first] || split_stratum[last])) break;
                        if (split_stratum[last]) {
                            queries = more;
                            largest = widest;
                            space_taken = space;
                            wide = wider;
                            ++last;
                            break;
                        }
                        if (over && over_capacity != nullptr) *over_capacity = true;
                        queries = more;
                        largest = widest;
                        space_taken = space;
                        wide = wider;
                        ++last;
                    }
                    planned.emplace_back(first, last);
                    if (spaces != nullptr) spaces->push_back(space_taken);
                    first = last;
                }
                return planned;
            };
            std::vector<int64_t> group_spaces;
            std::vector<std::pair<int, int>> groups;
            bool staged_sort = false;
            // The plan of the ranking beside tiles of `tile_pairs` pairs: false (probe) where the final plan refuses
            // the ranking of one query.
            const auto plan_ranking = [&](int64_t tile_pairs, bool probe) {
                tile_bytes = tile_memory(tile_pairs);
                planned_capacity = std::max<int64_t>(0, room - tile_bytes);
                group_capacity = planned_capacity;
                if (group_override != nullptr && group_override[0] != '\0') group_capacity = std::atoll(group_override);
                if (!plan_windows(probe)) return false;
                bool unstaged_over = false;
                groups = plan_groups(false, group_capacity, &group_spaces, &unstaged_over);
                staged_sort = false;
                {
                // The staged sort also when a group of one stratum does not fit the planned capacity without it.
                const bool forced = staged_forced;
                std::vector<int64_t> staged_spaces;
                std::vector<std::pair<int, int>> staged_groups = plan_groups(true, group_capacity, &staged_spaces);
                const bool planned = group_override == nullptr || group_override[0] == '\0';
                if (forced || any_split || (planned && unstaged_over) || staged_groups.size() < groups.size()) {
                    groups = std::move(staged_groups);
                    group_spaces = std::move(staged_spaces);
                    staged_sort = true;
                }
                }
            // Recomputation: groups of nearly equal size (the smallest capacity that gives the same number of
            // groups), so that the device memory each group leaves within the capacity goes to its ranking blocks
            // (rank_and_count) and no group is left with the planned blocks only.
                if (recompute && groups.size() > 1) {
                    int64_t low = 0;
                    int64_t high = group_capacity;
                    while (low < high) {
                        const int64_t middle = low + (high - low) / 2;
                        if (plan_groups(staged_sort, middle).size() <= groups.size()) high = middle;
                        else low = middle + 1;
                    }
                    groups = plan_groups(staged_sort, high, &group_spaces);
                }
                return true;
            };
            // The ranking units of a plan (planned_units): the groups of the strata, the windows of a stratum ranked in
            // windows counted from all its pairs (at least as many as its valid queries make), times the tiles that
            // each sweeps.
            const auto planned_units = [&](int64_t tile_pairs) {
                int64_t ranking_groups = 0;
                for (const auto& [first, last] : groups) {
                    if (last - first == 1 && split_stratum[first]) {
                        ranking_groups += (static_cast<int64_t>(stratum_pairs[first]) + window_queries - 1) /
                            std::max<int64_t>(1, window_queries);
                    } else {
                        ++ranking_groups;
                    }
                }
                return std::max<int64_t>(1, ranking_groups) * ((n_pairs + tile_pairs - 1) / tile_pairs);
            };
            // The tiles of the plan. Of the tiles of T = 1, 2, ... equal parts of the pairs (with the recomputation,
            // of the targets) that leave the ranking its least unit, the plan takes the one with the fewest ranking
            // units (on a tie: the fewest tiles). The units of a T do not grow with the room (a larger room leaves its
            // groups more capacity: fewer groups and windows), and a larger room only adds tiles that fit, so a larger
            // room never takes more units. The search ends where the tiles alone reach the fewest units found. The
            // tiles and groups change no value.
            if (!whole_plan && !(tile_override != nullptr && tile_override[0] != '\0') &&
                !(group_override != nullptr && group_override[0] != '\0')) {
                const int64_t parts = recompute ? n_vars : n_pairs;
                const auto tile_of = [&](int64_t count) {
                    const int64_t each = (parts + count - 1) / count;
                    return recompute ? std::min<int64_t>(n_pairs, each * (n_vars - 1)) : each;
                };
                // (from the fewest tiles whose tile leaves the ranking of one query, at least the least tile)
                const int64_t largest = std::max(tile_least, tile_fitting(room - least_bytes(1, any_wide), 0));
                const int64_t largest_parts = std::max<int64_t>(1, recompute ? largest / (n_vars - 1) : largest);
                int64_t count = (parts + largest_parts - 1) / largest_parts;
                int64_t best_tile = 0;
                int64_t best_units = std::numeric_limits<int64_t>::max();
                int64_t previous = -1;
                // (each count of tiles whose tile differs from that of the count before: the next count is the first
                // with fewer parts a tile, so no tile is tried twice)
                while (count <= parts) {
                    const int64_t each = (parts + count - 1) / count;
                    const int64_t candidate = std::max<int64_t>(tile_least, tile_of(count));
                    if (candidate != previous) {
                        previous = candidate;
                        if ((n_pairs + candidate - 1) / candidate >= best_units) break;
                        const bool fits = tile_memory(candidate) + least_bytes(1, any_wide) <= room;
                        if (fits && plan_ranking(candidate, true)) {
                            const int64_t units = planned_units(candidate);
                            if (units < best_units) {
                                best_units = units;
                                best_tile = candidate;
                            }
                        }
                    }
                    if (each <= 1) break;
                    count = std::max<int64_t>(count + 1, (parts + each - 2) / (each - 1));
                }
                if (best_tile > 0) tile = best_tile;
            }
            plan_ranking(tile, false);
            result.timings["pooled_window_queries"] = any_split ? static_cast<double>(window_queries) : 0.0;
            // The pieces of the plan: its tiles and its ranking units (planned_units; the windows that the valid queries
            // of a stratum make are at most these).
            result.timings["pooled_tiles"] = static_cast<double>((n_pairs + tile - 1) / tile);
            result.timings["pooled_pieces"] = static_cast<double>(planned_units(tile));
            // Queries of a range of the staged sort: the space of the plan of each group (the test hook
            // native_pooled_staged_items sets a smaller size).
            {
                const char* items = tenex_hooks::get("native_pooled_staged_items");
                if (items != nullptr && items[0] != '\0') {
                    for (int64_t& space : group_spaces) space = std::min(space, std::max<int64_t>(2, std::atoll(items)));
                }
            }
            result.timings["pooled_staged_sort"] = staged_sort ? 1.0 : 0.0;
            // Recomputation, ranking by blocks: the ranking recomputes one surrogate at a time for blocks of whole
            // targets that take the device memory of the statistics tiles (25 bytes per pair instead of 4 S + 32: one
            // row of values, the moments, validity and stratum), so a launch covers more targets. The moments (float64
            // mean and sum of squares, as the statistics sweep computes them) go to the host in the statistics sweep
            // (16 bytes per pair) and come back with each block. Each group recomputes only the pairs of its strata
            // (below). The test hook native_pooled_recompute_rank=tiles keeps the ranking sweeps over the
            // statistics tiles with all surrogates of all pairs.
            // (With the symmetric guard the ranking sweeps over the recomputed tiles: every surrogate of a pair at once.)
            bool block_ranking = recompute && !guarded;
            {
                const char* rank_switch = tenex_hooks::get("native_pooled_recompute_rank");
                if (rank_switch != nullptr && std::string(rank_switch) == "tiles") block_ranking = false;
            }
            result.timings["pooled_block_ranking"] = block_ranking ? 1.0 : 0.0;
            // Partial host store of the ranking by blocks: when the recomputation was chosen for lack of host memory,
            // the first surrogates of every pair are kept in a surrogate-major host store as far as the available host
            // memory reaches beside the other host arrays (at most 53 bytes per pair: outputs, observed
            // z and validity, moments, sorted queries and their p-values), so that the ranking recomputes only the
            // others. The test hook native_pooled_stored_surrogates sets their number (0 with a forced
            // recomputation).
            int stored_rows = 0;
            if (block_ranking) {
                const char* store_mode = tenex_hooks::get("native_pooled_store");
                const bool forced = store_mode != nullptr && store_mode[0] != '\0';
                if (!forced && available >= 0) {
                    const double room = static_cast<double>(available) - 53.0 * static_cast<double>(n_pairs);
                    stored_rows = static_cast<int>(std::max(0.0, std::min<double>(
                        S, std::floor(room / (4.0 * static_cast<double>(n_pairs))))));
                }
                const char* stored_override = tenex_hooks::get("native_pooled_stored_surrogates");
                if (stored_override != nullptr && stored_override[0] != '\0') {
                    stored_rows = std::max(0, std::min(S, std::atoi(stored_override)));
                }
            }
            result.timings["pooled_stored_surrogates"] = static_cast<double>(stored_rows);
            std::unique_ptr<PlainHostArray> partial_memory(
                stored_rows > 0 ? new PlainHostArray(pairs_size * stored_rows * sizeof(float)) : nullptr);
            if (partial_memory) partial_memory->touch();
            float* partial_store = stored_rows > 0 ? reinterpret_cast<float*>(partial_memory->data.get()) : nullptr;
            // With the ranking by blocks, the queries of every group are gathered after the statistics sweep from the
            // host copy of the observed z, and the statistics tiles take the device memory that the queries of a group
            // take later (the planned group capacity besides the tiles), in whole targets: fewer and larger recomputed
            // launches (the test hook native_pooled_statistics_gather=1 keeps the gather of the first
            // group in the statistics sweep and its tiles). A tile size set by the hook native_pooled_tile_pairs is
            // kept.
            bool gather_in_statistics = !block_ranking;
            {
                const char* gather_switch = tenex_hooks::get("native_pooled_statistics_gather");
                if (gather_switch != nullptr && std::string(gather_switch) == "1") gather_in_statistics = true;
            }
            int64_t statistics_tile = tile;
            if (!gather_in_statistics && !(tile_override != nullptr && tile_override[0] != '\0')) {
                const int64_t fitting = tile_fitting(planned_capacity + tile_memory(tile), tile);
                statistics_tile = std::max<int64_t>(tile, fitting / (n_vars - 1) * (n_vars - 1));
                statistics_tile = std::min<int64_t>(statistics_tile, n_pairs);
            }
            result.timings["pooled_statistics_tile"] = static_cast<double>(statistics_tile);
            // (The windows of a stratum gather their queries after the statistics sweep, which counts them.)
            const bool gather_first = gather_in_statistics && !any_split;
            const bool keep_z = groups.size() > 1 || !gather_first;
            result.timings["pooled_groups"] = static_cast<double>(groups.size());
            std::unique_ptr<PlainHostArray> z_memory(
                keep_z ? new PlainHostArray(pairs_size * (sizeof(double) + 1)) : nullptr);
            if (z_memory) z_memory->touch();
            double* host_z = keep_z ? reinterpret_cast<double*>(z_memory->data.get()) : nullptr;
            uint8_t* host_valid = keep_z ? z_memory->data.get() + pairs_size * sizeof(double) : nullptr;
            std::unique_ptr<PlainHostArray> moments_memory(
                block_ranking ? new PlainHostArray(pairs_size * 2 * sizeof(double)) : nullptr);
            if (moments_memory) moments_memory->touch();
            double* host_means = block_ranking ? reinterpret_cast<double*>(moments_memory->data.get()) : nullptr;
            double* host_sums_of_squares = block_ranking ? host_means + pairs_size : nullptr;
            // Strata of single genes: the stratum of a pair comes from the smaller sparsity of its genes by a search
            // that is monotone in its key when the edges are nondecreasing, so it is the smaller of the strata of its
            // genes. A group of strata [k0, k1) then holds the pairs of the targets in [k0, k1) with the sources at k0
            // or above, and of the targets above k1 with the sources in [k0, k1): the blocks of a group recompute only
            // those pairs, and all groups together recompute every pair once. Without nondecreasing edges and finite
            // sparsities (or with the test hook native_pooled_recompute_select=0) every group recomputes
            // all pairs.
            std::vector<int32_t> gene_strata;
            if (block_ranking) {
                std::vector<double> edges_host(static_cast<size_t>(n_strata) + 1);
                TENEX_CUDA_CHECK(cudaMemcpyAsync(edges_host.data(), stratum_edges.get(),
                                                 (n_strata + 1) * sizeof(double), cudaMemcpyDeviceToHost, stream));
                TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
                bool monotone = true;
                for (int k = 0; k <= n_strata; ++k) {
                    if (std::isnan(edges_host[k]) || (k > 0 && !(edges_host[k - 1] <= edges_host[k]))) monotone = false;
                }
                for (int gene = 0; gene < n_vars && monotone; ++gene) {
                    if (std::isnan(sparsity_host[gene])) monotone = false;
                }
                const char* select_switch = tenex_hooks::get("native_pooled_recompute_select");
                if (select_switch != nullptr && std::string(select_switch) == "0") monotone = false;
                if (monotone) {
                    gene_strata.resize(n_vars);
                    for (int gene = 0; gene < n_vars; ++gene) {
                        // The search of stratum_range_kernel.
                        const double key = sparsity_host[gene];
                        int lower = 0;
                        int upper = n_strata + 1;
                        while (lower < upper) {
                            const int middle = (lower + upper) >> 1;
                            if (key < edges_host[middle]) upper = middle;
                            else lower = middle + 1;
                        }
                        gene_strata[gene] = std::max(0, std::min(n_strata - 1, lower - 1));
                    }
                }
            }
            result.timings["pooled_recompute_selection"] = gene_strata.empty() ? 0.0 : 1.0;

            DeviceBuffer<uint64_t> stratum_counts(n_strata);
            TENEX_CUDA_CHECK(cudaMemsetAsync(stratum_counts.get(), 0,
                                             static_cast<size_t>(n_strata) * sizeof(uint64_t), stream));
            // The tail cells of every stratum (pool_tail_counts_kernel), from the statistics sweep.
            const size_t tail_cells = static_cast<size_t>(n_strata) * (kTailCells + 1);
            DeviceBuffer<unsigned long long> tail_counts(tail_cells);
            TENEX_CUDA_CHECK(cudaMemsetAsync(tail_counts.get(), 0, tail_cells * sizeof(unsigned long long), stream));
            DeviceBuffer<unsigned int> valid_bits(static_cast<size_t>(valid_words));
            TENEX_CUDA_CHECK(cudaMemsetAsync(valid_bits.get(), 0, valid_words * sizeof(unsigned int), stream));
            const int padded = next_power_of_two(S);
            const size_t pooled_shared = static_cast<size_t>(padded) *
                (sizeof(float) + 2 * sizeof(double) + sizeof(int32_t));
            DeviceBuffer<float> store_slots[2];
            DeviceBuffer<float> observed_slots[2];
            for (int slot = 0; slot < (overlap ? 2 : 1); ++slot) {
                store_slots[slot].reset(static_cast<size_t>(statistics_tile) * S);
                observed_slots[slot].reset(static_cast<size_t>(statistics_tile));
            }
            DeviceBuffer<float> tile_mean(statistics_tile);
            DeviceBuffer<float> tile_std(statistics_tile);
            DeviceBuffer<float> tile_effective(statistics_tile);
            DeviceBuffer<double> tile_z(statistics_tile);
            DeviceBuffer<double> tile_means(statistics_tile);
            DeviceBuffer<double> tile_ss(statistics_tile);
            DeviceBuffer<uint8_t> tile_valid(statistics_tile);
            DeviceBuffer<int32_t> tile_strata(statistics_tile);
            // A sweep over the tiles: the copies of tile k + 1 (copy stream, slot (k + 1) % 2) are issued after the
            // kernels of tile k (stream, slot k % 2), so that the host staging and the transfer of the next tile
            // run while the device computes this one; the events order the reuse of the slots.
            const cudaStream_t copy_stream = overlap ? copy_stream_guard->get() : stream;
            // (the copy stream is waited for here on the way out, before the buffers and host arrays above that its
            // copies use go: the stream itself was made before the plans)
            struct CopyStreamWait {
                cudaStream_t stream;
                ~CopyStreamWait() { cudaStreamSynchronize(stream); }
            } copy_stream_wait{copy_stream};
            struct SlotEvents {
                cudaEvent_t copied[2] = {nullptr, nullptr};
                cudaEvent_t released[2] = {nullptr, nullptr};
                ~SlotEvents() {
                    for (cudaEvent_t event : copied) if (event != nullptr) cudaEventDestroy(event);
                    for (cudaEvent_t event : released) if (event != nullptr) cudaEventDestroy(event);
                }
            } slot_events;
            if (overlap) {
                for (int slot = 0; slot < 2; ++slot) {
                    TENEX_CUDA_CHECK(cudaEventCreateWithFlags(&slot_events.copied[slot], cudaEventDisableTiming));
                    TENEX_CUDA_CHECK(cudaEventCreateWithFlags(&slot_events.released[slot], cudaEventDisableTiming));
                }
            }
            // (The ranking over tiles has statistics_tile == tile.)
            const int64_t n_tiles = (n_pairs + statistics_tile - 1) / statistics_tile;
            const auto sweep = [&](bool with_observed, const auto& compute, const auto& finish) {
                const auto fetch = [&](int64_t k) {
                    const int slot = overlap ? static_cast<int>(k & 1) : 0;
                    const int64_t begin = k * statistics_tile;
                    const int64_t count = std::min<int64_t>(statistics_tile, n_pairs - begin);
                    if (overlap) TENEX_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, slot_events.released[slot], 0));
                    load_store_tile(begin, count, store_slots[slot].get(), copy_stream);
                    if (with_observed && tile_ring) {
                        tile_ring->upload(observed_slots[slot].get(), host_te + begin, count * sizeof(float), copy_stream);
                    } else if (with_observed) {
                        TENEX_CUDA_CHECK(cudaMemcpyAsync(observed_slots[slot].get(), host_te + begin, count * sizeof(float),
                                                         cudaMemcpyHostToDevice, copy_stream));
                    }
                    if (overlap) TENEX_CUDA_CHECK(cudaEventRecord(slot_events.copied[slot], copy_stream));
                };
                if (n_tiles > 0) fetch(0);
                for (int64_t k = 0; k < n_tiles; ++k) {
                    const int slot = overlap ? static_cast<int>(k & 1) : 0;
                    const int64_t begin = k * statistics_tile;
                    const int64_t count = std::min<int64_t>(statistics_tile, n_pairs - begin);
                    if (overlap) TENEX_CUDA_CHECK(cudaStreamWaitEvent(stream, slot_events.copied[slot], 0));
                    compute(begin, count, store_slots[slot].get(), observed_slots[slot].get());
                    TENEX_CUDA_CHECK(cudaGetLastError());
                    if (overlap) TENEX_CUDA_CHECK(cudaEventRecord(slot_events.released[slot], stream));
                    if (overlap) {
                        if (k + 1 < n_tiles) fetch(k + 1);
                        finish(begin, count);
                    } else {
                        // One slot: the tile is finished before the next one is written into it.
                        finish(begin, count);
                        if (k + 1 < n_tiles) fetch(k + 1);
                    }
                }
            };
            // The statistics and the strata of a tile from its surrogate values and observed TE.
            const auto tile_statistics = [&](int64_t begin, int64_t count, const float* tile_store,
                                             const float* tile_observed) {
                launch_pooled_pair_statistics(
                    tile_observed, tile_store, tile_mean.get(), tile_std.get(),
                    tile_effective.get(), tile_z.get(), tile_means.get(), tile_ss.get(),
                    tile_valid.get(), count, S, padded, min_distinct_used, 1, count, pooled_shared, stream);
                stratum_range_kernel<<<launch_grid(count), kBlock, 0, stream>>>(
                    sparsity.get(), stratum_edges.get(), source_ids.get(), n_vars, n_sources, begin, count,
                    n_strata, tile_strata.get());
                TENEX_CUDA_CHECK(cudaGetLastError());
            };

            // Queries of a group: the segment of stratum first + k starts at upper[k] (the bound of its pairs).
            DeviceBuffer<double> query_values;
            DeviceBuffer<int32_t> query_pairs;
            DeviceBuffer<int64_t> segment_starts;
            DeviceBuffer<unsigned long long> cursors;
            std::vector<int64_t> upper;
            // A window of a stratum ranked in windows: its pairs [begin, end) and its valid queries (begin -1: the group
            // holds whole strata).
            struct Window {
                int64_t begin = -1;
                int64_t end = 0;
                int64_t queries = 0;
            };
            std::vector<Window> group_windows(groups.size());
            const auto prepare_group = [&](int first, int last, const Window& window = Window{}) {
                const int n_group = last - first;
                upper.assign(static_cast<size_t>(n_group) + 1, 0);
                for (int k = 0; k < n_group; ++k) upper[k + 1] = upper[k] + static_cast<int64_t>(stratum_pairs[first + k]);
                if (window.begin >= 0) upper[1] = window.queries;
                // (the pairs of the queries while they are gathered and sorted, then the counters of their ranking:
                // one counter for each query and one for each stratum, of 8 bytes in a group with 64-bit counters,
                // in the same allocation, query_sizes)
                bool wide_group = false;
                for (int k = 0; k < n_group; ++k) wide_group = wide_group || wide_stratum(first + k);
                const int64_t counter_slots = (upper[n_group] + n_group) * (wide_group ? 2 : 1);
                const size_t query_count = static_cast<size_t>(std::max<int64_t>(upper[n_group], 1));
                const size_t pair_count = static_cast<size_t>(std::max<int64_t>({upper[n_group], counter_slots, 1}));
                // The buffers of the group are made in the memory that the device holds now: the plan of the groups
                // read the room before the sweeps, and the device can hold less when the group starts (beside the
                // part of the free memory that it keeps beside another context). A group whose buffers do not fit is
                // refused before they are made, in the wording of the call.
                query_values.release();
                query_pairs.release();
                segment_starts.release();
                cursors.release();
                {
                    // (the test hook native_pooled_take_at_group=bytes makes the first group after the hook is
                    // set take the free memory of the device but that many bytes outside the plans, as another
                    // process would during the sweeps, and give it back when that group runs out of memory; it
                    // reports what it took as pooled_taken_bytes. Each setting of the hook is a new value of
                    // test_hooks.h, at its own address, so each one arms one group.)
                    static std::atomic<const char*> taken{nullptr};
                    static void* taken_pointer = nullptr;
                    static size_t taken_bytes = 0;
                    const char* take_switch = tenex_hooks::get("native_pooled_take_at_group");
                    if (take_switch != nullptr && take_switch[0] != '\0' &&
                        taken.exchange(take_switch) != take_switch) {
                        if (taken_pointer != nullptr) (void)cudaFree(taken_pointer);   // (of an earlier setting)
                        taken_pointer = nullptr;
                        taken_bytes = 0;
                        size_t free_bytes = 0, total_bytes = 0;
                        TENEX_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
                        const size_t leave = static_cast<size_t>(std::max<long long>(0, std::atoll(take_switch)));
                        const size_t take =
                            free_bytes > leave ? (free_bytes - leave) / kDevicePageBytes * kDevicePageBytes : 0;
                        if (take > 0 && cudaMalloc(&taken_pointer, take) == cudaSuccess) taken_bytes = take;
                        (void)cudaGetLastError();
                    }
                    if (taken_bytes > 0) result.timings["pooled_taken_bytes"] = static_cast<double>(taken_bytes);
                    const std::vector<size_t> sizes{query_count * sizeof(double), pair_count * sizeof(int32_t),
                                                    static_cast<size_t>(n_group + 1) * sizeof(int64_t),
                                                    static_cast<size_t>(n_group) * sizeof(unsigned long long)};
                    const size_t need = allocated_bytes(sizes);
                    const size_t now = device_room_bytes(need);
                    if (need > now) {
                        // The device holds less than the plan read before the sweeps (another allocation took memory
                        // meanwhile): an out-of-memory error of the device, which the retry of the call runs again
                        // with smaller plans (retry_device_memory), in the wording of the call.
                        if (taken_pointer != nullptr) {
                            (void)cudaFree(taken_pointer);      // (the test switch: the other allocation ends)
                            taken_pointer = nullptr;
                        }
                        throw DeviceOutOfMemory(
                            call_refusal("the queries of a group of " + std::to_string(n_group) +
                                             " strata of the pooled surrogate test",
                                         need, now, " (" + std::to_string(upper[n_group]) + " queries)"),
                            current_device_or_none());
                    }
                }
                query_values.reset(query_count);
                query_pairs.reset(pair_count);
                segment_starts.reset(static_cast<size_t>(n_group) + 1);
                cursors.reset(static_cast<size_t>(n_group));
                TENEX_CUDA_CHECK(cudaMemcpyAsync(segment_starts.get(), upper.data(), (n_group + 1) * sizeof(int64_t),
                                                 cudaMemcpyHostToDevice, stream));
                TENEX_CUDA_CHECK(cudaMemsetAsync(cursors.get(), 0, n_group * sizeof(unsigned long long), stream));
            };

            TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
            phase_end("pooled_planning");
            // Statistics sweep: host outputs, null counts by stratum, the queries of the first group.
            if (gather_first) prepare_group(groups[0].first, groups[0].second);
            sweep(true, [&](int64_t begin, int64_t count, const float* tile_store, const float* tile_observed) {
                tile_statistics(begin, count, tile_store, tile_observed);
                count_stratum_nulls_kernel<<<launch_grid(count), kBlock, 0, stream>>>(
                    tile_strata.get(), tile_valid.get(), stratum_counts.get(), count, S);
                // (none with the symmetric guard: its pairs above every pooled value get 1 / (1 + M))
                if (!guarded) {
                    pool_tail_counts_kernel<<<launch_grid(count * S), kBlock, 0, stream>>>(
                        tile_store, tile_means.get(), tile_ss.get(), tile_valid.get(), tile_strata.get(), count, S, 1,
                        count, tail_counts.get());
                }
                pack_valid_bits_kernel<<<launch_grid(count), kBlock, 0, stream>>>(
                    tile_valid.get(), begin, count, valid_bits.get());
                if (gather_first) {
                    gather_queries_kernel<<<launch_grid(count), kBlock, 0, stream>>>(
                        tile_z.get(), tile_valid.get(), tile_strata.get(), begin, count, groups[0].first,
                        groups[0].second - groups[0].first, segment_starts.get(), cursors.get(), query_values.get(),
                        query_pairs.get());
                }
            }, [&](int64_t begin, int64_t count) {
                if (host_moments) {
                    TENEX_CUDA_CHECK(cudaMemcpyAsync(host_mean + begin, tile_mean.get(), count * sizeof(float),
                                                     cudaMemcpyDeviceToHost, stream));
                    TENEX_CUDA_CHECK(cudaMemcpyAsync(host_std + begin, tile_std.get(), count * sizeof(float),
                                                     cudaMemcpyDeviceToHost, stream));
                }
                TENEX_CUDA_CHECK(cudaMemcpyAsync(host_effective + begin, tile_effective.get(), count * sizeof(float),
                                                 cudaMemcpyDeviceToHost, stream));
                if (keep_z) {
                    TENEX_CUDA_CHECK(cudaMemcpyAsync(host_z + begin, tile_z.get(), count * sizeof(double),
                                                     cudaMemcpyDeviceToHost, stream));
                    TENEX_CUDA_CHECK(cudaMemcpyAsync(host_valid + begin, tile_valid.get(), count,
                                                     cudaMemcpyDeviceToHost, stream));
                }
                if (stored_rows > 0) {
                    // (One tile slot in the recomputation, read here before the next tile is computed into it.)
                    TENEX_CUDA_CHECK(cudaMemcpy2DAsync(
                        partial_store + begin, pairs_size * sizeof(float), store_slots[0].get(), count * sizeof(float),
                        count * sizeof(float), stored_rows, cudaMemcpyDeviceToHost, stream));
                }
                if (block_ranking) {
                    TENEX_CUDA_CHECK(cudaMemcpyAsync(host_means + begin, tile_means.get(), count * sizeof(double),
                                                     cudaMemcpyDeviceToHost, stream));
                    TENEX_CUDA_CHECK(cudaMemcpyAsync(host_sums_of_squares + begin, tile_ss.get(),
                                                     count * sizeof(double), cudaMemcpyDeviceToHost, stream));
                }
                TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
            });
            std::vector<uint64_t> host_stratum_counts(n_strata);
            TENEX_CUDA_CHECK(cudaMemcpyAsync(host_stratum_counts.data(), stratum_counts.get(),
                                             static_cast<size_t>(n_strata) * sizeof(uint64_t),
                                             cudaMemcpyDeviceToHost, stream));
            std::vector<PoolTail> tails(static_cast<size_t>(n_strata));
            {
                std::vector<unsigned long long> host_tail(tail_cells);
                TENEX_CUDA_CHECK(cudaMemcpyAsync(host_tail.data(), tail_counts.get(),
                                                 tail_cells * sizeof(unsigned long long), cudaMemcpyDeviceToHost,
                                                 stream));
                TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
                for (int k = 0; k < n_strata; ++k) {
                    tails[k] = fit_pool_tail(host_tail.data() + static_cast<size_t>(k) * (kTailCells + 1),
                                             host_stratum_counts[k]);
                }
                tail_counts.release();
            }
            TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
            phase_end("pooled_statistics_sweep");
            if (any_split) {
                // The windows of the strata ranked in windows: chunks of window_queries consecutive pairs (each holds at
                // most that many queries of the stratum) counted from the host copies of the observed z and validity,
                // then joined while their queries fit one window.
                std::vector<std::pair<int, int>> expanded;
                std::vector<int64_t> expanded_spaces;
                std::vector<Window> expanded_windows;
                const int64_t n_chunks = (n_pairs + window_queries - 1) / window_queries;
                for (size_t g = 0; g < groups.size(); ++g) {
                    const int k = groups[g].first;
                    if (groups[g].second - k != 1 || !split_stratum[k]) {
                        expanded.push_back(groups[g]);
                        expanded_spaces.push_back(group_spaces[g]);
                        expanded_windows.push_back(Window{});
                        continue;
                    }
                    std::vector<unsigned long long> chunk_queries(static_cast<size_t>(n_chunks), 0);
                    DeviceBuffer<unsigned long long> tile_counts(static_cast<size_t>(tile / window_queries + 2));
                    for (int64_t begin = 0; begin < n_pairs; begin += tile) {
                        const int64_t count = std::min<int64_t>(tile, n_pairs - begin);
                        const int64_t first_chunk = begin / window_queries;
                        const int64_t chunks = (begin + count - 1) / window_queries - first_chunk + 1;
                        TENEX_CUDA_CHECK(cudaMemcpyAsync(tile_valid.get(), host_valid + begin, count,
                                                         cudaMemcpyHostToDevice, stream));
                        TENEX_CUDA_CHECK(cudaMemsetAsync(tile_counts.get(), 0, chunks * sizeof(unsigned long long),
                                                         stream));
                        stratum_range_kernel<<<launch_grid(count), kBlock, 0, stream>>>(
                            sparsity.get(), stratum_edges.get(), source_ids.get(), n_vars, n_sources, begin, count,
                            n_strata, tile_strata.get());
                        count_window_queries_kernel<<<launch_grid(count), kBlock, 0, stream>>>(
                            tile_valid.get(), tile_strata.get(), begin, count, k, window_queries, first_chunk,
                            tile_counts.get());
                        TENEX_CUDA_CHECK(cudaGetLastError());
                        std::vector<unsigned long long> counts(static_cast<size_t>(chunks));
                        TENEX_CUDA_CHECK(cudaMemcpyAsync(counts.data(), tile_counts.get(),
                                                         chunks * sizeof(unsigned long long), cudaMemcpyDeviceToHost,
                                                         stream));
                        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
                        for (int64_t c = 0; c < chunks; ++c) chunk_queries[first_chunk + c] += counts[c];
                    }
                    Window window;
                    for (int64_t c = 0; c <= n_chunks; ++c) {
                        const int64_t more = c < n_chunks ? static_cast<int64_t>(chunk_queries[c]) : 0;
                        if (c == n_chunks || (window.begin >= 0 && window.queries + more > window_queries)) {
                            if (window.begin >= 0 && window.queries > 0) {
                                expanded.emplace_back(k, k + 1);
                                expanded_spaces.push_back(
                                    staged_space(window.queries, 1, window.queries, group_capacity, wide_stratum(k)));
                                expanded_windows.push_back(window);
                            }
                            window = Window{};
                        }
                        if (c == n_chunks) break;
                        if (window.begin < 0) window.begin = c * window_queries;
                        window.end = std::min<int64_t>(n_pairs, (c + 1) * window_queries);
                        window.queries += more;
                    }
                }
                const char* items = tenex_hooks::get("native_pooled_staged_items");
                if (items != nullptr && items[0] != '\0') {
                    for (int64_t& space : expanded_spaces) space = std::min(space, std::max<int64_t>(2, std::atoll(items)));
                }
                groups = std::move(expanded);
                group_spaces = std::move(expanded_spaces);
                group_windows = std::move(expanded_windows);
                result.timings["pooled_groups"] = static_cast<double>(groups.size());
                phase_end("pooled_windows");
            }
            std::fill(host_pvalues, host_pvalues + n_pairs, 1.0f);
            // Ranking by blocks: the buffers of the statistics tiles that the gathers do not use (surrogate values,
            // observed TE, mean, std, effective TE, moments: 4 S + 32 bytes per pair of a tile) make room for the
            // blocks (25 bytes per pair, whole targets): the planned block size; the ranking of each group adds the
            // memory that its queries leave (rank_and_count).
            int64_t block_pairs = 0;
            bool block_forced = false;
            if (block_ranking) {
                // (The ranking takes the tile bytes of the plan, `tile` pairs, beside the queries of a group.)
                const int64_t freed = tile * (4LL * S + 32);
                for (DeviceBuffer<float>& slot : store_slots) slot.release();
                for (DeviceBuffer<float>& slot : observed_slots) slot.release();
                tile_mean.release();
                tile_std.release();
                tile_effective.release();
                tile_means.release();
                tile_ss.release();
                if (statistics_tile != tile) {
                    tile_z.reset(static_cast<size_t>(tile));
                    tile_valid.reset(static_cast<size_t>(tile));
                    tile_strata.reset(static_cast<size_t>(tile));
                }
                block_pairs = std::max<int64_t>(1, freed / 25 / (n_vars - 1)) * (n_vars - 1);
                // (The test hook native_pooled_block_pairs sets the block size.)
                const char* block_override = tenex_hooks::get("native_pooled_block_pairs");
                if (block_override != nullptr && block_override[0] != '\0') {
                    block_pairs = std::max<int64_t>(1, std::atoll(block_override) / (n_vars - 1)) * (n_vars - 1);
                    block_forced = true;
                }
                block_pairs = std::min<int64_t>(block_pairs, n_pairs);
            }
            // Device memory that the plan keeps for the class launches beside the tiles and the queries of a group.
            const int64_t launch_reserve = static_cast<int64_t>(free_bytes) - tile_bytes - planned_capacity;
            result.timings["pooled_block_pairs"] = static_cast<double>(block_pairs);
            // Pairs recomputed by the ranking, in passes over all pairs (summed over the surrogates and groups).
            double ranking_pairs = 0.0;

            // Host copies of the sorted pairs of a group and of their p-values (8 bytes per query of the largest
            // group).
            int64_t largest_group = 0;
            for (size_t g = 0; g < groups.size(); ++g) {
                int64_t queries = 0;
                for (int k = groups[g].first; k < groups[g].second; ++k) {
                    queries += static_cast<int64_t>(host_stratum_counts[k] / S);
                }
                if (group_windows[g].begin >= 0) queries = group_windows[g].queries;
                largest_group = std::max(largest_group, queries);
            }
            PlainHostArray query_host(static_cast<size_t>(std::max<int64_t>(largest_group, 1)) * 8);
            query_host.touch();
            int32_t* host_sorted_pairs = reinterpret_cast<int32_t*>(query_host.data.get());
            float* host_query_pvalues =
                reinterpret_cast<float*>(query_host.data.get()) + std::max<int64_t>(largest_group, 1);

            for (size_t g = 0; g < groups.size(); ++g) {
                const int first = groups[g].first;
                const int n_group = groups[g].second - first;
                const Window& window = group_windows[g];
                if (g > 0 || !gather_first) {
                    // Later groups (every group with the ranking by blocks) gather their queries from the host copies
                    // of the observed z and validity (a window from its pairs).
                    prepare_group(first, groups[g].second, window);
                    const int64_t pairs_begin = window.begin >= 0 ? window.begin : 0;
                    const int64_t pairs_end = window.begin >= 0 ? window.end : n_pairs;
                    for (int64_t begin = pairs_begin; begin < pairs_end; begin += tile) {
                        const int64_t count = std::min<int64_t>(tile, pairs_end - begin);
                        TENEX_CUDA_CHECK(cudaMemcpyAsync(tile_z.get(), host_z + begin, count * sizeof(double),
                                                         cudaMemcpyHostToDevice, stream));
                        TENEX_CUDA_CHECK(cudaMemcpyAsync(tile_valid.get(), host_valid + begin, count,
                                                         cudaMemcpyHostToDevice, stream));
                        stratum_range_kernel<<<launch_grid(count), kBlock, 0, stream>>>(
                            sparsity.get(), stratum_edges.get(), source_ids.get(), n_vars, n_sources, begin, count,
                            n_strata, tile_strata.get());
                        gather_queries_kernel<<<launch_grid(count), kBlock, 0, stream>>>(
                            tile_z.get(), tile_valid.get(), tile_strata.get(), begin, count, first, n_group,
                            segment_starts.get(), cursors.get(), query_values.get(), query_pairs.get());
                        TENEX_CUDA_CHECK(cudaGetLastError());
                        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
                    }
                }
                phase_end("pooled_gather_sweeps");
                // Valid queries of each stratum (S nulls each) and the dense layout of the sorted segments.
                std::vector<int64_t> dense(static_cast<size_t>(n_group) + 1, 0);
                int64_t widest = 0;
                for (int k = 0; k < n_group; ++k) {
                    const int64_t queries = window.begin >= 0 ? window.queries
                                                              : static_cast<int64_t>(host_stratum_counts[first + k] / S);
                    dense[k + 1] = dense[k] + queries;
                    widest = std::max(widest, queries);
                }
                const int64_t n_queries = dense[n_group];
                if (n_queries == 0) continue;
                // Sort every segment by value (ties in any order: equal queries get equal counts); the sorted
                // values move down to their dense place (never past a segment not yet sorted), the sorted pairs
                // go to the host.
                {
                    const int64_t space = staged_sort ? std::min<int64_t>(widest, group_spaces[g]) : widest;
                    DeviceBuffer<double> sorted_values(static_cast<size_t>(std::max<int64_t>(space, 1)));
                    DeviceBuffer<int32_t> sorted_pairs(static_cast<size_t>(std::max<int64_t>(space, 1)));
                    DeviceBuffer<uint8_t> temporary;
                    // Sorts `count` queries (values, pairs) into sorted_values / sorted_pairs.
                    const auto sort_queries = [&](const double* values, const int32_t* pairs, int64_t count,
                                                  double* out_values, int32_t* out_pairs) {
                        size_t sort_bytes = 0;
                        TENEX_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
                            nullptr, sort_bytes, values, out_values, pairs, out_pairs, static_cast<int>(count), 0,
                            sizeof(double) * 8, stream));
                        if (temporary.size() < sort_bytes) temporary.reset(sort_bytes);
                        TENEX_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
                            temporary.get(), sort_bytes, values, out_values, pairs, out_pairs, static_cast<int>(count),
                            0, sizeof(double) * 8, stream));
                    };
                    // Staged sort: value ranges of at most `space` queries, in increasing order, each gathered,
                    // sorted and sent to the host (pairs to their place, values to a host copy of the segment that
                    // returns to the dense place once the whole segment has been read).
                    std::vector<double> staged_values;
                    // (buffers of the staged sort only for a group with a segment above its space)
                    const bool stages = staged_sort && widest > space;
                    DeviceBuffer<RangeLevel> chain_device(stages ? kRangeDepth + 1 : 0);
                    DeviceBuffer<unsigned int> range_counts(stages ? kRankBuckets : 0);
                    DeviceBuffer<unsigned long long> range_scalars(stages ? 3 : 0);
                    const auto staged_segment = [&](int k, int64_t segment) {
                        const double* values = query_values.get() + upper[k];
                        const int32_t* pairs = query_pairs.get() + upper[k];
                        staged_values.resize(static_cast<size_t>(segment));
                        int64_t written = 0;
                        std::vector<RangeLevel> chain;
                        const auto upload_chain = [&]() {
                            if (!chain.empty()) {
                                TENEX_CUDA_CHECK(cudaMemcpyAsync(chain_device.get(), chain.data(),
                                                                 chain.size() * sizeof(RangeLevel),
                                                                 cudaMemcpyHostToDevice, stream));
                            }
                        };
                        const auto emit = [&](int64_t count) {
                            upload_chain();
                            TENEX_CUDA_CHECK(cudaMemsetAsync(range_scalars.get(), 0, sizeof(unsigned long long), stream));
                            gather_range_kernel<<<launch_grid(segment), kBlock, 0, stream>>>(
                                values, pairs, segment, chain_device.get(), static_cast<int>(chain.size()),
                                sorted_values.get(), sorted_pairs.get(), range_scalars.get());
                            TENEX_CUDA_CHECK(cudaGetLastError());
                            // The gathered range is sorted into a second buffer of its size (part of the planned space).
                            DeviceBuffer<double> out_values(static_cast<size_t>(count));
                            DeviceBuffer<int32_t> out_pairs(static_cast<size_t>(count));
                            sort_queries(sorted_values.get(), sorted_pairs.get(), count, out_values.get(), out_pairs.get());
                            TENEX_CUDA_CHECK(cudaMemcpyAsync(host_sorted_pairs + dense[k] + written, out_pairs.get(),
                                                             count * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                            TENEX_CUDA_CHECK(cudaMemcpyAsync(staged_values.data() + written, out_values.get(),
                                                             count * sizeof(double), cudaMemcpyDeviceToHost, stream));
                            TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
                            written += count;
                        };
                        std::function<void(int64_t)> split = [&](int64_t count) {
                            if (count == 0) return;
                            if (count <= space || static_cast<int>(chain.size()) >= kRangeDepth) {
                                // (A range that cannot be split below the space, possible only with more equal
                                // values than the space holds, takes buffers of its own size.)
                                if (count > space) {
                                    sorted_values.reset(static_cast<size_t>(count));
                                    sorted_pairs.reset(static_cast<size_t>(count));
                                }
                                emit(count);
                                return;
                            }
                            // Extremes of the range, then counts by bucket between them.
                            upload_chain();
                            const unsigned long long initial[2] = {~0ULL, 0ULL};
                            TENEX_CUDA_CHECK(cudaMemcpyAsync(range_scalars.get(), initial, sizeof(initial),
                                                             cudaMemcpyHostToDevice, stream));
                            range_extremes_kernel<<<launch_grid(segment), kBlock, 0, stream>>>(
                                values, segment, chain_device.get(), static_cast<int>(chain.size()), range_scalars.get());
                            unsigned long long extremes[2] = {0, 0};
                            TENEX_CUDA_CHECK(cudaMemcpyAsync(extremes, range_scalars.get(), sizeof(extremes),
                                                             cudaMemcpyDeviceToHost, stream));
                            TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
                            const auto key_value = [](unsigned long long key) {
                                const unsigned long long bits = (key >> 63) != 0 ? (key & 0x7FFFFFFFFFFFFFFFULL) : ~key;
                                return tnx_fdr::bits_double(bits);
                            };
                            const double lo = key_value(extremes[0]);
                            const double hi = key_value(extremes[1]);
                            if (!(hi > lo)) {
                                // All queries of the range are equal and more than the space holds: they are gathered
                                // from windows of `space` positions of the segment, each into the space without a sort
                                // (equal queries in any order get equal counts).
                                for (int64_t from = 0; from < segment; from += space) {
                                    const int64_t span = std::min<int64_t>(space, segment - from);
                                    upload_chain();
                                    TENEX_CUDA_CHECK(cudaMemsetAsync(range_scalars.get(), 0, sizeof(unsigned long long),
                                                                     stream));
                                    gather_range_kernel<<<launch_grid(span), kBlock, 0, stream>>>(
                                        values + from, pairs + from, span, chain_device.get(),
                                        static_cast<int>(chain.size()), sorted_values.get(), sorted_pairs.get(),
                                        range_scalars.get());
                                    TENEX_CUDA_CHECK(cudaGetLastError());
                                    unsigned long long taken = 0;
                                    TENEX_CUDA_CHECK(cudaMemcpyAsync(&taken, range_scalars.get(), sizeof(taken),
                                                                     cudaMemcpyDeviceToHost, stream));
                                    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
                                    if (taken == 0) continue;
                                    TENEX_CUDA_CHECK(cudaMemcpyAsync(host_sorted_pairs + dense[k] + written,
                                                                     sorted_pairs.get(), taken * sizeof(int32_t),
                                                                     cudaMemcpyDeviceToHost, stream));
                                    TENEX_CUDA_CHECK(cudaMemcpyAsync(staged_values.data() + written, sorted_values.get(),
                                                                     taken * sizeof(double), cudaMemcpyDeviceToHost,
                                                                     stream));
                                    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
                                    written += static_cast<int64_t>(taken);
                                }
                                return;
                            }
                            double scale = static_cast<double>(kRankBuckets) / (hi - lo);
                            if (!std::isfinite(scale)) scale = 0.0;
                            TENEX_CUDA_CHECK(cudaMemsetAsync(range_counts.get(), 0, kRankBuckets * sizeof(unsigned int),
                                                             stream));
                            range_histogram_kernel<<<launch_grid(segment), kBlock, 0, stream>>>(
                                values, segment, chain_device.get(), static_cast<int>(chain.size()), lo, hi, scale,
                                range_counts.get());
                            std::vector<unsigned int> counts(kRankBuckets);
                            TENEX_CUDA_CHECK(cudaMemcpyAsync(counts.data(), range_counts.get(),
                                                             kRankBuckets * sizeof(unsigned int), cudaMemcpyDeviceToHost,
                                                             stream));
                            TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
                            int run_first = 0;
                            int64_t run = 0;
                            const auto flush = [&](int last_bucket) {
                                if (run > 0) {
                                    chain.push_back(RangeLevel{lo, hi, scale, run_first, last_bucket});
                                    split(run);
                                    chain.pop_back();
                                }
                                run = 0;
                            };
                            for (int b = 0; b < kRankBuckets; ++b) {
                                const int64_t c = counts[b];
                                if (c == 0) continue;
                                if (run > 0 && run + c > space) flush(b - 1);
                                if (run == 0) run_first = b;
                                run += c;
                                if (run > space) flush(b);   // one bucket above the space: split further
                            }
                            flush(kRankBuckets - 1);
                        };
                        split(segment);
                        TENEX_CUDA_CHECK(cudaMemcpyAsync(query_values.get() + dense[k], staged_values.data(),
                                                         segment * sizeof(double), cudaMemcpyHostToDevice, stream));
                        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
                        if (written != segment) throw std::logic_error("the staged sort lost queries");
                    };
                    for (int k = 0; k < n_group; ++k) {
                        const int64_t segment = dense[k + 1] - dense[k];
                        if (segment == 0) continue;
                        if (staged_sort && segment > space) {
                            staged_segment(k, segment);
                            continue;
                        }
                        sort_queries(query_values.get() + upper[k], query_pairs.get() + upper[k], segment,
                                     sorted_values.get(), sorted_pairs.get());
                        TENEX_CUDA_CHECK(cudaMemcpyAsync(query_values.get() + dense[k], sorted_values.get(),
                                                         segment * sizeof(double), cudaMemcpyDeviceToDevice, stream));
                        TENEX_CUDA_CHECK(cudaMemcpyAsync(host_sorted_pairs + dense[k], sorted_pairs.get(),
                                                         segment * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
                    }
                }
                // (the pair buffer stays: it holds the counters of the ranking)
                phase_end("pooled_sorts");
                TENEX_CUDA_CHECK(cudaMemcpyAsync(segment_starts.get(), dense.data(), (n_group + 1) * sizeof(int64_t),
                                                 cudaMemcpyHostToDevice, stream));
                // Samples of the sorted segments (every kRankSampleSpacing-th query): the ranking searches the samples
                // (small, cached) and then a window of kRankSampleSpacing queries. The test hook
                // native_pooled_buckets=0 searches the whole segment (the reference of the tests).
                const char* bucket_switch = tenex_hooks::get("native_pooled_buckets");
                const bool use_samples = !(bucket_switch != nullptr && std::string(bucket_switch) == "0");
                std::vector<int64_t> sample_offsets(static_cast<size_t>(n_group) + 1, 0);
                for (int k = 0; k < n_group; ++k) {
                    sample_offsets[k + 1] = sample_offsets[k] +
                        (dense[k + 1] - dense[k] + kRankSampleSpacing - 1) / kRankSampleSpacing;
                }
                DeviceBuffer<double> segment_samples(
                    use_samples ? static_cast<size_t>(std::max<int64_t>(sample_offsets[n_group], 1)) : 0);
                DeviceBuffer<int64_t> sample_starts(use_samples ? static_cast<size_t>(n_group) + 1 : 0);
                if (use_samples) {
                    TENEX_CUDA_CHECK(cudaMemcpyAsync(sample_starts.get(), sample_offsets.data(),
                                                     (n_group + 1) * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
                    for (int k = 0; k < n_group; ++k) {
                        const int64_t segment = dense[k + 1] - dense[k];
                        if (segment == 0) continue;
                        segment_samples_kernel<<<launch_grid((segment + kRankSampleSpacing - 1) / kRankSampleSpacing),
                                                 kBlock, 0, stream>>>(
                            query_values.get(), dense[k], segment, segment_samples.get() + sample_offsets[k]);
                    }
                    TENEX_CUDA_CHECK(cudaGetLastError());
                }
                // Counters of the ranking: 32 bits when no stratum of the group has 2^32 nulls or more.
                uint64_t most_nulls = 0;
                for (int k = 0; k < n_group; ++k) most_nulls = std::max(most_nulls, host_stratum_counts[first + k]);
                // (The test hook native_pooled_counters=64 selects the 64-bit counters.)
                const char* counter_bits = tenex_hooks::get("native_pooled_counters");
                const bool narrow = most_nulls < (uint64_t{1} << 32) &&
                    !(counter_bits != nullptr && std::string(counter_bits) == "64");
                // Ranking by sorted nulls (default): the nulls of a range of pairs of a tile are written by stratum,
                // sorted, and counted in blocks against the queries between the ranks of the first and last null of
                // the block. Its buffers (two of 8 bytes per null and the sort workspace) take the device memory
                // that the plan of the group gave to the sort of the queries, which is free during the ranking, so
                // the groups do not change. (Without the samples every null is ranked by its own search.)
                const bool merge_ranks = use_samples;
                int64_t widest_upper = 0;
                for (int k = 0; k < n_group; ++k) {
                    widest_upper = std::max<int64_t>(widest_upper, static_cast<int64_t>(stratum_pairs[first + k]));
                }
                if (window.begin >= 0) widest_upper = window.queries;
                const int64_t planned_space = staged_sort ? std::min<int64_t>(widest_upper, group_spaces[g]) : widest_upper;
                // (the null buffers also take what the queries and counters of the group leave of its capacity)
                const int64_t rank_reserve = std::max<int64_t>(
                    static_cast<int64_t>(allocated_bytes(sort_sizes(staged_sort && planned_space < widest_upper,
                                                                    planned_space))),
                    group_capacity - static_cast<int64_t>(allocated_bytes(query_sizes(n_queries, n_group, !narrow))));
                const auto null_sort_bytes = [&](int64_t items) {
                    size_t bytes = 0;
                    TENEX_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(
                        nullptr, bytes, static_cast<const double*>(nullptr), static_cast<double*>(nullptr),
                        static_cast<int>(items), 0, sizeof(double) * 8, stream));
                    return static_cast<int64_t>(bytes);
                };
                // The null buffers hold the nulls of the group when the rank reserve holds them (with the sort workspace),
                // else as many as it holds, at least the S nulls of one pair; the sort addresses them with int.
                int64_t null_capacity = 0;
                if (merge_ranks) {
                    int64_t group_nulls = 0;
                    for (int k = 0; k < n_group; ++k) group_nulls += static_cast<int64_t>(host_stratum_counts[first + k]);
                    int64_t low = S;
                    int64_t high = std::max<int64_t>(S, std::min(group_nulls, sort_limit));
                    while (low < high) {
                        const int64_t middle = low + (high - low + 1) / 2;
                        const std::vector<size_t> null_sizes{static_cast<size_t>(middle) * sizeof(double),
                                                             static_cast<size_t>(middle) * sizeof(double),
                                                             static_cast<size_t>(null_sort_bytes(middle))};
                        if (static_cast<int64_t>(allocated_bytes(null_sizes)) <= rank_reserve) low = middle;
                        else high = middle - 1;
                    }
                    null_capacity = low;
                    // The ranking makes the null buffers and the counts and offsets of the nulls in the memory that the
                    // device holds now (after the sort of the queries released its space, in pages that the driver
                    // gives as it does; the counters take the pair buffer of the group): the null buffers take at most
                    // what that memory leaves, counted with the counts and offsets in the order made
                    // (allocated_bytes), at least the S nulls of one pair.
                    const auto rank_sizes = [&](int64_t nulls) {
                        return std::vector<size_t>{static_cast<size_t>(nulls) * sizeof(double),
                                                   static_cast<size_t>(nulls) * sizeof(double),
                                                   static_cast<size_t>(std::max<int64_t>(null_sort_bytes(nulls), 1)),
                                                   static_cast<size_t>(2 * n_group) * sizeof(unsigned long long),
                                                   static_cast<size_t>(n_group + 1) * sizeof(int64_t)};
                    };
                    const auto rank_need = [&](int64_t capacity) {
                        return allocated_bytes(rank_sizes(std::max<int64_t>(1, capacity / S) * S));
                    };
                    const size_t now = plannable_device_bytes(rank_need(null_capacity));
                    if (rank_need(null_capacity) > now) {
                        low = S;
                        high = null_capacity;
                        while (low < high) {
                            const int64_t middle = low + (high - low + 1) / 2;
                            if (rank_need(middle) <= now) low = middle;
                            else high = middle - 1;
                        }
                        null_capacity = low;
                    }
                }
                result.timings["pooled_rank_merge"] = merge_ranks ? 1.0 : 0.0;
                const int64_t sub_pairs = merge_ranks ? std::max<int64_t>(1, null_capacity / S) : 0;
                const auto rank_and_count = [&](auto counter_tag) {
                    using Counter = decltype(counter_tag);
                    // (the counters take the pair buffer of the group, which holds them: prepare_group)
                    if (static_cast<size_t>(n_queries + n_group) * sizeof(Counter) > query_pairs.size() * sizeof(int32_t)) {
                        throw std::logic_error("the counters of the ranking exceed the pair buffer of the group");
                    }
                    struct Counters {
                        Counter* data;
                        Counter* get() const { return data; }
                    } histogram{reinterpret_cast<Counter*>(query_pairs.get())};
                    TENEX_CUDA_CHECK(cudaMemsetAsync(histogram.get(), 0, (n_queries + n_group) * sizeof(Counter),
                                                     stream));
                    DeviceBuffer<double> nulls(static_cast<size_t>(merge_ranks ? sub_pairs * S : 0));
                    DeviceBuffer<double> sorted_nulls(static_cast<size_t>(merge_ranks ? sub_pairs * S : 0));
                    DeviceBuffer<uint8_t> null_sort_space(
                        static_cast<size_t>(merge_ranks ? std::max<int64_t>(null_sort_bytes(sub_pairs * S), 1) : 0));
                    DeviceBuffer<unsigned long long> null_counts(merge_ranks ? static_cast<size_t>(2 * n_group) : 0);
                    DeviceBuffer<int64_t> null_offsets(merge_ranks ? static_cast<size_t>(n_group) + 1 : 0);
                    std::vector<int64_t> sample_offsets_host = sample_offsets;
                    // Blocks of the ranking by blocks: at least the planned size, and as many whole targets as the
                    // device memory beside the queries, counters and null buffers of this group holds after the
                    // reserve of the class launches (a group with fewer queries than the group capacity leaves the
                    // rest to the blocks: fewer and larger recomputed launches): the values, means, sums of squares,
                    // validity and strata of a block, of the memory that is plannable now.
                    int64_t group_block = block_pairs;
                    if (block_ranking && !block_forced) {
                        const auto block_sizes = [](int64_t pairs) {
                            const size_t b = static_cast<size_t>(pairs);
                            return std::vector<size_t>{b * sizeof(float), b * sizeof(double), b * sizeof(double), b,
                                                       b * sizeof(int32_t)};
                        };
                        const size_t reserve = static_cast<size_t>(std::max<int64_t>(launch_reserve, 0));
                        const size_t plannable =
                            plannable_device_bytes(allocated_bytes(block_sizes(n_pairs)) + reserve);
                        const int64_t fitting = fitting_items(
                            n_pairs, n_pairs, plannable > reserve ? plannable - reserve : 0, block_sizes, 0);
                        group_block = std::max<int64_t>(block_pairs, fitting / (n_vars - 1) * (n_vars - 1));
                        group_block = std::min<int64_t>(group_block, n_pairs);
                    }
                    result.timings["pooled_block_pairs"] =
                        std::max(result.timings["pooled_block_pairs"], static_cast<double>(group_block));
                    DeviceBuffer<float> block_values(block_ranking ? static_cast<size_t>(group_block) : 0);
                    DeviceBuffer<double> block_means(block_ranking ? static_cast<size_t>(group_block) : 0);
                    DeviceBuffer<double> block_ss(block_ranking ? static_cast<size_t>(group_block) : 0);
                    DeviceBuffer<uint8_t> block_valid(block_ranking ? static_cast<size_t>(group_block) : 0);
                    DeviceBuffer<int32_t> block_strata(block_ranking ? static_cast<size_t>(group_block) : 0);
                    // Ranks, by sorted nulls, `rows` surrogate rows of `count` pairs (row r of pair i at
                    // values[r * count + i]) with their moments, validity and strata.
                    const auto merge_rank_rows = [&](const float* values, int64_t count, int rows, const double* means,
                                                     const double* sums_of_squares, const uint8_t* valid,
                                                     const int32_t* strata, bool pooled) {
                        const int64_t sub = std::max<int64_t>(1, sub_pairs * S / rows);
                        for (int64_t p0 = 0; p0 < count; p0 += sub) {
                            const int64_t pairs = std::min<int64_t>(sub, count - p0);
                            TENEX_CUDA_CHECK(cudaMemsetAsync(null_counts.get(), 0,
                                                             2 * n_group * sizeof(unsigned long long), stream));
                            count_group_nulls_kernel<<<launch_grid(pairs), kBlock, 0, stream>>>(
                                valid, strata, p0, pairs, first, n_group, rows, null_counts.get());
                            TENEX_CUDA_CHECK(cudaGetLastError());
                            std::vector<unsigned long long> counts(static_cast<size_t>(n_group));
                            TENEX_CUDA_CHECK(cudaMemcpyAsync(counts.data(), null_counts.get(),
                                                             n_group * sizeof(unsigned long long),
                                                             cudaMemcpyDeviceToHost, stream));
                            TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
                            std::vector<int64_t> offsets(static_cast<size_t>(n_group) + 1, 0);
                            for (int k = 0; k < n_group; ++k) offsets[k + 1] = offsets[k] + static_cast<int64_t>(counts[k]);
                            if (offsets[n_group] == 0) continue;
                            TENEX_CUDA_CHECK(cudaMemcpyAsync(null_offsets.get(), offsets.data(),
                                                             (n_group + 1) * sizeof(int64_t), cudaMemcpyHostToDevice,
                                                             stream));
                            write_group_nulls_kernel<<<launch_grid(pairs * rows), kBlock, 0, stream>>>(
                                values, count, means, sums_of_squares, valid, strata, p0, pairs, first, n_group, S,
                                rows, null_offsets.get(), null_counts.get() + n_group, nulls.get(), pooled);
                            TENEX_CUDA_CHECK(cudaGetLastError());
                            for (int k = 0; k < n_group; ++k) {
                                const int64_t part = offsets[k + 1] - offsets[k];
                                if (part == 0) continue;
                                size_t bytes = null_sort_space.size();
                                TENEX_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(
                                    null_sort_space.get(), bytes, nulls.get() + offsets[k], sorted_nulls.get() + offsets[k],
                                    static_cast<int>(part), 0, sizeof(double) * 8, stream));
                                const int64_t blocks = (part + kMergeBlock - 1) / kMergeBlock;
                                merge_rank_kernel<Counter><<<static_cast<unsigned int>(std::min<int64_t>(blocks, 65535)),
                                                             kMergeBlock, 0, stream>>>(
                                    sorted_nulls.get() + offsets[k], part, query_values.get() + dense[k],
                                    dense[k + 1] - dense[k], segment_samples.get() + sample_offsets_host[k],
                                    sample_offsets_host[k + 1] - sample_offsets_host[k],
                                    histogram.get() + dense[k] + k);
                                TENEX_CUDA_CHECK(cudaGetLastError());
                            }
                        }
                    };
                    if (block_ranking) {
                        // Blocks of whole targets, one surrogate row at a time; with the strata of single genes, only
                        // the pairs of this group (the targets within its strata with the sources at its first
                        // stratum or above, and the targets above its strata with the sources within them).
                        const int k0 = first;
                        const int k1 = first + n_group;
                        std::vector<int32_t> sources_from;
                        std::vector<int32_t> sources_within;
                        for (int gene = 0; gene < n_vars && !gene_strata.empty(); ++gene) {
                            if (gene_strata[gene] >= k0) sources_from.push_back(gene);
                            if (gene_strata[gene] >= k0 && gene_strata[gene] < k1) sources_within.push_back(gene);
                        }
                        for (int64_t begin = 0; begin < n_pairs; begin += group_block) {
                            const int64_t count = std::min<int64_t>(group_block, n_pairs - begin);
                            const int first_target = static_cast<int>(begin / (n_vars - 1));
                            const int end_target = static_cast<int>((begin + count) / (n_vars - 1));
                            ClassSelection selection;
                            int64_t selected = count;
                            if (!gene_strata.empty()) {
                                std::vector<int32_t> targets_within;
                                std::vector<int32_t> targets_above;
                                for (int target = first_target; target < end_target; ++target) {
                                    if (gene_strata[target] >= k1) targets_above.push_back(target);
                                    else if (gene_strata[target] >= k0) targets_within.push_back(target);
                                }
                                selected = 0;
                                if (!targets_within.empty() && sources_from.size() > 1) {
                                    // (The targets within the group are among its sources: no pair with itself.)
                                    selected += static_cast<int64_t>(targets_within.size()) *
                                        static_cast<int64_t>(sources_from.size() - 1);
                                    selection.targets.push_back(std::move(targets_within));
                                    selection.sources.push_back(sources_from);
                                }
                                if (!targets_above.empty() && !sources_within.empty()) {
                                    selected += static_cast<int64_t>(targets_above.size()) *
                                        static_cast<int64_t>(sources_within.size());
                                    selection.targets.push_back(std::move(targets_above));
                                    selection.sources.push_back(sources_within);
                                }
                                if (selection.targets.empty()) continue;
                            }
                            ranking_pairs +=
                                static_cast<double>(selected) * (S - stored_rows) / static_cast<double>(n_pairs);
                            TENEX_CUDA_CHECK(cudaMemcpyAsync(block_means.get(), host_means + begin,
                                                             count * sizeof(double), cudaMemcpyHostToDevice, stream));
                            TENEX_CUDA_CHECK(cudaMemcpyAsync(block_ss.get(), host_sums_of_squares + begin,
                                                             count * sizeof(double), cudaMemcpyHostToDevice, stream));
                            unpack_valid_kernel<<<launch_grid(count), kBlock, 0, stream>>>(
                                valid_bits.get(), begin, count, block_valid.get());
                            stratum_range_kernel<<<launch_grid(count), kBlock, 0, stream>>>(
                                sparsity.get(), stratum_edges.get(), source_ids.get(), n_vars, n_sources, begin, count,
                                n_strata, block_strata.get());
                            TENEX_CUDA_CHECK(cudaGetLastError());
                            for (int surrogate = 0; surrogate < S; ++surrogate) {
                                if (surrogate < stored_rows) {
                                    TENEX_CUDA_CHECK(cudaMemcpyAsync(
                                        block_values.get(),
                                        partial_store + static_cast<size_t>(surrogate) * pairs_size + begin,
                                        count * sizeof(float), cudaMemcpyHostToDevice, stream));
                                } else {
                                    shift_sources<uint8_t>(
                                        compact_bins.get(),
                                        all_offsets.get() + static_cast<size_t>(surrogate) * n_vars,
                                        recompute_bins.get(), n_vars, work_time, n_components, options.series_shift, 0,
                                        n_vars, options.seed, surrogate, series_scratch, stream, mirror);
                                    TENEX_CUDA_CHECK(cudaGetLastError());
                                    if (!launch_te_classes_shifted(te_plan, static_cast<const uint8_t*>(compact_bins.get()),
                                                           pair_n_per_var.get(),
                                                           block_values.get(), n_vars, work_time, n_components,
                                                           options.tau, te_block_size, stream, first_target,
                                                           end_target, begin, nullptr, gmem_block_size,
                                                           gene_strata.empty() ? nullptr : &selection, n_vars,
                                                           static_cast<const uint8_t*>(recompute_bins.get()))) {
                                        throw DeviceOutOfMemory(
                                            "the class execution declined a recomputed surrogate block (its lists "
                                            "do not fit the memory left)", current_device_or_none());
                                    }
                                }
                                if (merge_ranks) {
                                    merge_rank_rows(block_values.get(), count, 1, block_means.get(), block_ss.get(),
                                                    block_valid.get(), block_strata.get(), false);
                                } else {
                                    rank_nulls_kernel<Counter><<<launch_grid(count), kBlock, 0, stream>>>(
                                        block_values.get(), count, block_means.get(), block_ss.get(), block_valid.get(),
                                        block_strata.get(), first, n_group, segment_starts.get(), query_values.get(),
                                        histogram.get(), S, 1);
                                    TENEX_CUDA_CHECK(cudaGetLastError());
                                }
                            }
                            TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
                        }
                    } else {
                        const float* current_store = nullptr;
                        // The moments of the valid pairs of each tile and their strata (no sort: the validity was
                        // decided by the statistics sweep), then the ranks of the nulls.
                        // (with the symmetric guard the observed TE of the tile as well, for its pooled values)
                        sweep(guarded, [&](int64_t begin, int64_t count, const float* tile_store,
                                           const float* tile_observed) {
                            pooled_moments_kernel<<<launch_grid(count), kBlock, 0, stream>>>(
                                tile_store, count, S, valid_bits.get(), begin, tile_means.get(), tile_ss.get(),
                                tile_valid.get());
                            stratum_range_kernel<<<launch_grid(count), kBlock, 0, stream>>>(
                                sparsity.get(), stratum_edges.get(), source_ids.get(), n_vars, n_sources, begin, count,
                                n_strata, tile_strata.get());
                            if (guarded) {
                                // the values of the device tile become its pooled values (the store keeps the
                                // surrogate TE)
                                launch_symmetric_guard_values(
                                    const_cast<float*>(tile_store), 1, count, count, S, tile_means.get(),
                                    tile_ss.get(), tile_observed, tile_valid.get(), n_vars, source_ids.get(), n_sources,
                                    begin, guard_tables, stream);
                            }
                            current_store = tile_store;
                            if (!merge_ranks) {
                                rank_nulls_kernel<Counter><<<launch_grid(count * S), kBlock, 0, stream>>>(
                                    tile_store, count, tile_means.get(), tile_ss.get(), tile_valid.get(),
                                    tile_strata.get(), first, n_group, segment_starts.get(), query_values.get(),
                                    histogram.get(), S, S, guarded);
                            }
                        }, [&](int64_t, int64_t count) {
                            // (After the copy of the next tile has been issued, so that it runs meanwhile.)
                            if (merge_ranks) {
                                merge_rank_rows(current_store, count, S, tile_means.get(), tile_ss.get(),
                                                tile_valid.get(), tile_strata.get(), guarded);
                            }
                            TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
                        });
                        if (recompute) ranking_pairs += static_cast<double>(S);
                        if (recompute_by_passes) ranking_pairs += static_cast<double>(S) * static_cast<double>(n_tiles);
                    }
                    // The sorted values are no longer needed: their buffer receives the p-values in query order.
                    // The queries above every pooled value end their segment; their z is read before the p-values
                    // of the segment are written, and their p-value comes from the fitted tail (pool_tail_pvalue).
                    float* query_pvalues = reinterpret_cast<float*>(query_values.get());
                    std::vector<std::pair<int64_t, float>> beyond;
                    DeviceBuffer<unsigned long long> beyond_count(1);
                    DeviceBuffer<uint8_t> temporary;
                    for (int k = 0; k < n_group; ++k) {
                        const int64_t segment = dense[k + 1] - dense[k];
                        if (segment == 0) continue;
                        Counter* bins_of_segment = histogram.get() + dense[k] + k;
                        size_t scan_bytes = 0;
                        TENEX_CUDA_CHECK(cub::DeviceScan::InclusiveSum(
                            nullptr, scan_bytes, bins_of_segment, bins_of_segment, static_cast<int>(segment + 1),
                            stream));
                        if (temporary.size() < scan_bytes) temporary.reset(scan_bytes);
                        TENEX_CUDA_CHECK(cub::DeviceScan::InclusiveSum(
                            temporary.get(), scan_bytes, bins_of_segment, bins_of_segment,
                            static_cast<int>(segment + 1), stream));
                        {
                            TENEX_CUDA_CHECK(cudaMemsetAsync(beyond_count.get(), 0, sizeof(unsigned long long), stream));
                            count_beyond_pool_kernel<Counter><<<launch_grid(segment), kBlock, 0, stream>>>(
                                bins_of_segment, segment, host_stratum_counts[first + k], beyond_count.get());
                            TENEX_CUDA_CHECK(cudaGetLastError());
                            unsigned long long above = 0;
                            TENEX_CUDA_CHECK(cudaMemcpyAsync(&above, beyond_count.get(), sizeof(above),
                                                             cudaMemcpyDeviceToHost, stream));
                            TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
                            if (above > 0) {
                                const int64_t from = dense[k] + segment - static_cast<int64_t>(above);
                                std::vector<double> z(static_cast<size_t>(above));
                                TENEX_CUDA_CHECK(cudaMemcpyAsync(z.data(), query_values.get() + from,
                                                                 above * sizeof(double), cudaMemcpyDeviceToHost,
                                                                 stream));
                                TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
                                for (size_t i = 0; i < z.size(); ++i) {
                                    beyond.emplace_back(from + static_cast<int64_t>(i),
                                                        pool_tail_pvalue(z[i], tails[first + k]));
                                }
                            }
                        }
                        stratum_query_pvalues_kernel<Counter><<<launch_grid(segment), kBlock, 0, stream>>>(
                            bins_of_segment, segment, host_stratum_counts[first + k], query_pvalues + dense[k]);
                        TENEX_CUDA_CHECK(cudaGetLastError());
                    }
                    TENEX_CUDA_CHECK(cudaMemcpyAsync(host_query_pvalues, query_pvalues, n_queries * sizeof(float),
                                                     cudaMemcpyDeviceToHost, stream));
                    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
                    for (const auto& entry : beyond) host_query_pvalues[entry.first] = entry.second;
                };
                if (narrow) {
                    rank_and_count(static_cast<unsigned int>(0));
                } else {
                    rank_and_count(static_cast<unsigned long long>(0));
                }
                query_values.release();
                phase_end("pooled_ranking_sweeps");
                // Every valid pair is a query of exactly one stratum: its p-value goes to its pair.
                scatter_host_values(host_query_pvalues, host_sorted_pairs, n_queries, host_pvalues);
                phase_end("pooled_scatter");
            }
            result.timings["pooled_ranking_passes"] = ranking_pairs;
            query_values.release();
            query_pairs.release();
            segment_starts.release();
            cursors.release();
            for (DeviceBuffer<float>& slot : store_slots) slot.release();
            for (DeviceBuffer<float>& slot : observed_slots) slot.release();
            TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
            store_memory.reset();
            phase_end("pooled_release");
            if (no_store) {
                all_offsets.release();
                recompute_bins.release();
                passes_compact_bins.release();
                passes_u16_bins.release();
                passes_bins.release();
                pass_te.release();
                te_plan.release_workspaces();
                retire_bins();
            }
            pvalues.reset(n_pairs);
            TENEX_CUDA_CHECK(cudaMemcpyAsync(pvalues.get(), host_pvalues, pairs_bytes, cudaMemcpyHostToDevice,
                                             stream));
            effective.reset(n_pairs);
            TENEX_CUDA_CHECK(cudaMemcpyAsync(effective.get(), host_effective, pairs_bytes, cudaMemcpyHostToDevice,
                                             stream));
            // The registered host outputs are released at the end of this block: no copy may be pending then.
            TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
            score_values = effective.get();
            result.timings["statistics"] = 0.0;
            result.timings["pooled_streamed"] = 1.0;
            timer.stop(stream, "surrogate");
        } else {
        timer.start(stream);
        DeviceBuffer<int32_t> all_offsets;
        // the symmetric guard of the pooled null of one series (symmetric_guard_values_kernel)
        const bool guarded = options.series_shift == nullptr;
        GuardTables guard_tables;
        upload_shift_offsets(all_offsets, n_vars, work_time, mirror, options.seed, n_surrogates_used, stream,
                             guarded ? &guard_tables : nullptr);
        // The rotated sources of a surrogate (n rows beside the observed bins) and the bin counts of the 2 n rows
        // (the observed genes, then the rotated sources): surrogate s of a pair is the TE of its rotated source to its
        // unshifted target (source row offset n).
        DeviceBuffer<int32_t> pair_n_per_var(2 * static_cast<size_t>(n_vars));
        for (int half = 0; half < 2; ++half) {
            TENEX_CUDA_CHECK(cudaMemcpyAsync(pair_n_per_var.get() + static_cast<size_t>(half) * n_vars,
                                             n_per_var.get(), n_vars * sizeof(int32_t), cudaMemcpyDeviceToDevice,
                                             stream));
        }
        DeviceBuffer<uint8_t> shifted_compact_bins;
        DeviceBuffer<uint16_t> shifted_u16_bins;
        DeviceBuffer<int32_t> shifted_bins;
        if (use_compact_bins) {
            shifted_compact_bins.reset(total);
        } else if (use_u16_fsbw_l) {
            shifted_u16_bins.reset(total);
        } else {
            shifted_bins.reset(total);
        }
        DeviceBuffer<float> surrogate_te(n_pairs);
        DeviceBuffer<float> surrogate_store(n_null);
        for (int surrogate = 0; surrogate < n_surrogates_used; ++surrogate) {
            const int32_t* offsets = all_offsets.get() + static_cast<size_t>(surrogate) * n_vars;
            if (use_compact_bins) {
                shift_sources<uint8_t>(
                    compact_bins.get(), offsets, shifted_compact_bins.get(), n_vars, work_time, n_components,
                    options.series_shift, 0, n_vars, options.seed, surrogate, series_scratch, stream, mirror);
                launch_te_plan_shifted(
                    te_plan, compact_bins.get(), pair_n_per_var.get(),
                    source_ids.get(), surrogate_te.get(), n_vars, work_time,
                    n_components, options.tau, n_sources, te_block_size,
                    gmem_block_size, stream, n_vars, shifted_compact_bins.get());
            } else if (use_u16_fsbw_l) {
                shift_sources<uint16_t>(
                    fsbw_l_bins.get(), offsets, shifted_u16_bins.get(), n_vars, work_time, n_components,
                    options.series_shift, 0, n_vars, options.seed, surrogate, series_scratch, stream, mirror);
                launch_te_plan_shifted(
                    te_plan, fsbw_l_bins.get(), pair_n_per_var.get(),
                    source_ids.get(), surrogate_te.get(), n_vars, work_time,
                    n_components, options.tau, n_sources, te_block_size,
                    gmem_block_size, stream, n_vars, shifted_u16_bins.get());
            } else {
                shift_sources<int32_t>(
                    bins.get(), offsets, shifted_bins.get(), n_vars, work_time, n_components, options.series_shift, 0,
                    n_vars, options.seed, surrogate, series_scratch, stream, mirror);
                launch_te_plan_shifted(
                    te_plan, bins.get(), pair_n_per_var.get(), source_ids.get(),
                    surrogate_te.get(), n_vars, work_time, n_components,
                    options.tau, n_sources, te_block_size, gmem_block_size,
                    stream, n_vars, shifted_bins.get());
            }
            store_surrogate_kernel<<<launch_grid(n_pairs), kBlock, 0, stream>>>(
                surrogate_te.get(), surrogate_store.get(), n_pairs,
                n_surrogates_used, surrogate);
        }
        TENEX_CUDA_CHECK(cudaGetLastError());
        te_plan.release_workspaces();
        all_offsets.release();
        shifted_compact_bins.release();
        shifted_u16_bins.release();
        shifted_bins.release();
        surrogate_te.release();

        DeviceBuffer<double> sparsity(n_vars);
        if (use_compact_bins) {
            bin_sparsity_kernel<uint8_t><<<
                n_vars, kBlock,
                static_cast<size_t>(result.bin_max) * sizeof(int32_t),
                stream>>>(
                compact_bins.get(), n_per_var.get(), sparsity.get(), n_vars,
                work_time, n_components, result.bin_max);
        } else if (use_u16_fsbw_l) {
            bin_sparsity_kernel<uint16_t><<<
                n_vars, kBlock,
                static_cast<size_t>(result.bin_max) * sizeof(int32_t),
                stream>>>(
                fsbw_l_bins.get(), n_per_var.get(), sparsity.get(), n_vars,
                work_time, n_components, result.bin_max);
        } else {
            bin_sparsity_kernel<int32_t><<<
                n_vars, kBlock,
                static_cast<size_t>(result.bin_max) * sizeof(int32_t),
                stream>>>(
                bins.get(), n_per_var.get(), sparsity.get(), n_vars, work_time,
                n_components, result.bin_max);
        }
        DeviceBuffer<double> pair_keys(n_pairs);
        DeviceBuffer<double> sorted_pair_keys(n_pairs);
        pair_key_kernel<<<launch_grid(n_pairs), kBlock, 0, stream>>>(
            sparsity.get(), pair_keys.get(), source_ids.get(), n_vars, n_sources, n_pairs);
        cub_sort_keys(pair_keys, sorted_pair_keys, static_cast<int>(n_pairs), stream);
        DeviceBuffer<double> stratum_edges(options.n_strata + 1);
        quantile_edges_kernel<<<1, 1, 0, stream>>>(
            sorted_pair_keys.get(), stratum_edges.get(), n_pairs, options.n_strata);
        DeviceBuffer<int32_t> strata(n_pairs);
        assign_strata_kernel<<<launch_grid(n_pairs), kBlock, 0, stream>>>(
            pair_keys.get(), stratum_edges.get(), strata.get(), n_pairs, options.n_strata);
        sparsity.release();
        pair_keys.release();
        sorted_pair_keys.release();
        stratum_edges.release();

        mean_surrogate.reset(n_pairs);
        std_surrogate.reset(n_pairs);
        effective.reset(n_pairs);
        DeviceBuffer<double> z_observed(n_pairs);
        DeviceBuffer<double> pair_means(n_pairs);
        DeviceBuffer<double> pair_sums_of_squares(n_pairs);
        DeviceBuffer<uint8_t> valid(n_pairs);
        const int padded = next_power_of_two(n_surrogates_used);
        const size_t pooled_shared = static_cast<size_t>(padded) *
            (sizeof(float) + 2 * sizeof(double) + sizeof(int32_t));
        launch_pooled_pair_statistics(
            pair_te.get(), surrogate_store.get(), mean_surrogate.get(),
            std_surrogate.get(), effective.get(), z_observed.get(), pair_means.get(),
            pair_sums_of_squares.get(), valid.get(), n_pairs,
            n_surrogates_used, padded, min_distinct_used,
            static_cast<int64_t>(n_surrogates_used), 1, pooled_shared, stream);
        if (guarded) {
            // the stored values become the pooled values of the symmetric guard (after the statistics, which read
            // the surrogate TE)
            launch_symmetric_guard_values(
                surrogate_store.get(), static_cast<int64_t>(n_surrogates_used), 1, n_pairs, n_surrogates_used,
                pair_means.get(), pair_sums_of_squares.get(), pair_te.get(), valid.get(), n_vars, source_ids.get(),
                n_sources, 0, guard_tables, stream);
        }

        DeviceBuffer<uint64_t> stratum_counts(options.n_strata);
        TENEX_CUDA_CHECK(cudaMemsetAsync(
            stratum_counts.get(), 0,
            static_cast<size_t>(options.n_strata) * sizeof(uint64_t), stream));
        count_stratum_nulls_kernel<<<launch_grid(n_pairs), kBlock, 0, stream>>>(
            strata.get(), valid.get(), stratum_counts.get(), n_pairs,
            n_surrogates_used);
        std::vector<uint64_t> host_stratum_counts(options.n_strata);
        TENEX_CUDA_CHECK(cudaMemcpyAsync(
            host_stratum_counts.data(), stratum_counts.get(),
            static_cast<size_t>(options.n_strata) * sizeof(uint64_t),
            cudaMemcpyDeviceToHost, stream));
        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
        const uint64_t largest_stratum = *std::max_element(
            host_stratum_counts.begin(), host_stratum_counts.end());
        // The tail cells of every stratum (pool_tail_counts_kernel) and the fitted tails.
        std::vector<PoolTail> tails(static_cast<size_t>(options.n_strata));
        {
            const size_t cells = static_cast<size_t>(options.n_strata) * (kTailCells + 1);
            DeviceBuffer<unsigned long long> tail_counts(cells);
            TENEX_CUDA_CHECK(cudaMemsetAsync(tail_counts.get(), 0, cells * sizeof(unsigned long long), stream));
            if (!guarded) {         // (no tail with the symmetric guard: 1 / (1 + M) above every pooled value)
                pool_tail_counts_kernel<<<launch_grid(n_null), kBlock, 0, stream>>>(
                    surrogate_store.get(), pair_means.get(), pair_sums_of_squares.get(), valid.get(), strata.get(),
                    n_pairs, n_surrogates_used, static_cast<int64_t>(n_surrogates_used), 1, tail_counts.get());
            }
            TENEX_CUDA_CHECK(cudaGetLastError());
            std::vector<unsigned long long> host_tail(cells);
            TENEX_CUDA_CHECK(cudaMemcpyAsync(host_tail.data(), tail_counts.get(), cells * sizeof(unsigned long long),
                                             cudaMemcpyDeviceToHost, stream));
            TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
            for (int k = 0; k < options.n_strata; ++k) {
                tails[k] = fit_pool_tail(host_tail.data() + static_cast<size_t>(k) * (kTailCells + 1),
                                         host_stratum_counts[k]);
            }
        }
        DeviceBuffer<int32_t> beyond_pairs(n_pairs);
        DeviceBuffer<unsigned long long> beyond_count(1);
        DeviceBuffer<double> stratum_null(largest_stratum);
        DeviceBuffer<double> sorted_stratum_null(largest_stratum);
        DeviceBuffer<uint64_t> write_offset(1);
        fill_float_kernel<<<launch_grid(n_pairs), kBlock, 0, stream>>>(
            pvalues.get(), n_pairs, 1.0f);
        // Chunks of the sort of a stratum: the largest stratum in one sort when its workspace fits in the memory that
        // is plannable now, else halved until it fits (the p-values do not depend on the chunks).
        uint64_t pooled_sort_chunk = std::min<uint64_t>(pooled_sort_chunk_size(),
                                                        std::max<uint64_t>(largest_stratum, 1));
        {
            size_t whole = 0;
            TENEX_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(
                nullptr, whole, static_cast<const double*>(nullptr), static_cast<double*>(nullptr),
                static_cast<int>(pooled_sort_chunk), 0, sizeof(double) * 8, stream));
            const size_t room = plannable_for({whole});
            while (pooled_sort_chunk > 1) {
                size_t bytes = 0;
                TENEX_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(
                    nullptr, bytes, static_cast<const double*>(nullptr), static_cast<double*>(nullptr),
                    static_cast<int>(pooled_sort_chunk), 0, sizeof(double) * 8, stream));
                if (allocated_bytes({bytes}) <= room) break;
                pooled_sort_chunk = (pooled_sort_chunk + 1) / 2;
            }
        }
        // The pieces of the in-memory test (as the streamed test reports them): one tile of every pair, and the chunks
        // of the sort of its largest stratum.
        result.timings["pooled_tiles"] = 1.0;
        result.timings["pooled_pieces"] = static_cast<double>(
            (std::max<uint64_t>(largest_stratum, 1) + pooled_sort_chunk - 1) / pooled_sort_chunk);
        for (int stratum = 0; stratum < options.n_strata; ++stratum) {
            uint64_t count;
            if (options.device_workflow) {
                TENEX_CUDA_CHECK(cudaMemcpyAsync(&count, stratum_counts.get() + stratum, sizeof(count),
                                                cudaMemcpyDeviceToHost, stream));
                TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
            } else {
                count = host_stratum_counts[stratum];
            }
            if (count == 0) continue;
            TENEX_CUDA_CHECK(cudaMemsetAsync(
                write_offset.get(), 0, sizeof(uint64_t), stream));
            scatter_stratum_nulls_kernel<<<launch_grid(n_pairs), kBlock, 0, stream>>>(
                surrogate_store.get(), pair_means.get(),
                pair_sums_of_squares.get(), strata.get(), valid.get(),
                stratum_null.get(), write_offset.get(), n_pairs,
                n_surrogates_used, stratum, guarded);
            cub_sort_key_chunks(
                stratum_null.get(), sorted_stratum_null.get(), count,
                pooled_sort_chunk, stream);
            TENEX_CUDA_CHECK(cudaMemsetAsync(beyond_count.get(), 0, sizeof(unsigned long long), stream));
            pooled_pvalue_stratum_kernel<<<launch_grid(n_pairs), kBlock, 0, stream>>>(
                z_observed.get(), strata.get(), valid.get(),
                sorted_stratum_null.get(), pvalues.get(), n_pairs, count,
                pooled_sort_chunk, stratum, beyond_pairs.get(), beyond_count.get());
            TENEX_CUDA_CHECK(cudaGetLastError());
            apply_pool_tail(beyond_pairs.get(), beyond_count.get(), z_observed.get(), tails[stratum], pvalues.get(),
                            stream);
        }
        TENEX_CUDA_CHECK(cudaGetLastError());
        score_values = effective.get();
        result.timings["statistics"] = 0.0;

        if (options.return_te) {
            const int64_t matrix_count = static_cast<int64_t>(n_vars) * n_vars;
            mean_surrogate_matrix.reset(matrix_count);
            std_surrogate_matrix.reset(matrix_count);
            effective_matrix.reset(matrix_count);
            pvalue_matrix.reset(matrix_count);
            TENEX_CUDA_CHECK(cudaMemsetAsync(
                mean_surrogate_matrix.get(), 0, matrix_count * sizeof(float), stream));
            TENEX_CUDA_CHECK(cudaMemsetAsync(
                std_surrogate_matrix.get(), 0, matrix_count * sizeof(float), stream));
            TENEX_CUDA_CHECK(cudaMemsetAsync(
                effective_matrix.get(), 0, matrix_count * sizeof(float), stream));
            fill_float_kernel<<<launch_grid(matrix_count), kBlock, 0, stream>>>(
                pvalue_matrix.get(), matrix_count, 1.0f);
            assemble_te_kernel<<<launch_grid(n_pairs), kBlock, 0, stream>>>(
                mean_surrogate.get(), mean_surrogate_matrix.get(), source_ids.get(),
                n_vars, n_sources, n_pairs);
            assemble_te_kernel<<<launch_grid(n_pairs), kBlock, 0, stream>>>(
                std_surrogate.get(), std_surrogate_matrix.get(), source_ids.get(),
                n_vars, n_sources, n_pairs);
            assemble_te_kernel<<<launch_grid(n_pairs), kBlock, 0, stream>>>(
                effective.get(), effective_matrix.get(), source_ids.get(),
                n_vars, n_sources, n_pairs);
            assemble_te_kernel<<<launch_grid(n_pairs), kBlock, 0, stream>>>(
                pvalues.get(), pvalue_matrix.get(), source_ids.get(),
                n_vars, n_sources, n_pairs);
        }
        timer.stop(stream, "surrogate");
        retire_bins();
        }
    }

    timer.start(stream);
    // A non-negative IEEE-754 float is ordered by its unsigned bit pattern.
    // Packing that pattern with the original pair index therefore gives the
    // same p-value ordering as sorting float keys and int32 values, while
    // retaining only two pair-sized uint64 buffers. The BH reverse cumulative
    // minimum selects exactly the prefix ending at the last rank satisfying
    // p[k] * m / (k + 1) < alpha, so the prefix can be marked without storing
    // adjusted p-values or scan workspaces.
    // The streamed surrogate path (and the hook native_bh=histogram) finds the same cutoff from two
    // histograms of the p-value bits (bh_cutoff_bits): O(pairs) work and 2^16 counters instead of
    // a sort of two pair-sized 64-bit buffers.
    // The histogram cutoff is the default; the test hook native_bh=sort selects the sort of all
    // p-values (the reference of the tests; not with streamed surrogates).
    const char* bh_mode = tenex_hooks::get("native_bh");
    const bool histogram_bh = !options.device_workflow && (streamed_surrogates ||
        !(bh_mode != nullptr && std::string(bh_mode) == "sort"));
    // (The streamed test already holds the p-values on the host, host_pvalues.)
    DeviceBuffer<uint8_t> selected_flags(n_pairs);
    if (histogram_bh) {
        const uint32_t cutoff_bits = bh_cutoff_bits(pvalues.get(), n_pairs, static_cast<double>(options.fdr), stream);
        select_bh_bits_kernel<<<launch_grid(n_pairs), kBlock, 0, stream>>>(
            pvalues.get(), n_pairs, cutoff_bits, selected_flags.get());
        TENEX_CUDA_CHECK(cudaGetLastError());
        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
        pvalues.release();
    } else {
    DeviceBuffer<uint64_t> packed_pvalues(n_pairs);
    DeviceBuffer<uint64_t> sorted_pvalues(n_pairs);
    pack_pvalue_pair_kernel<<<launch_grid(n_pairs), kBlock, 0, stream>>>(
        pvalues.get(), packed_pvalues.get(), n_pairs);
    TENEX_CUDA_CHECK(cudaGetLastError());
    pvalues.release();
    cub_sort_keys(
        packed_pvalues, sorted_pvalues, static_cast<int>(n_pairs), stream);
    DeviceBuffer<int32_t> bh_cutoff(1);
    TENEX_CUDA_CHECK(cudaMemsetAsync(
        bh_cutoff.get(), 0xff, sizeof(int32_t), stream));
    find_bh_cutoff_kernel<<<launch_grid(n_pairs), kBlock, 0, stream>>>(
        sorted_pvalues.get(), bh_cutoff.get(), n_pairs, static_cast<double>(options.fdr));
    scatter_bh_prefix_kernel<<<launch_grid(n_pairs), kBlock, 0, stream>>>(
        sorted_pvalues.get(), bh_cutoff.get(), selected_flags.get(), n_pairs);
    TENEX_CUDA_CHECK(cudaGetLastError());
    }
    require_positive_effective_kernel<<<launch_grid(n_pairs), kBlock, 0, stream>>>(
        selected_flags.get(), effective.get(), n_pairs);
    TENEX_CUDA_CHECK(cudaGetLastError());
    timer.stop(stream, "fdr");

    const uint8_t* final_flags = selected_flags.get();
    DeviceBuffer<uint8_t> dpi_flags;
    DeviceBuffer<float> adjacency;
    if (options.dpi && dense_dpi()) {
        timer.start(stream);
        adjacency.reset(static_cast<size_t>(n_vars) * n_vars);
        TENEX_CUDA_CHECK(cudaMemsetAsync(
            adjacency.get(), 0, static_cast<size_t>(n_vars) * n_vars * sizeof(float), stream));
        build_adjacency_kernel<<<launch_grid(n_pairs), kBlock, 0, stream>>>(
            score_values, selected_flags.get(), adjacency.get(), source_ids.get(),
            n_vars, n_sources, n_pairs);
        dpi_flags.reset(n_pairs);
        dpi_flags_kernel<<<launch_grid(n_pairs), kBlock, 0, stream>>>(
            score_values, selected_flags.get(), adjacency.get(), dpi_flags.get(),
            source_ids.get(), n_vars, n_sources, n_pairs, options.trim_threshold);
        TENEX_CUDA_CHECK(cudaGetLastError());
        final_flags = dpi_flags.get();
        timer.stop(stream, "dpi");
        adjacency.release();
        selected_flags.release();
    } else if (options.dpi) {
        // The selected edges only (sparse_dpi): the kept edges of the dense
        // evaluation, without the n x n adjacency.
        timer.start(stream);
        sparse_dpi(selected_flags.get(), score_values, source_ids.get(), n_vars, n_sources, n_pairs,
                   options.trim_threshold, stream);
        timer.stop(stream, "dpi");
    } else {
        result.timings["dpi"] = 0.0;
    }

    // The edges go to the host first (in groups of what the plannable device memory holds); the flags and the
    // pair-sized statistics are released then, and the optional dense TE result is materialized last. This keeps
    // the peak device allocation close to the memory required by the active phase rather than the sum of all
    // phases.
    timer.start(stream);
    if (options.device_workflow) {
        // The composed CUDA workflow keeps the edges on the device: the selected pair ids in ascending order and
        // their sources, targets and values, in buffers of the selected count.
        DeviceBuffer<int32_t> selected_ids;
        const int selected_count = static_cast<int>(compact_flags(final_flags, n_pairs, selected_ids, stream));
        DeviceBuffer<int32_t> edge_sources(selected_count);
        DeviceBuffer<int32_t> edge_targets(selected_count);
        DeviceBuffer<float> edge_values(selected_count);
        if (selected_count > 0) {
            gather_edges_kernel<<<launch_grid(selected_count), kBlock, 0, stream>>>(
                selected_ids.get(), edge_sources.get(), edge_targets.get(), edge_values.get(),
                score_values, source_ids.get(), n_vars, n_sources, selected_count);
            TENEX_CUDA_CHECK(cudaGetLastError());
        }
        result.edge_sources_device = edge_sources.share(options.device);
        result.edge_targets_device = edge_targets.share(options.device);
        result.edge_values_device = edge_values.share(options.device);
    } else {
        flagged_edges_to_host(final_flags, n_pairs, score_values, source_ids.get(), n_vars, n_sources,
                              result.edge_sources, result.edge_targets, result.edge_te, stream);
    }
    timer.stop(stream, "edges");
    final_flags = nullptr;
    score_values = nullptr;
    selected_flags.release();
    dpi_flags.release();
    effective.release();
    mean_surrogate.release();
    std_surrogate.release();

    timer.start(stream);
    if (options.return_te && !streamed_surrogates) {
        te_matrix.reset(static_cast<size_t>(n_vars) * n_vars);
        TENEX_CUDA_CHECK(cudaMemsetAsync(
            te_matrix.get(), 0,
            static_cast<size_t>(n_vars) * n_vars * sizeof(float), stream));
        assemble_te_kernel<<<launch_grid(n_pairs), kBlock, 0, stream>>>(
            pair_te.get(), te_matrix.get(), source_ids.get(), n_vars,
            n_sources, n_pairs);
        TENEX_CUDA_CHECK(cudaGetLastError());
    }
    timer.stop(stream, "assembly");

    timer.start(stream);
    if (options.return_te && streamed_surrogates) {
        // Dense outputs of the streamed path, assembled on the host from the host pair values (the
        // layout and fill values of assemble_te_kernel: zero, and 1 for the p-values).
        const size_t matrix_count = static_cast<size_t>(n_vars) * n_vars;
        result.te_matrix.resize(matrix_count);
        result.mean_surrogate_te.resize(matrix_count);
        result.std_surrogate_te.resize(matrix_count);
        result.effective_te.resize(matrix_count);
        result.p_values.resize(matrix_count);
        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
        assemble_host_matrices(
            {host_te, host_mean, host_std, host_effective, host_pvalues},
            {result.te_matrix.data(), result.mean_surrogate_te.data(), result.std_surrogate_te.data(),
             result.effective_te.data(), result.p_values.data()},
            {0.0f, 0.0f, 0.0f, 0.0f, 1.0f}, n_vars, options.sources);
    } else if (options.return_te && options.device_outputs) {
        result.te_matrix_device = te_matrix.share(options.device);
        result.mean_surrogate_device = mean_surrogate_matrix.share(options.device);
        result.std_surrogate_device = std_surrogate_matrix.share(options.device);
        result.effective_device = effective_matrix.share(options.device);
        result.p_values_device = pvalue_matrix.share(options.device);
    } else if (options.return_te) {
        result.te_matrix.resize(static_cast<size_t>(n_vars) * n_vars);
        TENEX_CUDA_CHECK(cudaMemcpyAsync(
            result.te_matrix.data(), te_matrix.get(),
            result.te_matrix.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        const size_t matrix_count = static_cast<size_t>(n_vars) * n_vars;
        result.mean_surrogate_te.resize(matrix_count);
        result.std_surrogate_te.resize(matrix_count);
        result.effective_te.resize(matrix_count);
        result.p_values.resize(matrix_count);
        TENEX_CUDA_CHECK(cudaMemcpyAsync(
            result.mean_surrogate_te.data(), mean_surrogate_matrix.get(),
            matrix_count * sizeof(float), cudaMemcpyDeviceToHost, stream));
        TENEX_CUDA_CHECK(cudaMemcpyAsync(
            result.std_surrogate_te.data(), std_surrogate_matrix.get(),
            matrix_count * sizeof(float), cudaMemcpyDeviceToHost, stream));
        TENEX_CUDA_CHECK(cudaMemcpyAsync(
            result.effective_te.data(), effective_matrix.get(),
            matrix_count * sizeof(float), cudaMemcpyDeviceToHost, stream));
        TENEX_CUDA_CHECK(cudaMemcpyAsync(
            result.p_values.data(), pvalue_matrix.get(),
            matrix_count * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    timer.stop(stream, "finalize");
    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    timer.collect(result.timings);
    result.timings["total"] = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - wall_start).count();

    return result;
}

// Rows of the TE matrix of a block of sources: block[slot * n_vars + target] is the value of the pair (source
// slot, target) of the restricted pair layout (slot * (n_vars - 1) + target index without the source); the
// diagonal entries stay as they are (zero).
__global__ void assemble_rows_kernel(
    const float* __restrict__ pairs,
    float* __restrict__ block,
    const int32_t* __restrict__ source_ids,
    int n_vars,
    int64_t n_pairs) {
    for (int64_t pair_id = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         pair_id < n_pairs;
         pair_id += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int nm1 = n_vars - 1;
        const int64_t slot = pair_id / nm1;
        const int source = source_ids[slot];
        int target = static_cast<int>(pair_id % nm1);
        if (target >= source) ++target;
        block[slot * n_vars + target] = pairs[pair_id];
    }
}

// A barrier of the worker threads of one call. wait() returns false once a worker has failed, so that the
// others leave instead of waiting for it.
class WorkerBarrier {
public:
    explicit WorkerBarrier(int count) : count_(count) {}
    // The last worker to arrive runs `completion` (under the lock) before the others continue; an exception there
    // fails the barrier and leaves through that worker.
    template <typename Completion>
    bool wait(Completion&& completion) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (failed_) return false;
        const int64_t generation = generation_;
        if (++arrived_ == count_) {
            try {
                completion();
            } catch (...) {
                failed_ = true;
                condition_.notify_all();
                throw;
            }
            arrived_ = 0;
            ++generation_;
            condition_.notify_all();
            return true;
        }
        condition_.wait(lock, [&] { return generation_ != generation || failed_; });
        return !failed_;
    }
    bool wait() { return wait([] {}); }
    void fail() {
        std::lock_guard<std::mutex> lock(mutex_);
        failed_ = true;
        condition_.notify_all();
    }

private:
    std::mutex mutex_;
    std::condition_variable condition_;
    int count_ = 0;
    int arrived_ = 0;
    int64_t generation_ = 0;
    bool failed_ = false;
};

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// The coarsening limit of run_pipeline_from for these bins on this device: the bin count whose pair histograms
// fit the shared memory of the TE block that bin_max_alg and the sample count select (same arithmetic).
int device_safe_bins(int bin_max_alg, int64_t effective_samples, int device) {
    cudaDeviceProp properties{};
    TENEX_CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
    int adaptive_block_size = 128;
    while (adaptive_block_size < effective_samples && adaptive_block_size < kMaximumBlock) {
        adaptive_block_size <<= 1;
    }
    const size_t shared_limit = device_shared_limit(properties);
    int full_block_size = adaptive_block_size;
    const int64_t full_reduction_work = 2LL * bin_max_alg * bin_max_alg;
    while (full_block_size < full_reduction_work && full_block_size < kMaximumBlock) {
        full_block_size <<= 1;
    }
    const int full_warps = full_block_size / 32;
    const int64_t raw_cube = static_cast<int64_t>(bin_max_alg) * bin_max_alg * bin_max_alg;
    const bool use_full_smem = raw_cube <= 65536 &&
        pair_shared_bytes(bin_max_alg, bin_max_alg, full_warps) <= kOrderSharedBytes;
    const int te_block_size = use_full_smem ? full_block_size : adaptive_block_size;
    return safe_bin_count(shared_limit, te_block_size / 32);
}

void merge_worker_timings(Result& combined, const Result& partial) {
    for (const auto& [name, seconds] : partial.timings) {
        if (name != "total") combined.timings[name] = std::max(combined.timings[name], seconds);
    }
}

std::vector<int> plan_gene_blocks(const std::function<size_t(int, int)>& input_bytes, bool dense, int n_vars,
                                  int64_t n_time, const Options& options, const std::vector<int>& devices);
size_t input_block_bytes(const HostInput& input, int first_gene, int genes, int64_t n_time);

// The ring slots of the workers of a call on several GPUs, one for each device whose rows of `bytes` bytes reach
// HostRing::minimum_bytes() (RingSlot). The ring of each such device is taken now, before any device has work, when
// the largest copy that its worker foresees (largest(index), computed on its device in its own thread) reaches the
// ring size; the devices in parallel.
std::vector<RingSlot> make_rings(const std::vector<int>& devices, const std::vector<size_t>& bytes,
                                 const std::function<size_t(size_t)>& largest) {
    std::vector<RingSlot> rings(devices.size());
    std::vector<std::exception_ptr> errors(devices.size());
    std::vector<std::thread> threads;
    const tenex_threads::JoinOnExit joined_threads(threads);
    for (size_t index = 0; index < devices.size(); ++index) {
        if (bytes[index] == 0 || bytes[index] < HostRing::minimum_bytes()) continue;
        rings[index].device = devices[index];
        tenex_threads::start(threads, [&, index] {
            try {
                rings[index].prepare(largest(index));
            } catch (...) {
                errors[index] = std::current_exception();
            }
        });
    }
    tenex_threads::join_all(threads);
    for (const std::exception_ptr& error : errors) {
        if (error) std::rethrow_exception(error);
    }
    return rings;
}

// The host route of run_pipeline_multi: every device runs run_pipeline on the complete matrix for its block of
// sources, and the pair values are written into a host TE matrix (the first device returns the final bins).
Result run_pipeline_multi_host(
    const HostInput& input,
    int n_vars,
    int64_t n_time,
    const Options& base,
    const std::vector<int>& devices,
    const std::vector<int32_t>& selected_sources) {
    const int workers = std::min<int>(static_cast<int>(devices.size()), static_cast<int>(selected_sources.size()));
    Result combined;
    combined.n_vars = n_vars;
    combined.n_time = n_time;
    combined.te_matrix.assign(static_cast<size_t>(n_vars) * n_vars, 0.0f);
    std::vector<Result> partials(workers);
    std::vector<std::exception_ptr> errors(workers);
    std::vector<std::thread> threads;
    const tenex_threads::JoinOnExit joined_threads(threads);
    threads.reserve(workers);
    const auto wall_start = std::chrono::steady_clock::now();
    // Each worker copies the whole matrix, or bins it in blocks of genes when its device does not hold the binning of
    // all genes (run_pipeline_blocked, which then finds the ring taken here).
    std::vector<RingSlot> rings = make_rings(
        std::vector<int>(devices.begin(), devices.begin() + workers),
        std::vector<size_t>(workers, input.bytes(n_vars, n_time)), [&](size_t worker) {
            // (the options of the worker below: its device and its block of sources)
            Options worker_options = base;
            worker_options.device = devices[worker];
            worker_options.sources.assign(selected_sources.begin() + selected_sources.size() * worker / workers,
                                          selected_sources.begin() + selected_sources.size() * (worker + 1) / workers);
            if (binning_fits(input, n_vars, n_time, worker_options, worker_options.device)) {
                return largest_host_copy(input, n_vars, n_time, worker_options);
            }
            const std::vector<int> blocks = plan_gene_blocks(
                [&](int first_gene, int genes) { return input_block_bytes(input, first_gene, genes, n_time); },
                input.dense != nullptr, n_vars, n_time, worker_options, {worker_options.device});
            size_t largest = 0;
            for (size_t block = 0; block + 1 < blocks.size(); ++block) {
                largest = std::max(largest, largest_host_copy(input.block(blocks[block], n_time),
                                                              blocks[block + 1] - blocks[block], n_time,
                                                              worker_options));
            }
            return largest;
        });
    for (int worker = 0; worker < workers; ++worker) {
        const size_t begin = selected_sources.size() * worker / workers;
        const size_t end = selected_sources.size() * (worker + 1) / workers;
        tenex_threads::start(threads, [&, worker, begin, end]() {
            try {
                Options options = base;
                options.device = devices[worker];
                options.return_te = false;
                options.return_pair_te = true;
                options.pair_te_device = false;
                options.device_outputs = false;
                options.compute_network = false;
                // Every worker bins the complete matrix, so the first worker alone returns the final bins.
                options.return_bins = base.return_bins && worker == 0;
                options.sources.assign(selected_sources.begin() + begin, selected_sources.begin() + end);
                // (a binning or a TE stage that does not fit this device runs in blocks of genes and tiles)
                Result result;
                if (!binning_fits(input, n_vars, n_time, options, options.device)) {
                    result = run_pipeline_blocked(input, n_vars, n_time, options, {options.device});
                } else {
                    try {
                        result = run_pipeline_host(input, n_vars, n_time, options, &rings[worker]);
                    } catch (const BinsDoNotFit&) {
                        result = run_pipeline_blocked(input, n_vars, n_time, options, {options.device});
                    }
                }
                const size_t expected = options.sources.size() * static_cast<size_t>(n_vars - 1);
                if (result.te_pairs.size() != expected) {
                    throw std::runtime_error("native multi-GPU worker returned an invalid pair count");
                }
                for (size_t local_source = 0; local_source < options.sources.size(); ++local_source) {
                    const int source = options.sources[local_source];
                    const float* row = result.te_pairs.data() + local_source * static_cast<size_t>(n_vars - 1);
                    float* output = combined.te_matrix.data() + static_cast<size_t>(source) * n_vars;
                    for (int target_slot = 0; target_slot < n_vars - 1; ++target_slot) {
                        const int target = target_slot >= source ? target_slot + 1 : target_slot;
                        output[target] = row[target_slot];
                    }
                }
                result.te_pairs.clear();
                result.te_pairs.shrink_to_fit();
                partials[worker] = std::move(result);
            } catch (...) {
                errors[worker] = std::current_exception();
            }
        });
    }
    tenex_threads::join_all(threads);
    rings.clear();
    for (const std::exception_ptr& error : errors) {
        if (error) std::rethrow_exception(error);
    }
    for (const Result& partial : partials) {
        combined.n_components = partial.n_components;
        combined.n_time = partial.n_time;
        combined.bin_max_alg = std::max(combined.bin_max_alg, partial.bin_max_alg);
        combined.bin_max = std::max(combined.bin_max, partial.bin_max);
        combined.bin_max_dev = combined.bin_max_dev == 0
            ? partial.bin_max_dev
            : std::min(combined.bin_max_dev, partial.bin_max_dev);
        combined.shared_memory_pairs += partial.shared_memory_pairs;
        combined.global_memory_pairs += partial.global_memory_pairs;
        merge_worker_timings(combined, partial);
    }
    combined.bin_arrs_u8 = std::move(partials.front().bin_arrs_u8);
    combined.bin_arrs_u16 = std::move(partials.front().bin_arrs_u16);
    combined.bin_arrs = std::move(partials.front().bin_arrs);
    combined.device = devices.front();
    combined.timings["multi_host_route"] = 1.0;
    combined.timings["total"] = seconds_since(wall_start);
    return combined;
}

// ---- Runs larger than the device memory ------------------------------------------------------------------------
// When the binning of all genes does not fit the device memory, the genes are binned in blocks (each block in one
// run_pipeline_from up to the raw bins); when the bins of all genes and the TE stage do not fit, the TE is computed in
// tiles of genes from the final bins in host memory. Blocks and tiles are planned from the bytes they need and the
// device memory plannable at that point, and split only as far as needed. Every value is that of the run over all
// genes: the binning of a gene reads its own row only, the coarsening limit follows bin_max_alg of all genes, and
// the TE plan of a tile is the plan of the whole run (bin_max_alg and the largest bin count, DeviceBins::plan_bins).

// The TE block of run_pipeline_from for bin_max_alg and the sample count (same arithmetic), in warps.
int te_block_warps(int bin_max_alg, int64_t effective_samples) {
    int adaptive_block_size = 128;
    while (adaptive_block_size < effective_samples && adaptive_block_size < kMaximumBlock) {
        adaptive_block_size <<= 1;
    }
    int full_block_size = adaptive_block_size;
    const int64_t full_reduction_work = 2LL * bin_max_alg * bin_max_alg;
    while (full_block_size < full_reduction_work && full_block_size < kMaximumBlock) {
        full_block_size <<= 1;
    }
    const int64_t raw_cube = static_cast<int64_t>(bin_max_alg) * bin_max_alg * bin_max_alg;
    const bool use_full_smem = raw_cube <= 65536 &&
        pair_shared_bytes(bin_max_alg, bin_max_alg, full_block_size / 32) <= kOrderSharedBytes;
    return (use_full_smem ? full_block_size : adaptive_block_size) / 32;
}

// The allocations of the TE stage of a tile, in the order of the stage: `sized` holds the bytes of each allocation
// whose size follows from the tile (at most), `planned` counts the allocations whose size the stage plans from the
// memory that remains when it makes them. An allocation added to the stage is added here.
struct TileAllocations {
    std::vector<size_t> sized;
    int planned = 0;
    // the bytes of the pages of these allocations beyond their own bytes (a planned one may take one page more)
    size_t page_bytes() const {
        size_t own = 0;
        for (size_t size : sized) own += size;
        return allocated_bytes(sized) - own + static_cast<size_t>(planned) * (size_t{2} << 20);
    }
};

TileAllocations tile_allocations(int64_t rows, int64_t sources, int64_t row_length, int element_size, int bin_max,
                                 size_t pair_workspace, size_t list_bytes) {
    const size_t m = static_cast<size_t>(std::max<int64_t>(rows, 1));
    const size_t s = static_cast<size_t>(std::max<int64_t>(sources, 1));
    const size_t b = static_cast<size_t>(std::max(bin_max, 1));
    TileAllocations a;
    // tiles_on_device: the bins and the bin counts of the tile rows
    a.sized.push_back(m * static_cast<size_t>(row_length) * static_cast<size_t>(element_size));
    a.sized.push_back(4 * m);
    // run_pipeline_from from these bins: the source ids, the bin counts and the 7 arrays of the binning statistics
    a.sized.push_back(4 * s);
    for (int array = 0; array < 8; ++array) a.sized.push_back(4 * m);
    // build_te_plan: the target offsets, the sorted source slots and their ranks of the implicit pair ids, and the
    // pair ids of one chunk (planned); with global pairs the ids, the offsets of the counts and of the marginals of a
    // batch (planned) and the workspace of the counts and of the marginals
    a.sized.push_back(8 * (m + 1));
    a.sized.push_back(4 * s);
    a.sized.push_back(4 * m);
    a.planned += 1;
    if (pair_workspace > 0) {
        a.planned += 3;
        a.sized.push_back(pair_workspace);
        a.sized.push_back(pair_workspace);
    }
    // the pair values
    a.sized.push_back(4 * s * (m - 1));
    // the class execution: the pair offsets, the pair counts of the prep (b^2 for each gene), the dominant bins, the
    // statistics, the histogram offsets and histograms, the dominant rows, the target list offsets and flags, the
    // plan copy, the occupied rows (b^2 for each gene), the item counters; the source and target lists (sized by
    // the mean list of a gene when it is known, else planned), the masked workspace and the routed pair ids (planned)
    a.sized.push_back(8 * (m + 1));
    a.sized.push_back(4 * m * b * b);
    a.sized.push_back(4 * m);
    a.sized.push_back(24 * m);
    a.sized.push_back(8 * (m + 1));
    a.sized.push_back(4 * m * b);
    a.sized.push_back(4 * m);
    a.sized.push_back(8 * (m + 1));
    a.sized.push_back(m);
    a.sized.push_back(16 * (m + 1) + 4 * (m + s) + 2 * m);
    a.sized.push_back(2 * m * b * b);
    a.sized.push_back(4 * m);
    if (list_bytes > 0) {
        a.sized.push_back(s * list_bytes);
        a.sized.push_back(m * list_bytes);
    } else {
        a.planned += 2;
    }
    a.planned += 2;
    // the marginals of a chunk of global pairs (planned)
    if (pair_workspace > 0) a.planned += 1;
    return a;
}

// Device bytes of the TE of one tile: `rows` genes of bins of `element_size` bytes, `sources` of them the sources of
// its pairs. The rows, the arrays of every gene of the TE plan and of the class execution for the largest bin count
// (pair row counts and row information, offsets, statistics, histograms), the pair values and, when pairs exceed the
// shared-memory layout, the global workspace of one such pair (the plans of the class execution and of the global
// pairs split the rest of their work into what remains: position lists, pair batches), and the pages that the
// allocations of the stage take beyond these bytes.
size_t tile_bytes(int64_t rows, int64_t sources, int64_t row_length, int element_size, int bin_max,
                  size_t pair_workspace, size_t list_bytes = 0) {
    // list_bytes: the position lists of a gene (as a target, and again as a source of the tile), so that the class
    // execution of a tile keeps the lists that make it fast
    const size_t b = static_cast<size_t>(std::max(bin_max, 1));
    const size_t gene = static_cast<size_t>(row_length) * static_cast<size_t>(element_size) + 8 * b * b + 4 * b + 128 +
        list_bytes;
    const size_t arrays = static_cast<size_t>(rows) * gene + static_cast<size_t>(sources) *
        (static_cast<size_t>(rows - 1) * sizeof(float) + list_bytes) + pair_workspace;
    return arrays + tile_allocations(rows, sources, row_length, element_size, bin_max, pair_workspace, list_bytes)
        .page_bytes();
}

// The pairs of a run that the plan keeps in shared memory and those in global memory (the counts of
// run_pipeline_from for these bins).
void count_plan_pairs(const HostBinsView& view, const std::vector<int32_t>& sources, int64_t& shared_pairs,
                      int64_t& global_pairs) {
    const int warps = te_block_warps(view.bin_max_alg, view.effective_samples());
    const int64_t n_slots = sources.empty() ? view.n_vars : static_cast<int64_t>(sources.size());
    const int64_t n_pairs = n_slots * (view.n_vars - 1);
    shared_pairs = n_pairs;
    global_pairs = 0;
    if (pair_shared_bytes(view.bin_max, view.bin_max, warps) <= kOrderSharedBytes) return;
    std::vector<int32_t> source_bins;
    source_bins.reserve(static_cast<size_t>(n_slots));
    std::vector<uint8_t> is_source(static_cast<size_t>(view.n_vars), sources.empty() ? 1 : 0);
    if (sources.empty()) {
        source_bins.assign(view.n_per_var, view.n_per_var + view.n_vars);
    } else {
        for (int32_t source : sources) {
            source_bins.push_back(view.n_per_var[source]);
            is_source[source] = 1;
        }
    }
    std::sort(source_bins.begin(), source_bins.end());
    std::vector<int64_t> fit(static_cast<size_t>(view.bin_max) + 1, -1);
    int64_t shared = 0;
    for (int target = 0; target < view.n_vars; ++target) {
        const int bt = view.n_per_var[target];
        if (fit[bt] < 0) {
            // sources whose pair with a target of bt bins fits the order limit (pair_shared_bytes grows with both)
            fit[bt] = std::partition_point(source_bins.begin(), source_bins.end(), [&](int32_t bs) {
                return pair_shared_bytes(bt, bs, warps) <= kOrderSharedBytes;
            }) - source_bins.begin();
        }
        int64_t count = fit[bt];
        if (is_source[target] && pair_shared_bytes(bt, bt, warps) <= kOrderSharedBytes) --count;
        shared += count;
    }
    shared_pairs = shared;
    global_pairs = n_pairs - shared;
}

// The TE of the pairs of `sources` (global gene ids) to every other gene from host bins on `device`, in tiles that fit
// its plannable memory; each value goes to `writer`. A tile holds the rows of a chunk of the sources (first, in order)
// and of a block of target genes; the pairs of the chunk to all its rows are computed by run_pipeline_bins, and those
// to the targets of the block are kept (when all genes fit, one block holds every gene and nothing is computed twice).
void tiles_on_device(const HostBinsView& view, const std::vector<int32_t>& sources, const Options& options,
                     int device, const PairWriter& writer, std::unordered_map<std::string, double>& seconds,
                     int64_t& tiles) {
    if (sources.empty()) return;
    TENEX_CUDA_CHECK(cudaSetDevice(device));
    const int64_t n = view.n_vars;
    const int64_t row_length = view.row_length();
    const int element_size = view.element_size();
    const int warps = te_block_warps(view.bin_max_alg, view.effective_samples());
    const size_t pair_workspace = pair_shared_bytes(view.bin_max, view.bin_max, warps) <= kOrderSharedBytes
        ? 0 : pair_workspace_size(view.bin_max, view.bin_max).bytes;
    const int64_t n_sources = static_cast<int64_t>(sources.size());
    if (pair_workspace > 0) {
        // the largest pair of these sources (as the plan of the whole run refuses it): beyond the memory of the device
        int largest_source = 0;
        for (int32_t source : sources) largest_source = std::max(largest_source, view.n_per_var[source]);
        const size_t largest_bytes = pair_workspace_size(view.bin_max, largest_source).bytes;
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        TENEX_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        if (pair_shared_bytes(view.bin_max, largest_source, warps) > kOrderSharedBytes && largest_bytes > total_bytes) {
            throw std::invalid_argument(
                pair_beyond_device_message(view.bin_max, largest_source, largest_bytes, total_bytes));
        }
    }
    // the mean bytes of the position lists of a gene (4 bytes for each sample outside its most frequent bin, for the
    // genes whose such samples are at most one half), when the class execution runs (8-bit bins)
    size_t list_bytes = 0;
    if (view.others != nullptr && !view.wide) {
        const int64_t effective = view.effective_samples();
        double sum = 0.0;
        for (int64_t gene = 0; gene < n; ++gene) {
            if (view.others[gene] * 2 <= effective) sum += 4.0 * static_cast<double>(view.others[gene]);
        }
        list_bytes = static_cast<size_t>(sum / static_cast<double>(n));
    }
    // the bytes of a tile without the lists (the least need) and with them (the plan when the room holds them)
    const auto bytes = [&](int64_t rows, int64_t chunk) {
        return tile_bytes(rows, chunk, row_length, element_size, view.bin_max, pair_workspace);
    };
    const auto bytes_with_lists = [&](int64_t rows, int64_t chunk) {
        return tile_bytes(rows, chunk, row_length, element_size, view.bin_max, pair_workspace, list_bytes);
    };
    // (the stream of the tiles, made before the plan reads the room: a stream takes device memory of its own)
    StreamGuard stream_guard;
    // The least tile holds two rows (one pair). Only a device room below it refuses; the bound of the plans sizes the
    // tiles, which take at least the least tile.
    const size_t least = bytes(2, 1);
    const size_t device_room = device_room_bytes(least);
    if (least > device_room && pair_workspace > 0) {
        // (the workspace of the largest pair with two rows of bins does not fit the memory of the device now)
        size_t free_bytes = 0;
        size_t total_bytes = 0;
        TENEX_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        // (the need and the room of the comparison: the least tile with the workspace of the pair)
        throw RefusedRuntime(pair_above_plannable_message(view.bin_max, view.bin_max, least, device_room, free_bytes,
                                                          total_bytes));
    }
    if (least > device_room) {
        // (in the wording of the call, with what it holds)
        throw RefusedRuntime(
            call_refusal("one gene pair", least, device_room,
                         " (two rows of bins, the arrays of the TE plan and the histogram workspace of the pair)") +
            ". Memory held on the device by this process and by other processes is not free: run again when more "
            "memory is free.");
    }
    const size_t room = std::max(split_room_bytes(bytes_with_lists(n, n_sources)), least);
    // The pairs of one launch are counted in int32 (a correctness bound of the TE stage).
    const int64_t pair_limit = std::numeric_limits<int>::max();
    // The tile plan: the tiles of every gene with the largest chunk of sources that fits (when the room holds a tile
    // of every gene), and the largest tile of fewer genes whose rows hold a chunk of an eighth of them (at least one,
    // at most the sources), each with the position lists when the room holds a pair with them and without. Of these
    // the plan with the fewest tiles is taken (on a tie: with the lists, then the tiles of every gene), so that a
    // larger room never takes more tiles: the tiles of each plan do not grow with the room, and a larger room only
    // adds plans. The tiles change no value.
    struct TilePlan {
        int64_t rows = 0, chunk = 0, tiles = std::numeric_limits<int64_t>::max();
    };
    const auto tile_count = [&](int64_t r, int64_t c) {
        const int64_t targets = r >= n ? n : r - c;
        return ((n + targets - 1) / targets) * ((n_sources + c - 1) / c);
    };
    const auto chunk_of = [&](int64_t r) { return std::max<int64_t>(1, std::min(n_sources, (r + 7) / 8)); };
    const auto plan_with = [&](const auto& plan_bytes) {
        TilePlan every, fewer;
        if (plan_bytes(n, 1) <= room) {
            // every gene in the tile: the chunks of sources that fit beside them
            int64_t lo = 1, hi = std::min(n_sources, std::max<int64_t>(1, pair_limit / (n - 1)));
            while (lo < hi) {
                const int64_t mid = lo + (hi - lo + 1) / 2;
                if (plan_bytes(n, mid) <= room) lo = mid;
                else hi = mid - 1;
            }
            every = TilePlan{n, lo, tile_count(n, lo)};
        }
        if (plan_bytes(2, chunk_of(2)) <= room) {
            // fewer genes: the largest tile whose rows hold a chunk of an eighth of them
            int64_t lo = 2, hi = n - 1;
            while (lo < hi) {
                const int64_t mid = lo + (hi - lo + 1) / 2;
                if (plan_bytes(mid, chunk_of(mid)) <= room && chunk_of(mid) * (mid - 1) <= pair_limit) lo = mid;
                else hi = mid - 1;
            }
            const int64_t c = std::min(chunk_of(lo), lo - 1);
            fewer = TilePlan{lo, std::max<int64_t>(1, c), tile_count(lo, std::max<int64_t>(1, c))};
        }
        return every.tiles <= fewer.tiles ? every : fewer;
    };
    TilePlan plan;
    if (bytes_with_lists(2, 1) <= room) plan = plan_with(bytes_with_lists);
    const TilePlan plain = plan_with(bytes);
    if (plain.tiles < plan.tiles) plan = plain;
    if (plan.tiles == std::numeric_limits<int64_t>::max()) {
        // (the least tile fits the room, checked above: two rows with a chunk of one source)
        plan = TilePlan{2, 1, tile_count(2, 1)};
    }
    const int64_t rows = plan.rows;
    const int64_t chunk = plan.chunk;
    const int64_t block_targets = rows >= n ? n : rows - chunk;
    const cudaStream_t stream = stream_guard.get();
    DeviceBuffer<uint8_t> tile_bins(static_cast<size_t>(rows) * static_cast<size_t>(row_length) * element_size);
    DeviceBuffer<int32_t> tile_counts(static_cast<size_t>(rows));
    std::vector<int32_t> tile_genes;
    std::vector<int32_t> tile_bin_counts;
    std::vector<uint8_t> in_chunk(static_cast<size_t>(n), 0);
    std::vector<float> values;
    const size_t row_bytes = static_cast<size_t>(row_length) * element_size;
    const auto start = std::chrono::steady_clock::now();
    for (int64_t first_target = 0; first_target < n; first_target += block_targets) {
        const int64_t last_target = std::min(n, first_target + block_targets);
        for (int64_t first_source = 0; first_source < n_sources; first_source += chunk) {
            const int64_t chunk_sources = std::min(chunk, n_sources - first_source);
            tile_genes.assign(sources.begin() + first_source, sources.begin() + first_source + chunk_sources);
            for (int32_t gene : tile_genes) in_chunk[gene] = 1;
            const int64_t own_first = rows >= n ? 0 : first_target;
            const int64_t own_last = rows >= n ? n : last_target;
            for (int64_t gene = own_first; gene < own_last; ++gene) {
                if (!in_chunk[gene]) tile_genes.push_back(static_cast<int32_t>(gene));
            }
            for (int64_t k = 0; k < chunk_sources; ++k) in_chunk[tile_genes[k]] = 0;
            const int64_t m = static_cast<int64_t>(tile_genes.size());
            if (m < 2) continue;
            // the rows of the tile: runs of consecutive genes in one copy each
            tile_bin_counts.resize(static_cast<size_t>(m));
            for (int64_t index = 0; index < m;) {
                int64_t last = index + 1;
                while (last < m && tile_genes[last] == tile_genes[index] + (last - index)) ++last;
                TENEX_CUDA_CHECK(cudaMemcpyAsync(tile_bins.get() + static_cast<size_t>(index) * row_bytes,
                                                 view.bins + static_cast<size_t>(tile_genes[index]) * row_bytes,
                                                 static_cast<size_t>(last - index) * row_bytes,
                                                 cudaMemcpyHostToDevice, stream));
                index = last;
            }
            for (int64_t index = 0; index < m; ++index) tile_bin_counts[index] = view.n_per_var[tile_genes[index]];
            TENEX_CUDA_CHECK(cudaMemcpyAsync(tile_counts.get(), tile_bin_counts.data(),
                                             static_cast<size_t>(m) * sizeof(int32_t), cudaMemcpyHostToDevice,
                                             stream));
            TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
            Options tile_options = options;
            tile_options.device = device;
            tile_options.coarsening = false;
            tile_options.bin_max_fix = 0;
            tile_options.compute_network = false;
            tile_options.n_surrogates = 0;
            tile_options.return_te = false;
            tile_options.return_pair_te = true;
            tile_options.pair_te_device = true;
            tile_options.return_bins = false;
            tile_options.device_outputs = true;
            tile_options.stop_after_binning = false;
            tile_options.observed_matrix = nullptr;
            tile_options.tau = view.tau;
            tile_options.series_starts.clear();
            tile_options.sources.resize(static_cast<size_t>(chunk_sources));
            for (int64_t k = 0; k < chunk_sources; ++k) tile_options.sources[k] = static_cast<int32_t>(k);
            DeviceBins device_bins;
            device_bins.bins = tile_bins.get();
            device_bins.n_per_var = tile_counts.get();
            device_bins.n_time = view.n_time;
            device_bins.n_components = view.n_components;
            device_bins.bin_max_alg = view.bin_max_alg;
            device_bins.plan_bins = view.bin_max;
            device_bins.wide = view.wide;
            Result part = run_pipeline_complete_bins(device_bins, static_cast<int>(m), tile_options);
            const int64_t count = chunk_sources * (m - 1);
            if (part.te_pairs_device.count != count) {
                throw std::logic_error("a TE tile returned an unexpected pair count");
            }
            values.resize(static_cast<size_t>(count));
            TENEX_CUDA_CHECK(cudaMemcpy(values.data(), part.te_pairs_device.data.get(),
                                        static_cast<size_t>(count) * sizeof(float), cudaMemcpyDeviceToHost));
            part = Result();
            for (int64_t k = 0; k < chunk_sources; ++k) {
                const int64_t source = tile_genes[k];
                const float* row = values.data() + k * (m - 1);
                for (int64_t local = 0; local < m; ++local) {
                    if (local == k) continue;
                    const int64_t target = tile_genes[local];
                    if (target < first_target || target >= last_target) continue;
                    writer.write(source, target, row[local < k ? local : local - 1]);
                }
            }
            ++tiles;
        }
    }
    seconds["te"] += seconds_since(start);
}

// The TE of a run from host bins on `devices` (the sources of the run split into contiguous blocks of equal size, one
// for each device), into `result`: the n x n matrix (options.return_te) and the pair values (options.return_pair_te)
// in host memory, and the counts of the plan.
void run_host_tiles(const HostBinsView& view, const Options& options, const std::vector<int>& devices,
                    Result& result) {
    const int n = view.n_vars;
    std::vector<int32_t> selected = options.sources;
    const bool all_sources = selected.empty();
    if (all_sources) {
        selected.resize(n);
        for (int gene = 0; gene < n; ++gene) selected[gene] = gene;
    }
    PairWriter writer;
    writer.n_vars = n;
    std::vector<int32_t> slot;
    if (options.return_pair_te) {
        result.te_pairs.assign(selected.size() * static_cast<size_t>(n - 1), 0.0f);
        writer.pairs = result.te_pairs.data();
        if (!all_sources) {
            slot.assign(static_cast<size_t>(n), -1);
            for (size_t index = 0; index < selected.size(); ++index) slot[selected[index]] = static_cast<int32_t>(index);
            writer.slot = slot.data();
        }
    }
    if (options.return_te) {
        result.te_matrix.assign(static_cast<size_t>(n) * n, 0.0f);
        writer.matrix = result.te_matrix.data();
    }
    const int workers = std::min<int>(static_cast<int>(devices.size()), static_cast<int>(selected.size()));
    std::vector<std::exception_ptr> errors(workers);
    std::vector<std::unordered_map<std::string, double>> seconds(workers);
    std::vector<int64_t> tiles(workers, 0);
    std::vector<std::thread> threads;
    const tenex_threads::JoinOnExit joined_threads(threads);
    // (the workers state the memory that the call holds on the device of the calling thread: call_held_bytes)
    const CallMemory caller_memory = call_memory;
    for (int worker = 0; worker < workers; ++worker) {
        tenex_threads::start(threads, [&, worker]() {
            call_memory = caller_memory;
            try {
                const size_t begin = selected.size() * worker / workers;
                const size_t end = selected.size() * (worker + 1) / workers;
                const std::vector<int32_t> part(selected.begin() + begin, selected.begin() + end);
                tiles_on_device(view, part, options, devices[worker], writer, seconds[worker], tiles[worker]);
            } catch (...) {
                errors[worker] = std::current_exception();
            }
        });
    }
    tenex_threads::join_all(threads);
    for (const std::exception_ptr& error : errors) {
        if (error) std::rethrow_exception(error);
    }
    double te_seconds = 0.0;
    int64_t tile_count = 0;
    for (int worker = 0; worker < workers; ++worker) {
        te_seconds = std::max(te_seconds, seconds[worker]["te"]);
        tile_count += tiles[worker];
    }
    result.timings["te"] = te_seconds;
    result.timings["te_tiles"] = static_cast<double>(tile_count);
    count_plan_pairs(view, options.sources, result.shared_memory_pairs, result.global_memory_pairs);
}

// The device bytes of the TE stage of run_pipeline_from for `view` (final bins, all genes on this device): the TE
// plan with its pair values and the bins, then the n x n matrix.
size_t te_stage_need(const HostBinsView& view, const Options& options) {
    const int64_t n = view.n_vars;
    const int64_t slots = options.sources.empty() ? n : static_cast<int64_t>(options.sources.size());
    const int warps = te_block_warps(view.bin_max_alg, view.effective_samples());
    const size_t pair_workspace = pair_shared_bytes(view.bin_max, view.bin_max, warps) <= kOrderSharedBytes
        ? 0 : pair_workspace_size(view.bin_max, view.bin_max).bytes;
    const size_t pairs = static_cast<size_t>(slots) * static_cast<size_t>(n - 1) * sizeof(float);
    const size_t te = tile_bytes(n, slots, view.row_length(), view.element_size(), view.bin_max, pair_workspace);
    std::vector<size_t> assembly{pairs};
    if (options.return_te) assembly.push_back(static_cast<size_t>(n) * static_cast<size_t>(n) * sizeof(float));
    if (options.device_outputs && options.return_bins) {
        assembly.push_back(static_cast<size_t>(n) * static_cast<size_t>(view.row_length()) * view.element_size());
    }
    return std::max(te, allocated_bytes(assembly));
}

// Whether the TE stage of run_pipeline_from fits the device memory of the route decisions, `resident` bytes of its
// need (the bins) on the device already.
bool te_stage_fits(const HostBinsView& view, const Options& options, size_t resident) {
    const size_t need = te_stage_need(view, options);
    const size_t more = need > resident ? need - resident : 0;
    return more <= device_room_bytes(more);
}

}  // namespace

size_t te_stage_need_bytes(int n_vars, int64_t n_sources, int64_t n_time, int n_components, int tau,
                           int bin_max_alg, int bin_max, bool wide, bool return_te) {
    HostBinsView view;
    view.wide = wide;
    view.n_vars = n_vars;
    view.n_time = n_time;
    view.n_components = n_components;
    view.tau = tau;
    view.bin_max_alg = bin_max_alg;
    view.bin_max = bin_max;
    Options options;
    options.return_te = return_te;
    options.sources.resize(static_cast<size_t>(n_sources < n_vars ? n_sources : 0));
    return te_stage_need(view, options);
}

namespace {

// The binning of `genes` genes from `first_gene` of `input` up to the final bins in `bins` (host, genes x row_length,
// element_size bytes from bins + first_gene * row_length * element_size) and their counts in `n_per_var`, with the
// coarsening limit of the whole run (0: none). stats_only: only the bin counts of the binning (bin_max_alg and
// bin_max_binned of the block are returned).
struct BinnedBlock {
    int bin_max_alg = 0;
    int bin_max_binned = 0;
};
// The raw bins of the input rows first_gene .. first_gene + genes - 1: run_pipeline_from with stop_after_binning on
// those rows (host rows, or rows of a device matrix in the order of the selected cells).
using BlockBinner = std::function<Result(int first_gene, int genes, const Options& options)>;

BinnedBlock bin_block(const BlockBinner& binner, int first_gene, int genes, const Options& options,
                      int device, bool stats_only, int coarsening_limit, int global_binned, uint8_t* bins,
                      bool wide, int32_t* n_per_var, int64_t row_length, int64_t* others = nullptr,
                      int64_t effective_samples = 0) {
    TENEX_CUDA_CHECK(cudaSetDevice(device));
    Options bin_options = options;
    bin_options.device = device;
    bin_options.sources.clear();
    bin_options.stop_after_binning = true;
    bin_options.return_bins = false;
    bin_options.device_outputs = false;
    bin_options.compute_network = false;
    Result own;
    try {
        own = binner(first_gene, genes, bin_options);
    } catch (const std::invalid_argument& error) {
        // the rows of a block are counted from its first gene (a refusal keeps its type and its device; the refusal of
        // the code of the kernels, kernel_code.h, names no rows)
        if (first_gene == 0 || dynamic_cast<const tenex_memory::DeviceRefusal*>(&error) != nullptr) throw;
        const std::string message = std::string(error.what()) + " (rows counted from row " +
                                    std::to_string(first_gene) + " of the input)";
        if (const auto* refusal = dynamic_cast<const PlanRefusal*>(&error)) {
            throw refused_on(refusal->device, RefusedArgument(message));
        }
        throw std::invalid_argument(message);
    }
    BinnedBlock block{own.bin_max_alg, own.bin_max_binned};
    if (stats_only) return block;
    StreamGuard stream_guard;
    const cudaStream_t stream = stream_guard.get();
    const int64_t block_total = static_cast<int64_t>(genes) * row_length;
    int32_t* block_counts = static_cast<int32_t*>(own.n_per_var_device.data.get());
    const bool raw_u8 = own.raw_bins_device.element_size == 1;
    const bool raw_u16 = own.raw_bins_device.element_size == 2;
    if (coarsening_limit > 0 && global_binned > coarsening_limit) {
        if (raw_u8) {
            coarsen_kernel<uint8_t><<<launch_grid(block_total), kBlock, 0, stream>>>(
                static_cast<uint8_t*>(own.raw_bins_device.data.get()), block_counts, block_total, row_length,
                coarsening_limit);
        } else if (raw_u16) {
            coarsen_kernel<uint16_t><<<launch_grid(block_total), kBlock, 0, stream>>>(
                static_cast<uint16_t*>(own.raw_bins_device.data.get()), block_counts, block_total, row_length,
                coarsening_limit);
        } else {
            coarsen_kernel<int32_t><<<launch_grid(block_total), kBlock, 0, stream>>>(
                static_cast<int32_t*>(own.raw_bins_device.data.get()), block_counts, block_total, row_length,
                coarsening_limit);
        }
        update_bin_counts_kernel<<<launch_grid(genes), kBlock, 0, stream>>>(block_counts, genes, coarsening_limit);
        TENEX_CUDA_CHECK(cudaGetLastError());
    }
    TENEX_CUDA_CHECK(cudaMemcpyAsync(n_per_var + first_gene, block_counts, static_cast<size_t>(genes) * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, stream));
    const size_t element_size = wide ? 2 : 1;
    uint8_t* destination = bins + static_cast<size_t>(first_gene) * static_cast<size_t>(row_length) * element_size;
    if (raw_u8 && !wide) {
        TENEX_CUDA_CHECK(cudaMemcpyAsync(destination, own.raw_bins_device.data.get(), static_cast<size_t>(block_total),
                                         cudaMemcpyDeviceToHost, stream));
    } else if (raw_u8) {
        DeviceBuffer<uint16_t> widened(static_cast<size_t>(block_total));
        widen_dense_kernel<uint8_t, uint16_t><<<launch_grid(block_total), kBlock, 0, stream>>>(
            static_cast<const uint8_t*>(own.raw_bins_device.data.get()), widened.get(), block_total);
        TENEX_CUDA_CHECK(cudaGetLastError());
        TENEX_CUDA_CHECK(cudaMemcpyAsync(destination, widened.get(), static_cast<size_t>(block_total) * sizeof(uint16_t),
                                         cudaMemcpyDeviceToHost, stream));
        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    } else if (wide && raw_u16) {
        TENEX_CUDA_CHECK(cudaMemcpyAsync(destination, own.raw_bins_device.data.get(),
                                         static_cast<size_t>(block_total) * sizeof(uint16_t), cudaMemcpyDeviceToHost,
                                         stream));
    } else if (wide) {
        DeviceBuffer<uint16_t> narrow(static_cast<size_t>(block_total));
        narrow_bins_kernel<<<launch_grid(block_total), kBlock, 0, stream>>>(
            static_cast<const int32_t*>(own.raw_bins_device.data.get()), narrow.get(), block_total);
        TENEX_CUDA_CHECK(cudaGetLastError());
        TENEX_CUDA_CHECK(cudaMemcpyAsync(destination, narrow.get(), static_cast<size_t>(block_total) * sizeof(uint16_t),
                                         cudaMemcpyDeviceToHost, stream));
        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    } else {
        DeviceBuffer<uint8_t> compact(static_cast<size_t>(block_total));
        if (raw_u16) {
            compact_bins_kernel<uint16_t><<<launch_grid(block_total), kBlock, 0, stream>>>(
                static_cast<const uint16_t*>(own.raw_bins_device.data.get()), compact.get(), block_total);
        } else {
            compact_bins_kernel<int32_t><<<launch_grid(block_total), kBlock, 0, stream>>>(
                static_cast<const int32_t*>(own.raw_bins_device.data.get()), compact.get(), block_total);
        }
        TENEX_CUDA_CHECK(cudaGetLastError());
        TENEX_CUDA_CHECK(cudaMemcpyAsync(destination, compact.get(), static_cast<size_t>(block_total),
                                         cudaMemcpyDeviceToHost, stream));
        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    if (others != nullptr && !wide) {
        // the samples of every gene outside its most frequent bin (the position lists of the tiles), from the final
        // 8-bit bins of the block (on the device: the raw 8-bit bins, or the compact copy uploaded again)
        DeviceBuffer<uint8_t> upload;
        const uint8_t* compact_bins = raw_u8 ? static_cast<const uint8_t*>(own.raw_bins_device.data.get()) : nullptr;
        if (compact_bins == nullptr) {
            upload.reset(static_cast<size_t>(block_total));
            TENEX_CUDA_CHECK(cudaMemcpyAsync(upload.get(), destination, static_cast<size_t>(block_total),
                                             cudaMemcpyHostToDevice, stream));
            compact_bins = upload.get();
        }
        DeviceBuffer<int32_t> dominant(static_cast<size_t>(genes));
        DeviceBuffer<int64_t> block_others(static_cast<size_t>(genes));
        dominant_bin_kernel<uint8_t><<<genes, kBlock, 256 * sizeof(int32_t), stream>>>(
            compact_bins, block_counts, row_length, effective_samples, dominant.get(), block_others.get());
        TENEX_CUDA_CHECK(cudaGetLastError());
        TENEX_CUDA_CHECK(cudaMemcpyAsync(others + first_gene, block_others.get(),
                                         static_cast<size_t>(genes) * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
    }
    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    return block;
}

// Device bytes of the input rows first_gene .. first_gene + genes - 1 (with the offsets of compressed rows).
size_t input_block_bytes(const HostInput& input, int first_gene, int genes, int64_t n_time) {
    return input.block(first_gene, n_time).bytes(genes, n_time) +
        (input.dense == nullptr ? static_cast<size_t>(genes + 1) * sizeof(int64_t) : 0);
}

bool binning_fits(const HostInput& input, int n_vars, int64_t n_time, const Options& options, int device) {
    const int64_t work_time =
        options.binarization_mode < 0 && options.binning_mode == kFsbwI ? 2 * n_time - 1 : n_time;
    const int n_components = options.binarization_mode < 0 &&
        (options.binning_mode == kFsbwB || options.binning_mode == kFsbwT) ? 3 : 1;
    const size_t need = binning_bytes(options, n_vars, n_time, work_time * n_components,
                                      input_block_bytes(input, 0, n_vars, n_time), input.dense != nullptr, false);
    TENEX_CUDA_CHECK(cudaSetDevice(device));
    return need <= device_room_bytes(need);
}

// run_pipeline of a host input whose binning, or whose TE stage, does not fit the memory of the devices: the genes
// are binned in blocks on `devices` (twice: the first pass finds bin_max_alg of all genes, which sets the coarsening
// limit, the second makes the final bins of each block and copies them to host memory), then the TE is computed in
// the stage of run_pipeline_from when its bins fit one device, else in tiles from the host bins.
// Blocks of consecutive genes whose binning fits the plannable memory of every device of `devices`: the first gene
// of each block, then n_vars (the plan of run_pipeline_blocked_with; input_bytes(first, genes) gives the bytes of the
// rows of a block). Sets the devices current in turn.
std::vector<int> plan_gene_blocks(const std::function<size_t(int, int)>& input_bytes, bool dense, int n_vars,
                                  int64_t n_time, const Options& options, const std::vector<int>& devices) {
    const int64_t work_time =
        options.binarization_mode < 0 && options.binning_mode == kFsbwI ? 2 * n_time - 1 : n_time;
    const int n_components = options.binarization_mode < 0 &&
        (options.binning_mode == kFsbwB || options.binning_mode == kFsbwT) ? 3 : 1;
    const int64_t row_length = work_time * n_components;
    const auto block_need = [&](int first, int genes) {
        return binning_bytes(options, genes, n_time, row_length, input_bytes(first, genes), dense, false);
    };
    // (the least room of the devices, and the device that sets it: a refusal is charged to that device, whose share a
    // retry raises)
    size_t room = std::numeric_limits<size_t>::max();
    int room_device = devices.empty() ? current_device_or_none() : devices.front();
    for (int device : devices) {
        TENEX_CUDA_CHECK(cudaSetDevice(device));
        const size_t device_room = split_room_bytes(block_need(0, n_vars));
        if (device_room < room) {
            room = device_room;
            room_device = device;
        }
    }
    std::vector<int> block_begin{0};
    while (block_begin.back() < n_vars) {
        const int first = block_begin.back();
        if (block_need(first, 1) > room) {
            throw refused_on(room_device, RefusedArgument(tenex_memory::refusal(
                "the binning of one gene", block_need(first, 1), static_cast<int64_t>(room), room_device)));
        }
        int lo = 1, hi = n_vars - first;
        while (lo < hi) {
            const int mid = lo + (hi - lo + 1) / 2;
            if (block_need(first, mid) <= room) lo = mid;
            else hi = mid - 1;
        }
        block_begin.push_back(first + lo);
    }
    return block_begin;
}

Result run_pipeline_blocked_with(const BlockBinner& binner, const std::function<size_t(int, int)>& input_bytes,
                                 bool dense, int n_vars, int64_t n_time, const Options& options,
                                 const std::vector<int>& devices,
                                 const std::function<void(const std::vector<int>&, int)>& before_work) {
    const int64_t work_time =
        options.binarization_mode < 0 && options.binning_mode == kFsbwI ? 2 * n_time - 1 : n_time;
    const int n_components = options.binarization_mode < 0 &&
        (options.binning_mode == kFsbwB || options.binning_mode == kFsbwT) ? 3 : 1;
    const int64_t row_length = work_time * n_components;
    const int64_t effective_samples = series_effective_samples(options, work_time, n_components);
    const std::vector<int> block_begin = plan_gene_blocks(input_bytes, dense, n_vars, n_time, options, devices);
    const int n_blocks = static_cast<int>(block_begin.size()) - 1;
    const int workers = std::min<int>(static_cast<int>(devices.size()), n_blocks);
    // (block k is binned on worker k mod workers; before_work, when given, runs before any block is binned)
    if (before_work) before_work(block_begin, workers);
    // The clock of the stages starts after the plan of the blocks and the rings of before_work, as on the other routes
    // (the ring of a device is made before the stages of the call).
    const auto wall_start = std::chrono::steady_clock::now();
    // Runs body(worker, block) for the blocks of every worker (block k on worker k mod workers).
    const auto for_blocks = [&](auto&& body) {
        std::vector<std::exception_ptr> errors(workers);
        std::vector<std::thread> threads;
        const tenex_threads::JoinOnExit joined_threads(threads);
        for (int worker = 0; worker < workers; ++worker) {
            tenex_threads::start(threads, [&, worker]() {
                try {
                    for (int block = worker; block < n_blocks; block += workers) body(worker, block);
                } catch (...) {
                    errors[worker] = std::current_exception();
                }
            });
        }
        tenex_threads::join_all(threads);
        for (const std::exception_ptr& error : errors) {
            if (error) std::rethrow_exception(error);
        }
    };
    // bin_block of the genes [first, first + genes), in halves when their bins do not fit (bins wider than 8 bits)
    std::vector<int64_t> others_host(static_cast<size_t>(n_vars), 0);
    std::function<BinnedBlock(int, int, int, bool, int, int, uint8_t*, bool, int32_t*)> bin_range =
        [&](int device, int first, int genes, bool stats_only, int limit, int binned, uint8_t* bins, bool wide,
            int32_t* counts) -> BinnedBlock {
        try {
            return bin_block(binner, first, genes, options, device, stats_only, limit, binned, bins, wide, counts,
                             row_length, stats_only ? nullptr : others_host.data(), effective_samples);
        } catch (const BinsDoNotFit& error) {
            if (genes == 1) {
                throw RefusedArgument(std::string("the bins of one gene do not fit the device memory: ") +
                                            error.what());
            }
            const int half = genes / 2;
            const BinnedBlock left = bin_range(device, first, half, stats_only, limit, binned, bins, wide, counts);
            const BinnedBlock right = bin_range(device, first + half, genes - half, stats_only, limit, binned, bins,
                                                wide, counts);
            return BinnedBlock{std::max(left.bin_max_alg, right.bin_max_alg),
                               std::max(left.bin_max_binned, right.bin_max_binned)};
        }
    };
    std::vector<BinnedBlock> stats(n_blocks);
    for_blocks([&](int worker, int block) {
        stats[block] = bin_range(devices[worker], block_begin[block], block_begin[block + 1] - block_begin[block],
                                 true, 0, 0, nullptr, false, nullptr);
    });
    const double first_pass_seconds = seconds_since(wall_start);
    int global_alg = 0;
    int global_binned = 0;
    for (const BinnedBlock& block : stats) {
        global_alg = std::max(global_alg, block.bin_max_alg);
        global_binned = std::max(global_binned, block.bin_max_binned);
    }
    int safe = std::numeric_limits<int>::max();
    for (int device : devices) safe = std::min(safe, device_safe_bins(global_alg, effective_samples, device));
    const int coarsening_limit = !options.coarsening ? 0 : (options.bin_max_fix > 0 ? options.bin_max_fix : safe);
    const int final_maximum = coarsening_limit > 0 && global_binned > coarsening_limit ? coarsening_limit
                                                                                         : global_binned;
    if (final_maximum > 65535) {
        throw std::invalid_argument("a gene has more than 65,535 bins; the histogram of one of its pairs exceeds the "
                                    "memory of any device");
    }
    const bool wide = final_maximum > 255;
    const size_t total = static_cast<size_t>(n_vars) * static_cast<size_t>(row_length);
    Result result;
    std::vector<uint8_t> bins8;
    std::vector<uint16_t> bins16;
    if (wide) bins16.resize(total);
    else bins8.resize(total);
    uint8_t* bins = wide ? reinterpret_cast<uint8_t*>(bins16.data()) : bins8.data();
    result.n_per_var.resize(static_cast<size_t>(n_vars));
    const auto second_start = std::chrono::steady_clock::now();
    for_blocks([&](int worker, int block) {
        bin_range(devices[worker], block_begin[block], block_begin[block + 1] - block_begin[block], false,
                  coarsening_limit, global_binned, bins, wide, result.n_per_var.data());
    });
    result.timings["binning"] = first_pass_seconds + seconds_since(second_start);
    result.timings["binning_blocks"] = static_cast<double>(n_blocks);
    HostBinsView view;
    view.bins = bins;
    view.wide = wide;
    view.n_per_var = result.n_per_var.data();
    view.n_vars = n_vars;
    view.n_time = work_time;
    view.n_components = n_components;
    view.bin_max_alg = global_alg;
    view.bin_max = *std::max_element(result.n_per_var.begin(), result.n_per_var.end());
    view.tau = options.tau;
    view.others = wide ? nullptr : others_host.data();
    result.n_vars = n_vars;
    result.n_time = work_time;
    result.n_components = n_components;
    result.bin_max_alg = global_alg;
    result.bin_max = view.bin_max;
    result.bin_max_dev = safe;
    result.device = devices.front();
    TENEX_CUDA_CHECK(cudaSetDevice(devices.front()));
    if (!options.series_starts.empty()) {
        // Several series: the TE in tiles of the bins of the lag pairs of the series (made from these bins).
        if (options.compute_network) {
            throw std::invalid_argument("the pooled surrogate test needs the bins of all genes on one device");
        }
        HostPairBins pairs = series_pair_bins(view, options);
        Options pair_options = options;
        pair_options.tau = pairs.view.tau;
        pair_options.series_starts.clear();
        run_host_tiles(pairs.view, pair_options, devices, result);
        if (options.return_bins) {
            result.bin_arrs_u8 = std::move(bins8);
            result.bin_arrs_u16 = std::move(bins16);
        } else {
            result.n_per_var.clear();
        }
        result.timings["total"] = seconds_since(wall_start);
        return result;
    }
    if (devices.size() == 1 && te_stage_fits(view, options)) {
        // The TE stage of run_pipeline_from from the final bins on the device (with the network when requested).
        Options te_options = options;
        te_options.coarsening = false;
        te_options.bin_max_fix = 0;
        te_options.return_bins = false;
        DeviceBuffer<uint8_t> device_bins(wide ? 0 : total);
        DeviceBuffer<uint16_t> device_wide_bins(wide ? total : 0);
        DeviceBuffer<int32_t> device_counts(static_cast<size_t>(n_vars));
        if (wide) {
            TENEX_CUDA_CHECK(cudaMemcpy(device_wide_bins.get(), bins16.data(), total * sizeof(uint16_t),
                                        cudaMemcpyHostToDevice));
        } else {
            TENEX_CUDA_CHECK(cudaMemcpy(device_bins.get(), bins8.data(), total, cudaMemcpyHostToDevice));
        }
        TENEX_CUDA_CHECK(cudaMemcpy(device_counts.get(), result.n_per_var.data(),
                                    static_cast<size_t>(n_vars) * sizeof(int32_t), cudaMemcpyHostToDevice));
        DeviceBins given;
        given.bins = wide ? reinterpret_cast<const uint8_t*>(device_wide_bins.get()) : device_bins.get();
        given.n_per_var = device_counts.get();
        given.n_time = work_time;
        given.n_components = n_components;
        given.bin_max_alg = global_alg;
        given.wide = wide;
        Result te = run_pipeline_complete_bins(given, n_vars, te_options);
        te.bin_max_dev = safe;
        for (const auto& [name, seconds] : result.timings) te.timings[name] = seconds;
        if (options.return_bins && options.device_outputs) {
            te.bins_device = wide ? device_wide_bins.share(devices.front()) : device_bins.share(devices.front());
            te.n_per_var_device = device_counts.share(devices.front());
        } else if (options.return_bins) {
            te.bin_arrs_u8 = std::move(bins8);
            te.bin_arrs_u16 = std::move(bins16);
            te.n_per_var = std::move(result.n_per_var);
        }
        te.timings["total"] = seconds_since(wall_start);
        return te;
    }
    if (options.compute_network) {
        throw std::invalid_argument("the pooled surrogate test needs the bins of all genes on one device");
    }
    run_host_tiles(view, options, devices, result);
    if (options.return_bins) {
        result.bin_arrs_u8 = std::move(bins8);
        result.bin_arrs_u16 = std::move(bins16);
    } else {
        result.n_per_var.clear();
    }
    result.timings["total"] = seconds_since(wall_start);
    return result;
}


Result run_pipeline_blocked(const HostInput& input, int n_vars, int64_t n_time, const Options& options,
                            const std::vector<int>& devices) {
    // The upload ring of each device for the copies of its blocks of genes (RingSlot; one worker for each device),
    // taken after the plan of the blocks and before any block is binned when the largest foreseen copy of the blocks
    // of the device reaches the ring size (the devices in parallel).
    std::map<int, RingSlot> rings;
    for (const int device : devices) rings[device].device = device;
    const BlockBinner binner = [&](int first_gene, int genes, const Options& bin_options) {
        const auto found = rings.find(bin_options.device);
        return run_pipeline_host(input.block(first_gene, n_time), genes, n_time, bin_options,
                                 found != rings.end() ? &found->second : nullptr);
    };
    const auto before_work = [&](const std::vector<int>& block_begin, int workers) {
        const int n_blocks = static_cast<int>(block_begin.size()) - 1;
        std::vector<std::exception_ptr> errors(static_cast<size_t>(workers));
        std::vector<std::thread> threads;
        const tenex_threads::JoinOnExit joined_threads(threads);
        for (int worker = 0; worker < workers; ++worker) {
            tenex_threads::start(threads, [&, worker] {
                try {
                    Options block_options = options;
                    block_options.device = devices[worker];
                    block_options.stop_after_binning = true;
                    block_options.sources.clear();          // (as bin_block bins a block)
                    size_t largest = 0;
                    for (int block = worker; block < n_blocks; block += workers) {
                        const int first = block_begin[block];
                        largest = std::max(largest, largest_host_copy(input.block(first, n_time),
                                                                      block_begin[block + 1] - first, n_time,
                                                                      block_options));
                    }
                    // (the slots exist; at() reads the map without inserting, from several threads at once)
                    rings.at(devices[worker]).prepare(largest);
                } catch (...) {
                    errors[worker] = std::current_exception();
                }
            });
        }
        tenex_threads::join_all(threads);
        for (const std::exception_ptr& error : errors) {
            if (error) std::rethrow_exception(error);
        }
    };
    return run_pipeline_blocked_with(
        binner, [&](int first_gene, int genes) { return input_block_bytes(input, first_gene, genes, n_time); },
        input.dense != nullptr, n_vars, n_time, options, devices, before_work);
}

// Whether the binning of all genes of a device matrix (in place on the device) of n_cells cells fits the plannable
// memory of options.device.
bool device_binning_fits(int n_vars, int64_t n_cells, const Options& options) {
    const int64_t work_time =
        options.binarization_mode < 0 && options.binning_mode == kFsbwI ? 2 * n_cells - 1 : n_cells;
    const int n_components = options.binarization_mode < 0 &&
        (options.binning_mode == kFsbwB || options.binning_mode == kFsbwT) ? 3 : 1;
    // the selection and the order of the cells (select_and_order_cells: the cells, their flags, the selected cells,
    // the count, the keys and their sorted copy beside the cell order), then the binning beside the cell order
    const size_t cells = static_cast<size_t>(std::max<int64_t>(n_cells, 1));
    const size_t need = std::max(
        allocated_bytes({cells * sizeof(int32_t), cells * sizeof(int32_t), cells, cells * sizeof(int32_t), sizeof(int),
                         cells * sizeof(uint32_t), cells * sizeof(uint32_t), cells * sizeof(int32_t)}),
        binning_bytes(options, n_vars, n_cells, work_time * n_components, 0, true, true));
    TENEX_CUDA_CHECK(cudaSetDevice(options.device));
    return need <= device_room_bytes(need);
}

// run_pipeline_device in blocks of genes: the cells are selected and ordered once, then every block of genes is
// gathered in that order and binned (run_pipeline_blocked_with).
Result run_pipeline_device_blocked(const DeviceMatrix& expression, int n_vars, const TrajectoryInput& trajectory,
                                   int32_t* order_out, int64_t* selected_out, void* upstream_stream,
                                   const Options& options) {
    TENEX_CUDA_CHECK(cudaSetDevice(options.device));
    StreamGuard stream_guard;
    const cudaStream_t stream = stream_guard.get();
    wait_for_upstream(upstream_stream, stream);
    int64_t n_time = expression.n_cells;
    DeviceBuffer<int32_t> own_order;
    const int32_t* order = nullptr;
    if (trajectory.pseudotime != nullptr || trajectory.selector != nullptr) {
        int32_t* written = order_out;
        if (written == nullptr) {
            own_order.reset(static_cast<size_t>(n_time));
            written = own_order.get();
        }
        n_time = select_and_order_cells(trajectory, n_time, written, stream);
        order = written;
    } else if (order_out != nullptr) {
        initialize_ids_kernel<<<launch_grid(n_time), kBlock, 0, stream>>>(order_out, n_time);
        TENEX_CUDA_CHECK(cudaGetLastError());
    }
    TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (selected_out != nullptr) *selected_out = n_time;
    if (n_time <= options.tau) {
        std::ostringstream message;
        message << "the trajectory selects " << n_time << " cells; more than tau (" << options.tau
                << ") are required";
        throw std::invalid_argument(message.str());
    }
    const BlockBinner binner = [&](int first_gene, int genes, const Options& bin_options) {
        DeviceMatrix rows_view = expression;
        rows_view.data = expression.data + static_cast<int64_t>(first_gene) * expression.row_stride;
        InputRows rows;
        rows.device = &rows_view;
        rows.order = order;
        return run_pipeline_from(rows, genes, n_time, bin_options, nullptr);
    };
    return run_pipeline_blocked_with(binner, [](int, int) { return size_t{0}; }, true, n_vars, n_time, options,
                                     {options.device}, nullptr);
}
}  // namespace

namespace {

Result run_pipeline_multi_input(
    const HostInput& input,
    int n_vars,
    int64_t n_time,
    const Options& options,
    const std::vector<int>& devices) {
    if (n_vars < 2 || n_time <= options.tau || options.tau < 1) {
        throw std::invalid_argument("data must contain at least two variables and more cells than tau");
    }
    if (devices.empty()) throw std::invalid_argument("devices must contain at least one CUDA device");
    if (std::set<int>(devices.begin(), devices.end()).size() != devices.size()) {
        throw std::invalid_argument("devices must not contain duplicates");
    }
    std::vector<int32_t> selected = options.sources;
    if (selected.empty()) {
        selected.resize(n_vars);
        for (int gene = 0; gene < n_vars; ++gene) selected[gene] = gene;
    }
    for (int32_t source : selected) {
        if (source < 0 || source >= n_vars) throw std::invalid_argument("source index is out of range");
    }
    const int workers = std::min<int>(static_cast<int>(devices.size()), static_cast<int>(selected.size()));
    const int home = devices.front();
    const auto wall_start = std::chrono::steady_clock::now();

    // Blocks of genes binned by the devices, and the sample layout of the bins (as run_pipeline_from sets it).
    std::vector<int> gene_begin(workers + 1);
    for (int worker = 0; worker <= workers; ++worker) {
        gene_begin[worker] = static_cast<int>(static_cast<int64_t>(n_vars) * worker / workers);
    }
    // A block whose binning does not fit its device: the genes are binned in smaller blocks and the TE runs in tiles
    // (run_pipeline_blocked, the same values).
    for (int worker = 0; worker < workers; ++worker) {
        if (!binning_fits(input.block(gene_begin[worker], n_time), gene_begin[worker + 1] - gene_begin[worker], n_time,
                          options, devices[worker])) {
            Result result = run_pipeline_blocked(input, n_vars, n_time, options,
                                                 std::vector<int>(devices.begin(), devices.begin() + workers));
            result.timings["total"] = seconds_since(wall_start);
            return result;
        }
    }
    const int64_t work_time =
        options.binarization_mode < 0 && options.binning_mode == kFsbwI ? 2 * n_time - 1 : n_time;
    const int n_components = options.binarization_mode < 0 &&
        (options.binning_mode == kFsbwB || options.binning_mode == kFsbwT) ? 3 : 1;
    const int64_t row_length = work_time * n_components;
    const int64_t total = static_cast<int64_t>(n_vars) * row_length;
    const int64_t effective_samples = series_effective_samples(options, work_time, n_components);
    const size_t row_bytes = static_cast<size_t>(n_vars) * sizeof(float);
    const int64_t chunk_rows = std::min<int64_t>(
        std::max<int64_t>(1, static_cast<int64_t>((size_t{32} << 20) / row_bytes)),
        static_cast<int64_t>(selected.size()));

    // Host memory: the final uint8 bins of every gene (each device writes its block and reads the others) and
    // two staging slots of rows of the TE matrix for every device but the first. Their pages are made resident
    // by helper threads while the devices bin.
    // One device (one source, or one device given) keeps its bins on the device without the host copies.
    const bool shared_bins = workers > 1;
    HostBytes exchange(shared_bins ? static_cast<size_t>(total) : 0);
    HostBytes staging(static_cast<size_t>(workers - 1) * 2 * static_cast<size_t>(chunk_rows) * row_bytes);
    // The input rows go to the devices as pageable copies: NumPy keeps large arrays on transparent huge pages,
    // which transfer at about 19 GB/s, while registering them would cost about 0.04 s per GB.
    HostPages exchange_pages;
    HostPages staging_pages;
    // Ring slots of the devices (the ring of each taken now, before any device has work, when the copy of its block
    // of genes reaches the ring size), let go when every block is binned.
    std::vector<size_t> block_bytes(workers);
    for (int worker = 0; worker < workers; ++worker) {
        block_bytes[worker] =
            input.block(gene_begin[worker], n_time).bytes(gene_begin[worker + 1] - gene_begin[worker], n_time);
    }
    std::vector<RingSlot> rings =
        make_rings(std::vector<int>(devices.begin(), devices.begin() + workers), block_bytes, [&](size_t worker) {
            Options block_options = options;
            block_options.device = devices[worker];
            block_options.stop_after_binning = true;
            block_options.sources.clear();                  // (as the workers bin their blocks)
            return largest_host_copy(input.block(gene_begin[worker], n_time),
                                     gene_begin[worker + 1] - gene_begin[worker], n_time, block_options);
        });

    // State shared by the workers.
    WorkerBarrier barrier(workers);
    std::vector<std::exception_ptr> errors(workers);
    std::vector<Result> binned(workers);           // binning of a block of genes
    std::vector<Result> partials(workers);         // TE of a block of sources
    std::vector<int> safe_limit(workers, 0);
    std::vector<int> local_bin_max(workers, 0);
    std::vector<std::unordered_map<std::string, double>> stage_seconds(workers);
    std::vector<int32_t> n_per_var_host(n_vars);
    // Samples of every gene outside its most frequent bin (the source statistic of the class execution), for the
    // split of the sources, and the first source of every device's block.
    std::vector<int64_t> others_host(n_vars, 0);
    std::vector<size_t> source_edge(workers + 1, 0);
    int global_alg = 0;
    int global_binned = 0;
    int global_bin_max = 0;
    bool host_route = false;
    // TE in tiles from the host bins (when the complete bins and the TE of a block do not fit a device)
    bool tile_route = false;
    std::vector<char> tile_fits(workers, 1);
    std::vector<int64_t> tile_counts(workers, 0);
    std::vector<int64_t> tile_shared_pairs(workers, 0);
    std::vector<int64_t> tile_global_pairs(workers, 0);
    double register_seconds = 0.0;
    // The TE matrix on devices[0], its pointer, and the queues of the other devices on devices[0].
    DeviceArray matrix_output;
    float* matrix = nullptr;
    bool matrix_on_host = false;
    HostFloats host_matrix;
    std::vector<uint8_t> bins_host;
    DeviceArray bins_output;
    DeviceArray n_per_var_output;
    struct HomeQueue {
        cudaStream_t stream = nullptr;
        cudaEvent_t done[2] = {nullptr, nullptr};
    };
    std::vector<HomeQueue> home_queues(workers);
    struct HomeQueueGuard {
        std::vector<HomeQueue>& queues;
        int device;
        ~HomeQueueGuard() {
            cudaSetDevice(device);
            for (HomeQueue& queue : queues) {
                // the copies queued on the stream end before the stream and the outputs they write go away (an
                // exception leaves the scope with copies in flight)
                if (queue.stream != nullptr) cudaStreamSynchronize(queue.stream);
                for (cudaEvent_t event : queue.done) if (event != nullptr) cudaEventDestroy(event);
                if (queue.stream != nullptr) cudaStreamDestroy(queue.stream);
            }
        }
    } home_queue_guard{home_queues, home};

    // Runs `body` (host page registrations) on the device of the calling thread restored afterwards.
    const auto on_home = [&](auto&& body) {
        int previous = home;
        cudaGetDevice(&previous);
        cudaSetDevice(home);
        const auto mark = std::chrono::steady_clock::now();
        body();
        register_seconds += seconds_since(mark);
        cudaSetDevice(previous);
    };

    auto worker_body = [&](int worker) {
        const int device = devices[worker];
        TENEX_CUDA_CHECK(cudaSetDevice(device));
        StreamGuard stream_guard;
        const cudaStream_t stream = stream_guard.get();
        const int first_gene = gene_begin[worker];
        const int genes = gene_begin[worker + 1] - first_gene;
        const int64_t block_total = static_cast<int64_t>(genes) * row_length;
        auto mark = std::chrono::steady_clock::now();

        // The host pages of this device's block of bins and of its staging slots become resident while the
        // device bins (a thread of the pools, joined on every way out).
        std::vector<std::thread> prefault;
        const tenex_threads::JoinOnExit joined_prefault(prefault);
        tenex_threads::start(prefault, [&, worker] {
            if (shared_bins) {
                exchange.prefault(static_cast<size_t>(first_gene) * row_length, static_cast<size_t>(block_total));
            }
            if (worker > 0) {
                const size_t slot_bytes = 2 * static_cast<size_t>(chunk_rows) * row_bytes;
                staging.prefault(static_cast<size_t>(worker - 1) * slot_bytes, slot_bytes);
            }
        });

        // Stage 1: the bins of this block of genes before coarsening.
        {
            Options bin_options = options;
            bin_options.device = device;
            bin_options.sources.clear();
            bin_options.stop_after_binning = true;
            bin_options.return_bins = false;
            bin_options.device_outputs = false;
            binned[worker] = run_pipeline_host(input.block(first_gene, n_time), genes, n_time,
                                               bin_options, &rings[worker]);
        }
        stage_seconds[worker]["multi_binning"] = seconds_since(mark);
        if (!barrier.wait([&] {
                // Largest bin counts of the complete matrix, before and after a bin limit.
                for (const Result& part : binned) {
                    if (part.n_time != work_time || part.n_components != n_components) {
                        throw std::logic_error("native multi-GPU binning returned an unexpected sample layout");
                    }
                    global_alg = std::max(global_alg, part.bin_max_alg);
                    global_binned = std::max(global_binned, part.bin_max_binned);
                }
                on_home([&] { for (RingSlot& ring : rings) ring.ring.reset(); });
            })) {
            return;
        }

        // Stage 2: coarsening of this block with the limit that the complete matrix sets on this device.
        mark = std::chrono::steady_clock::now();
        Result& own = binned[worker];
        safe_limit[worker] = device_safe_bins(global_alg, effective_samples, device);
        const int coarsening_limit = !options.coarsening
            ? 0
            : (options.bin_max_fix > 0 ? options.bin_max_fix : safe_limit[worker]);
        int32_t* block_counts = static_cast<int32_t*>(own.n_per_var_device.data.get());
        const bool raw_u8 = own.raw_bins_device.element_size == 1;
        const bool raw_u16 = own.raw_bins_device.element_size == 2;
        if (coarsening_limit > 0 && global_binned > coarsening_limit) {
            if (raw_u8) {
                coarsen_kernel<uint8_t><<<launch_grid(block_total), kBlock, 0, stream>>>(
                    static_cast<uint8_t*>(own.raw_bins_device.data.get()), block_counts, block_total,
                    row_length, coarsening_limit);
            } else if (raw_u16) {
                coarsen_kernel<uint16_t><<<launch_grid(block_total), kBlock, 0, stream>>>(
                    static_cast<uint16_t*>(own.raw_bins_device.data.get()), block_counts, block_total,
                    row_length, coarsening_limit);
            } else {
                coarsen_kernel<int32_t><<<launch_grid(block_total), kBlock, 0, stream>>>(
                    static_cast<int32_t*>(own.raw_bins_device.data.get()), block_counts, block_total,
                    row_length, coarsening_limit);
            }
            update_bin_counts_kernel<<<launch_grid(genes), kBlock, 0, stream>>>(
                block_counts, genes, coarsening_limit);
            TENEX_CUDA_CHECK(cudaGetLastError());
        }
        TENEX_CUDA_CHECK(cudaMemcpyAsync(
            n_per_var_host.data() + first_gene, block_counts, static_cast<size_t>(genes) * sizeof(int32_t),
            cudaMemcpyDeviceToHost, stream));
        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
        local_bin_max[worker] = *std::max_element(n_per_var_host.begin() + first_gene,
                                                  n_per_var_host.begin() + first_gene + genes);
        tenex_threads::join_all(prefault);
        if (!barrier.wait([&] {
                global_bin_max = *std::max_element(local_bin_max.begin(), local_bin_max.end());
                // Bins above 255 values take the host route. Automatic coarsening on devices with different limits
                // runs again with the smallest limit on every device (after the workers return).
                const bool equal_limits =
                    std::equal(safe_limit.begin() + 1, safe_limit.end(), safe_limit.begin());
                host_route = global_bin_max > 255 ||
                    (options.coarsening && options.bin_max_fix == 0 && !equal_limits);
                if (!host_route && shared_bins) {
                    on_home([&] {
                        exchange_pages.lock(reinterpret_cast<uintptr_t>(exchange.data),
                                            reinterpret_cast<uintptr_t>(exchange.data) + exchange.capacity);
                    });
                }
            })) {
            return;
        }
        if (host_route) return;

        // The final bins of this block (compact), then the complete final bins on this device: this block and the
        // others from the host.
        // (raw 8-bit bins are the compact bins of the block: they are read in place)
        DeviceArray own_raw_u8 = raw_u8 ? own.raw_bins_device : DeviceArray();
        DeviceBuffer<uint8_t> own_compact(raw_u8 ? 0 : static_cast<size_t>(block_total));
        uint8_t* own_bins = raw_u8 ? static_cast<uint8_t*>(own_raw_u8.data.get()) : own_compact.get();
        if (raw_u8) {
            // already compact
        } else if (raw_u16) {
            compact_bins_kernel<uint16_t><<<launch_grid(block_total), kBlock, 0, stream>>>(
                static_cast<const uint16_t*>(own.raw_bins_device.data.get()), own_bins, block_total);
        } else {
            compact_bins_kernel<int32_t><<<launch_grid(block_total), kBlock, 0, stream>>>(
                static_cast<const int32_t*>(own.raw_bins_device.data.get()), own_bins, block_total);
        }
        TENEX_CUDA_CHECK(cudaGetLastError());
        {
            DeviceBuffer<int32_t> dominant_block(static_cast<size_t>(genes));
            DeviceBuffer<int64_t> others_block(static_cast<size_t>(genes));
            dominant_bin_kernel<uint8_t><<<genes, kBlock, global_bin_max * sizeof(int32_t), stream>>>(
                own_bins, block_counts, row_length, effective_samples, dominant_block.get(), others_block.get());
            TENEX_CUDA_CHECK(cudaGetLastError());
            TENEX_CUDA_CHECK(cudaMemcpyAsync(others_host.data() + first_gene, others_block.get(),
                                             static_cast<size_t>(genes) * sizeof(int64_t), cudaMemcpyDeviceToHost,
                                             stream));
            if (shared_bins) {
                TENEX_CUDA_CHECK(cudaMemcpyAsync(exchange.data + static_cast<int64_t>(first_gene) * row_length,
                                                 own_bins, static_cast<size_t>(block_total), cudaMemcpyDeviceToHost,
                                                 stream));
            }
            TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        own.raw_bins_device = DeviceArray();
        own.n_per_var_device = DeviceArray();
        if (!barrier.wait([&] {
                // Contiguous blocks of the sources with equal estimated work: a pair of the class execution
                // costs about 5 ns plus 2 ps per sample of the source outside its dominant bin (RTX PRO 6000,
                // CeNGEN and zebrafish), so a source counts 2,500 samples plus those samples. The blocks only
                // decide which device computes a pair, not its arithmetic.
                const size_t count = selected.size();
                std::vector<double> cumulative(count + 1, 0.0);
                for (size_t index = 0; index < count; ++index) {
                    cumulative[index + 1] = cumulative[index] + 2500.0 +
                        static_cast<double>(others_host[selected[index]]);
                }
                source_edge[0] = 0;
                source_edge[workers] = count;
                for (int block = 1; block < workers; ++block) {
                    const double goal = cumulative[count] * block / workers;
                    size_t edge = static_cast<size_t>(
                        std::lower_bound(cumulative.begin(), cumulative.end(), goal) - cumulative.begin());
                    edge = std::max(edge, source_edge[block - 1] + 1);
                    edge = std::min(edge, count - static_cast<size_t>(workers - block));
                    source_edge[block] = edge;
                }
            })) {
            return;
        }
        // When the complete bins with the TE of this block of sources (and on devices[0] the TE matrix) do not fit a
        // device, every device computes its block of sources in tiles from the final bins in host memory, into a
        // host matrix (the same values).
        {
            HostBinsView view;
            view.n_per_var = n_per_var_host.data();
            view.n_vars = n_vars;
            view.n_time = work_time;
            view.n_components = n_components;
            view.bin_max_alg = global_alg;
            view.bin_max = global_bin_max;
            view.tau = options.tau;
            Options block_options = options;
            block_options.sources.assign(selected.begin() + source_edge[worker],
                                         selected.begin() + source_edge[worker + 1]);
            block_options.return_te = worker == 0;
            block_options.return_pair_te = false;
            block_options.device_outputs = worker == 0 && options.return_bins;
            block_options.return_bins = worker == 0 && options.return_bins;
            // (the compact block stays on the device until the complete bins hold it)
            tile_fits[worker] = te_stage_fits(view, block_options) ? 1 : 0;
        }
        if (!barrier.wait([&] {
                tile_route = std::find(tile_fits.begin(), tile_fits.end(), 0) != tile_fits.end();
                if (tile_route) {
                    matrix_on_host = true;
                    host_matrix.assign(static_cast<size_t>(n_vars) * n_vars, 0.0f);
                }
            })) {
            return;
        }
        if (tile_route) {
            mark = std::chrono::steady_clock::now();
            std::vector<uint8_t> single_bins;
            const uint8_t* host_bins = exchange.data;
            if (!shared_bins) {
                single_bins.resize(static_cast<size_t>(total));
                TENEX_CUDA_CHECK(cudaMemcpy(single_bins.data(), own_bins, static_cast<size_t>(total),
                                            cudaMemcpyDeviceToHost));
                host_bins = single_bins.data();
            }
            own_compact.release();
            own_raw_u8 = DeviceArray();
            HostBinsView view;
            view.bins = host_bins;
            view.n_per_var = n_per_var_host.data();
            view.n_vars = n_vars;
            view.n_time = work_time;
            view.n_components = n_components;
            view.bin_max_alg = global_alg;
            view.bin_max = global_bin_max;
            view.tau = options.tau;
            view.others = others_host.data();
            PairWriter writer;
            writer.matrix = host_matrix.data();
            writer.n_vars = n_vars;
            const std::vector<int32_t> block_sources(selected.begin() + source_edge[worker],
                                                     selected.begin() + source_edge[worker + 1]);
            int64_t tiles = 0;
            std::unordered_map<std::string, double> tile_seconds;
            // (several series: the tiles of the bins of their lag pairs)
            HostPairBins pairs;
            const HostBinsView* tile_view = &view;
            if (!options.series_starts.empty()) {
                pairs = series_pair_bins(view, options);
                tile_view = &pairs.view;
            }
            tiles_on_device(*tile_view, block_sources, options, device, writer, tile_seconds, tiles);
            count_plan_pairs(*tile_view, block_sources, tile_shared_pairs[worker], tile_global_pairs[worker]);
            tile_counts[worker] = tiles;
            if (worker == 0 && options.return_bins) bins_host.assign(host_bins, host_bins + total);
            stage_seconds[worker]["multi_te"] = seconds_since(mark);
            return;
        }
        DeviceBuffer<uint8_t> bins(static_cast<size_t>(total));
        TENEX_CUDA_CHECK(cudaMemcpyAsync(bins.get() + static_cast<int64_t>(first_gene) * row_length, own_bins,
                                         static_cast<size_t>(block_total), cudaMemcpyDeviceToDevice, stream));
        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
        own_compact.release();
        own_raw_u8 = DeviceArray();
        if (shared_bins) {
            if (first_gene > 0) {
                TENEX_CUDA_CHECK(cudaMemcpyAsync(bins.get(), exchange.data,
                                                 static_cast<size_t>(first_gene) * row_length,
                                                 cudaMemcpyHostToDevice, stream));
            }
            const int64_t after = static_cast<int64_t>(first_gene + genes) * row_length;
            if (after < total) {
                TENEX_CUDA_CHECK(cudaMemcpyAsync(bins.get() + after, exchange.data + after,
                                                 static_cast<size_t>(total - after), cudaMemcpyHostToDevice, stream));
            }
        }
        DeviceBuffer<int32_t> n_per_var(n_vars);
        TENEX_CUDA_CHECK(cudaMemcpyAsync(n_per_var.get(), n_per_var_host.data(),
                                         static_cast<size_t>(n_vars) * sizeof(int32_t), cudaMemcpyHostToDevice,
                                         stream));
        if (worker == 0) {
            // The TE matrix, zero outside the pairs, before any device writes its rows. When devices[0] cannot
            // hold it next to the bins, every device writes its rows into a host matrix instead
            // (the test hook native_multi_host_matrix selects it, for the tests of that route).
            const size_t matrix_bytes = static_cast<size_t>(n_vars) * n_vars * sizeof(float);
            void* pointer = nullptr;
            if (tenex_hooks::get("native_multi_host_matrix") == nullptr &&
                cudaMalloc(&pointer, matrix_bytes) == cudaSuccess) {
                DeviceBuffer<float> matrix_buffer;
                matrix_buffer.adopt(static_cast<float*>(pointer), static_cast<size_t>(n_vars) * n_vars);
                TENEX_CUDA_CHECK(cudaMemsetAsync(matrix_buffer.get(), 0, matrix_bytes, stream));
                matrix = matrix_buffer.get();
                matrix_output = matrix_buffer.share(device);
            } else {
                cudaGetLastError();
                matrix_on_host = true;
            }
        }
        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
        stage_seconds[worker]["multi_bins_exchange"] = seconds_since(mark);
        if (!barrier.wait([&] {
                if (matrix_on_host) host_matrix.assign(static_cast<size_t>(n_vars) * n_vars, 0.0f);
                on_home([&] {
                    exchange_pages.release();
                    if (shared_bins && !matrix_on_host) {
                        staging_pages.lock(reinterpret_cast<uintptr_t>(staging.data),
                                           reinterpret_cast<uintptr_t>(staging.data) + staging.capacity);
                    }
                    for (int other = 1; other < workers && !matrix_on_host; ++other) {
                        HomeQueue& queue = home_queues[other];
                        TENEX_CUDA_CHECK(cudaStreamCreateWithFlags(&queue.stream, cudaStreamNonBlocking));
                        for (cudaEvent_t& event : queue.done) {
                            TENEX_CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
                        }
                    }
                });
            })) {
            return;
        }

        // Stage 3: the pairs of this block of sources from the complete bins.
        mark = std::chrono::steady_clock::now();
        const size_t source_begin = source_edge[worker];
        const int block_sources = static_cast<int>(source_edge[worker + 1] - source_begin);
        Options te_options = options;
        te_options.device = device;
        te_options.sources.assign(selected.begin() + source_begin, selected.begin() + source_begin + block_sources);
        te_options.coarsening = false;
        te_options.bin_max_fix = 0;
        te_options.compute_network = false;
        te_options.n_surrogates = 0;
        te_options.return_te = false;
        te_options.return_pair_te = true;
        te_options.pair_te_device = true;
        te_options.return_bins = false;
        te_options.device_outputs = true;
        te_options.stop_after_binning = false;
        DeviceBins device_bins;
        device_bins.bins = bins.get();
        device_bins.n_per_var = n_per_var.get();
        device_bins.n_time = work_time;
        device_bins.n_components = n_components;
        device_bins.bin_max_alg = global_alg;
        partials[worker] = run_pipeline_complete_bins(device_bins, n_vars, te_options);
        Result& part = partials[worker];
        if (part.bin_max_dev != safe_limit[worker] || part.bin_max != global_bin_max) {
            throw std::logic_error("native multi-GPU worker geometry differs from the binning stage");
        }
        const int64_t block_pairs = static_cast<int64_t>(block_sources) * (n_vars - 1);
        if (part.te_pairs_device.count != block_pairs) {
            throw std::runtime_error("native multi-GPU worker returned an invalid pair count");
        }
        DeviceBuffer<int32_t> source_ids(static_cast<size_t>(block_sources));
        TENEX_CUDA_CHECK(cudaMemcpyAsync(source_ids.get(), te_options.sources.data(),
                                         static_cast<size_t>(block_sources) * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream));
        const float* pairs = static_cast<const float*>(part.te_pairs_device.data.get());
        if (worker == 0 && !matrix_on_host) {
            assemble_te_kernel<<<launch_grid(block_pairs), kBlock, 0, stream>>>(
                pairs, matrix, source_ids.get(), n_vars, block_sources, block_pairs);
            TENEX_CUDA_CHECK(cudaGetLastError());
            TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
            part.te_pairs_device = DeviceArray();
            if (options.return_bins) {
                bins_output = bins.share(device);
                n_per_var_output = n_per_var.share(device);
            }
            stage_seconds[worker]["multi_te"] = seconds_since(mark);
            return;
        }
        // Other devices: the rows of the block in the matrix layout, then through their two page-locked staging
        // slots into their rows of the matrix on devices[0] (consecutive sources in one copy): the copy of a
        // chunk to the host overlaps the copy of the previous chunk to devices[0]. With a host matrix, every
        // device copies its rows there.
        if (worker == 0 && options.return_bins) {
            // The bins go to the host with the host matrix.
            bins_host.resize(static_cast<size_t>(total));
            TENEX_CUDA_CHECK(cudaMemcpyAsync(bins_host.data(), bins.get(), static_cast<size_t>(total),
                                             cudaMemcpyDeviceToHost, stream));
            TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        bins.release();
        n_per_var.release();
        DeviceBuffer<float> block(static_cast<size_t>(block_sources) * n_vars);
        TENEX_CUDA_CHECK(cudaMemsetAsync(block.get(), 0, block.size() * sizeof(float), stream));
        assemble_rows_kernel<<<launch_grid(block_pairs), kBlock, 0, stream>>>(
            pairs, block.get(), source_ids.get(), n_vars, block_pairs);
        TENEX_CUDA_CHECK(cudaGetLastError());
        TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
        part.te_pairs_device = DeviceArray();
        stage_seconds[worker]["multi_te"] = seconds_since(mark);
        mark = std::chrono::steady_clock::now();
        if (matrix_on_host) {
            for (int64_t first = 0; first < block_sources;) {
                int64_t last = first + 1;
                const int32_t start_source = te_options.sources[first];
                while (last < block_sources && te_options.sources[last] == start_source + (last - first)) ++last;
                TENEX_CUDA_CHECK(cudaMemcpyAsync(host_matrix.data() + static_cast<int64_t>(start_source) * n_vars,
                                                 block.get() + first * n_vars,
                                                 static_cast<size_t>(last - first) * row_bytes,
                                                 cudaMemcpyDeviceToHost, stream));
                first = last;
            }
            TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
            stage_seconds[worker]["multi_gather"] = seconds_since(mark);
            return;
        }
        HomeQueue& queue = home_queues[worker];
        float* slots = reinterpret_cast<float*>(
            staging.data + static_cast<size_t>(worker - 1) * 2 * static_cast<size_t>(chunk_rows) * row_bytes);
        int64_t chunk = 0;
        for (int64_t row = 0; row < block_sources; row += chunk_rows, ++chunk) {
            const int64_t rows = std::min<int64_t>(chunk_rows, block_sources - row);
            const int slot = static_cast<int>(chunk % 2);
            float* slot_rows = slots + static_cast<int64_t>(slot) * chunk_rows * n_vars;
            if (chunk >= 2) TENEX_CUDA_CHECK(cudaEventSynchronize(queue.done[slot]));
            TENEX_CUDA_CHECK(cudaSetDevice(device));
            TENEX_CUDA_CHECK(cudaMemcpyAsync(slot_rows, block.get() + row * n_vars,
                                             static_cast<size_t>(rows) * row_bytes, cudaMemcpyDeviceToHost, stream));
            TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
            TENEX_CUDA_CHECK(cudaSetDevice(home));
            for (int64_t first = 0; first < rows;) {
                int64_t last = first + 1;
                const int32_t start_source = te_options.sources[row + first];
                while (last < rows && te_options.sources[row + last] == start_source + (last - first)) ++last;
                TENEX_CUDA_CHECK(cudaMemcpyAsync(matrix + static_cast<int64_t>(start_source) * n_vars,
                                                 slot_rows + first * n_vars,
                                                 static_cast<size_t>(last - first) * row_bytes,
                                                 cudaMemcpyHostToDevice, queue.stream));
                first = last;
            }
            TENEX_CUDA_CHECK(cudaEventRecord(queue.done[slot], queue.stream));
        }
        TENEX_CUDA_CHECK(cudaStreamSynchronize(queue.stream));
        TENEX_CUDA_CHECK(cudaSetDevice(device));
        stage_seconds[worker]["multi_gather"] = seconds_since(mark);
    };

    std::vector<std::thread> threads;
    const tenex_threads::JoinOnExit joined_threads(threads, [&] { barrier.fail(); });
    threads.reserve(workers);
    for (int worker = 0; worker < workers; ++worker) {
        tenex_threads::start(threads, [&, worker]() {
            try {
                worker_body(worker);
            } catch (...) {
                errors[worker] = std::current_exception();
                barrier.fail();
            }
        });
    }
    tenex_threads::join_all(threads);
    {
        // No device has work in flight now.
        const auto mark = std::chrono::steady_clock::now();
        TENEX_CUDA_CHECK(cudaSetDevice(home));
        for (RingSlot& ring : rings) ring.ring.reset();
        exchange_pages.release();
        staging_pages.release();
        register_seconds += seconds_since(mark);
    }
    for (const std::exception_ptr& error : errors) {
        if (!error) continue;
        try {
            std::rethrow_exception(error);
        } catch (const BinsDoNotFit&) {
            // bins wider than 8 bits that do not fit beside the other genes of a block: smaller blocks
            Result result = run_pipeline_blocked(input, n_vars, n_time, options,
                                                 std::vector<int>(devices.begin(), devices.begin() + workers));
            result.timings["total"] = seconds_since(wall_start);
            return result;
        }
    }
    if (host_route) {
        binned.clear();
        if (options.coarsening && options.bin_max_fix == 0 && global_bin_max <= 255) {
            // Automatic coarsening on devices of different shared memory: every device merges the bins to the
            // smallest of their limits, so the matrix is that of one limit (the smallest device's).
            Options common = options;
            common.bin_max_fix = *std::min_element(safe_limit.begin(), safe_limit.end());
            Result result = run_pipeline_multi_input(input, n_vars, n_time, common, devices);
            result.timings["total"] = seconds_since(wall_start);
            return result;
        }
        Result result = run_pipeline_multi_host(input, n_vars, n_time, options, devices, selected);
        result.timings["total"] = seconds_since(wall_start);
        return result;
    }

    Result combined;
    combined.n_vars = n_vars;
    combined.n_time = work_time;
    combined.n_components = n_components;
    combined.bin_max_alg = global_alg;
    combined.bin_max = global_bin_max;
    combined.bin_max_dev = *std::min_element(safe_limit.begin(), safe_limit.end());
    for (int worker = 0; worker < workers; ++worker) {
        merge_worker_timings(combined, binned[worker]);
        merge_worker_timings(combined, partials[worker]);
        for (const auto& [name, seconds] : stage_seconds[worker]) {
            combined.timings[name] = std::max(combined.timings[name], seconds);
        }
        combined.shared_memory_pairs += tile_route ? tile_shared_pairs[worker] : partials[worker].shared_memory_pairs;
        combined.global_memory_pairs += tile_route ? tile_global_pairs[worker] : partials[worker].global_memory_pairs;
    }
    if (tile_route) {
        int64_t tiles = 0;
        for (int64_t count : tile_counts) tiles += count;
        combined.timings["te_tiles"] = static_cast<double>(tiles);
        if (options.return_bins) combined.n_per_var = n_per_var_host;
    }
    combined.timings["multi_host_pages"] = register_seconds;
    combined.device = home;
    if (matrix_on_host) {
        combined.te_matrix = std::move(host_matrix);
        combined.bin_arrs_u8 = std::move(bins_host);
        combined.timings["multi_host_matrix"] = 1.0;
    } else if (options.return_bins) {
        combined.te_matrix_device = std::move(matrix_output);
        combined.bins_device = std::move(bins_output);
        combined.n_per_var_device = std::move(n_per_var_output);
    } else {
        combined.te_matrix_device = std::move(matrix_output);
    }
    combined.timings["total"] = seconds_since(wall_start);
    return combined;
}

}  // namespace

Result run_pipeline_multi(
    const float* host_data,
    int n_vars,
    int64_t n_time,
    const Options& options,
    const std::vector<int>& devices) {
    if (host_data == nullptr) throw std::invalid_argument("host_data is null");
    HostInput input;
    input.dense = host_data;
    return run_pipeline_multi_input(input, n_vars, n_time, options, devices);
}

Result run_pipeline_multi_csr(
    const HostCsr& csr,
    int n_vars,
    int64_t n_time,
    const Options& options,
    const std::vector<int>& devices) {
    if (csr.indptr == nullptr || csr.indices == nullptr || csr.values == nullptr) {
        throw std::invalid_argument("the sparse rows are null");
    }
    HostInput input;
    input.csr = csr;
    return run_pipeline_multi_input(input, n_vars, n_time, options, devices);
}

namespace {

__global__ void narrow_index_kernel(const int64_t* __restrict__ input, int64_t count, int32_t* __restrict__ output) {
    for (int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         e < count;
         e += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        output[e] = static_cast<int32_t>(input[e]);
    }
}

}  // namespace

DpiResult dpi_removed_edges(
    const DpiEdgeArrays& edges,
    int n_vars,
    float trim_threshold,
    int device,
    void* upstream_stream,
    bool statistics) {
    const int64_t count = edges.count;
    if (count < 0 || n_vars < 1) throw std::invalid_argument("invalid edge list");
    if (edges.host && edges.wide) throw std::invalid_argument("edges in host memory must be int32");
    if (count > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        throw std::length_error("DPI supports at most 2^31 - 1 edges");
    }
    DpiResult result;
    last_network_plan.dpi_passes = 0;
    last_network_plan.dpi_chunks = 0;
    TENEX_CUDA_CHECK(cudaSetDevice(device));
    DeviceBuffer<uint8_t> removed(edges.host ? 0 : static_cast<size_t>(std::max<int64_t>(count, 1)));
    if (edges.host) {
        result.on_host = true;
        result.removed_host.assign(static_cast<size_t>(count), 0);
    }
    if (count > 0) {
        StreamGuard stream_guard;
        const cudaStream_t stream = stream_guard.get();
        wait_for_upstream(upstream_stream, stream);
        unsigned long long counters[5] = {0, 0, 0, 0, 0};
        // The evaluation of every edge at once (dpi_existence on int32 device copies of the edges) when it fits the
        // device memory that is plannable now, else in passes over ranges of the mediators (dpi_split), with the
        // same removed edges.
        // (the removed flags of device edges, then the int32 copies: sources and targets, with host edges also the
        // values and the flags)
        const size_t edges_bytes = static_cast<size_t>(count) * sizeof(int32_t);
        std::vector<size_t> copies;
        if (!edges.host) copies.push_back(static_cast<size_t>(std::max<int64_t>(count, 1)));
        if (edges.host || edges.wide) copies.insert(copies.end(), {edges_bytes, edges_bytes});
        if (edges.host) copies.insert(copies.end(), {edges_bytes, static_cast<size_t>(count)});
        const size_t need = dpi_existence_bytes(copies, count, n_vars, stream);
        const size_t room = plannable_device_bytes(need);
        if (need <= room) {
            DeviceBuffer<int32_t> narrow_sources;
            DeviceBuffer<int32_t> narrow_targets;
            DeviceBuffer<float> device_values;
            DeviceBuffer<uint8_t> device_removed;
            const int32_t* sources = static_cast<const int32_t*>(edges.sources);
            const int32_t* targets = static_cast<const int32_t*>(edges.targets);
            const float* values = edges.values;
            uint8_t* flags = removed.get();
            if (edges.host) {
                narrow_sources.reset(count);
                narrow_targets.reset(count);
                device_values.reset(count);
                device_removed.reset(count);
                TENEX_CUDA_CHECK(cudaMemcpyAsync(narrow_sources.get(), edges.sources, count * sizeof(int32_t),
                                                 cudaMemcpyHostToDevice, stream));
                TENEX_CUDA_CHECK(cudaMemcpyAsync(narrow_targets.get(), edges.targets, count * sizeof(int32_t),
                                                 cudaMemcpyHostToDevice, stream));
                TENEX_CUDA_CHECK(cudaMemcpyAsync(device_values.get(), edges.values, count * sizeof(float),
                                                 cudaMemcpyHostToDevice, stream));
                sources = narrow_sources.get();
                targets = narrow_targets.get();
                values = device_values.get();
                flags = device_removed.get();
            } else if (edges.wide) {
                narrow_sources.reset(count);
                narrow_targets.reset(count);
                narrow_index_kernel<<<launch_grid(count), kBlock, 0, stream>>>(
                    static_cast<const int64_t*>(edges.sources), count, narrow_sources.get());
                narrow_index_kernel<<<launch_grid(count), kBlock, 0, stream>>>(
                    static_cast<const int64_t*>(edges.targets), count, narrow_targets.get());
                TENEX_CUDA_CHECK(cudaGetLastError());
                sources = narrow_sources.get();
                targets = narrow_targets.get();
            }
            dpi_existence(sources, targets, values, count, n_vars, trim_threshold, flags, stream,
                          statistics ? counters : nullptr, statistics);
            if (edges.host) {
                TENEX_CUDA_CHECK(cudaMemcpyAsync(result.removed_host.data(), flags, static_cast<size_t>(count),
                                                 cudaMemcpyDeviceToHost, stream));
                TENEX_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
        } else {
            DpiStream stream_edges;
            stream_edges.sources = edges.sources;
            stream_edges.targets = edges.targets;
            stream_edges.values = edges.values;
            stream_edges.wide = edges.wide;
            stream_edges.host = edges.host;
            stream_edges.count = count;
            if (!edges.host) TENEX_CUDA_CHECK(cudaMemsetAsync(removed.get(), 0, static_cast<size_t>(count), stream));
            dpi_split(stream_edges, n_vars, trim_threshold, room, edges.host ? nullptr : removed.get(),
                      edges.host ? result.removed_host.data() : nullptr, stream, statistics ? counters : nullptr);
        }
        if (statistics) {
            result.counts["out_candidates"] = static_cast<int64_t>(counters[0]);
            result.counts["in_candidates"] = static_cast<int64_t>(counters[1]);
            result.counts["min_candidates"] = static_cast<int64_t>(counters[2]);
            result.counts["visited"] = static_cast<int64_t>(counters[3]);
            result.counts["earlier_native_scanned"] = static_cast<int64_t>(counters[4]);
        }
    }
    if (!edges.host) result.removed = removed.share(device);
    return result;
}

DpiResult dpi_removed(
    const int64_t* sources,
    const int64_t* targets,
    const float* values,
    int64_t count,
    int n_vars,
    float trim_threshold,
    int device,
    void* upstream_stream,
    bool statistics) {
    DpiEdgeArrays edges;
    edges.sources = sources;
    edges.targets = targets;
    edges.values = values;
    edges.count = count;
    edges.wide = true;
    return dpi_removed_edges(edges, n_vars, trim_threshold, device, upstream_stream, statistics);
}

NetworkPlanStats last_network_plan_stats() { return last_network_plan; }

size_t binning_need_bytes(const Options& options, int64_t genes, int64_t n_time, int64_t row_length,
                          size_t input_bytes, bool dense) {
    return binning_bytes(options, genes, n_time, row_length, input_bytes, dense, false);
}

size_t plannable_bytes() { return device_room_bytes(0); }

size_t allocation_bytes(const std::vector<size_t>& sizes) { return allocated_bytes(sizes); }

int release_upload_rings() {
    UploadRingPool* pool = upload_ring_pool;
    std::vector<std::shared_ptr<HostRing>> dropped;
    {
        const std::lock_guard<std::mutex> lock(pool->mutex);
        for (auto& item : pool->entries) {
            const std::lock_guard<std::mutex> entry_lock(item.second->mutex);
            if (item.second->ring) dropped.push_back(std::move(item.second->ring));
        }
    }
    const int count = static_cast<int>(dropped.size());
    dropped.clear();            // (a ring that a running call holds is freed when that call ends)
    return count;
}

UploadRingStats upload_ring_stats() {
    UploadRingStats stats;
    stats.made = upload_rings_made.load();
    stats.freed = upload_rings_freed.load();
    UploadRingPool* pool = upload_ring_pool;
    const std::lock_guard<std::mutex> lock(pool->mutex);
    for (auto& item : pool->entries) {
        const std::lock_guard<std::mutex> entry_lock(item.second->mutex);
        if (item.second->ring) ++stats.kept;
    }
    return stats;
}

}  // namespace tenex_native
