// Memory plans of the pseudotime stages. A stage takes what it needs when that fits the memory available at that
// point (less the allocations of the same call still to come) and splits its work only when it does not; the values
// of a stage never depend on its plan.
//
// device_room follows tenex/_memory_plan.py device_room: the free memory of the device (within the memory fraction of
// this process, torch.cuda.set_per_process_memory_fraction, in whole allocator granules) and the cached segments of
// the PyTorch allocator that hold no tensor (it releases them when an allocation does not fit). As in the native
// pipeline, the test hook "native_plan_bytes" bounds the plans (so that the tests reach the split plans on small
// inputs) and the test hook "native_device_bytes" emulates a smaller device for the refusal of a unit that does not
// split (device_capacity). The hooks are those of test_hooks.h (tenex._hooks on the Python side).
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <string>
#include <vector>

#if defined(TENEX_WITH_CUDA) || __has_include(<c10/core/AllocatorConfig.h>)
#include <c10/core/AllocatorConfig.h>
#define TNX_HAS_ALLOCATOR_CONFIG 1
#endif

#include "kernel_stack_stage.h"
#include "memory_refusal.h"
#include "test_hooks.h"
#include "trajectory/common/host_memory.h"

#if defined(TENEX_WITH_CUDA)
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

#include "cache_release.h"
#include "kernel_stack.h"
#endif

namespace tnx_pt::memory {

// The bound of the test hook "native_plan_bytes", or -1 when it is unset.
using tnx_traj::host_memory::plan_bound;
// The bound of the test hook "native_device_bytes", or -1 when it is unset.
inline int64_t device_bound() {
    const char* configured = tenex_hooks::get("native_device_bytes");
    if (configured == nullptr || configured[0] == '\0') return -1;
    return std::max<int64_t>(0, static_cast<int64_t>(std::atoll(configured)));
}
// The bytes of host memory available now (MemAvailable or the room of a cgroup limit), or -1 when unknown.
using tnx_traj::host_memory::available_host_bytes;

// The share of the room of a device that the plans count on, in units of 1/1024, as tenex/_memory_plan.py plan_share
// (the Python module sets it through set_plan_share while a stage runs again after the device ran out of memory):
// unless set, all of it (1024), or the share of the test hook "plan_share", as in the Python module.
inline std::atomic<int>* plan_shares() {
    static std::atomic<int> shares[64];
    return shares;
}
inline int starting_plan_share() {
    const char* configured = tenex_hooks::get("plan_share");
    if (configured == nullptr || configured[0] == '\0') return 1024;
    return static_cast<int>(std::max<long long>(1, std::atoll(configured)));
}
inline int plan_share(int64_t device) {
    if (device < 0 || device >= 64) return starting_plan_share();
    const int share = plan_shares()[device].load();
    return share > 0 ? share : starting_plan_share();
}
// (share 0: the share that the plans start from)
inline void set_plan_share(int64_t device, int64_t share) {
    if (device >= 0 && device < 64) plan_shares()[device].store(static_cast<int>(std::max<int64_t>(0, share)));
}

#if defined(TENEX_WITH_CUDA)
// The room of a device for the plans (RoomParts::room), the launch reserve that it leaves out (RoomParts::reserve: the
// growth of the stack that the launches of the stage may still take, kernel_stack.h) and the part of that reserve that
// the device does not hold (RoomParts::shortfall: the launches of the stage cannot take the stack of their kernels
// while it is positive, whatever the blocks of a step).
struct RoomParts {
    int64_t room;
    int64_t shortfall;
    int64_t reserve;
};

// The bytes of one allocation that this process can make on CUDA device `device` now, without the test bounds, beside
// `local` bytes that the kernel launches of the stage reserve on the device outside the PyTorch allocator
// (launch_local_bytes), with the part of that reserve that the device does not hold. That memory comes out of the free
// memory of the device, not out of the memory fraction of the process, which bounds the allocator only.
inline RoomParts unbounded_device_room_parts(c10::DeviceIndex device, int64_t local = 0) {
    const c10::cuda::CUDAGuard guard(device);
    // what a launch of a kernel that the stage launches may still add to the stack reservation (kernel_stack.h and
    // kernel_stack_stage.h), counted with `local`
    local = std::max<int64_t>(local, static_cast<int64_t>(tenex_stack::stage_kernel_stack_growth()));
    size_t free_bytes = 0, total_bytes = 0;
    C10_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    ensure_cuda_allocator();
    const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(device);
    const auto all = static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
    const int64_t reserved = stats.reserved_bytes[all].current;
    const int64_t unused = reserved - stats.allocated_bytes[all].current;
    // The free parts of segments that also hold tensors take no block larger than themselves.
    const int64_t split = unused > 0 ? stats.inactive_split_bytes[all].current : 0;
    const int64_t releasable = std::max<int64_t>(0, unused - split);
    // The allocator rounds a large block up to whole granules of 2 MiB, and the device takes a new segment in
    // pages of that size: the free memory counts in whole granules, less one for the rounding of the block, or less
    // what the driver keeps beside another context when that is more (the page rule, kernel_stack.h)
    constexpr int64_t granule = int64_t{2} << 20;
    const int64_t fresh = static_cast<int64_t>(tenex_code::page_rule_free(static_cast<uint64_t>(free_bytes)));
    // The device holds the local memory of the launches beside the blocks.
    const int64_t shortfall = std::max<int64_t>(0, std::max<int64_t>(0, local) - (fresh + releasable));
    int64_t room = std::max<int64_t>(0, fresh + releasable - std::max<int64_t>(0, local));
    const double fraction = c10::cuda::CUDACachingAllocator::getMemoryFraction(device);
    if (fraction < 1.0) {
        // The allocator refuses a segment that takes its reserved bytes beyond the fraction of the device.
        const int64_t bound =
            std::max<int64_t>(0, static_cast<int64_t>(fraction * static_cast<double>(total_bytes)) - reserved);
        room = std::min<int64_t>(room, bound / granule * granule + releasable);
    }
    // the share of the room that the plans count on (plan_share)
    const int share = plan_share(device);
    return {share == 1024 ? room : room / 1024 * share + room % 1024 * share / 1024, shortfall,
            std::max<int64_t>(0, local)};
}

// The room of unbounded_device_room_parts.
inline int64_t unbounded_device_room(c10::DeviceIndex device, int64_t local = 0) {
    return unbounded_device_room_parts(device, local).room;
}

// The room of a plan (bounded by the hook native_plan_bytes, which bounds the allocations of the plan as a memory
// fraction does), beside `local` bytes of launches as in unbounded_device_room.
inline int64_t device_room(c10::DeviceIndex device, int64_t local = 0) {
    const int64_t room = unbounded_device_room(device, local);
    const int64_t limit = plan_bound();
    return limit >= 0 ? std::min<int64_t>(room, limit) : room;
}

// The memory of the segments of the PyTorch allocator of this process that hold tensors on a device (their tensors and
// their free parts) when the running call of the calling thread began (begin_call_memory, from the Python entry of
// the call before its first copy to the device), so that a refusal in the middle of the call states the memory that
// the call holds with its unit (call_held_bytes: the growth of that memory since then, and the growth of the stack
// reservation of the device since then; not the segments that hold no tensor, which the room of the unit counts, nor
// the memory of other processes; 0 when no call began on that device). With it the room that a refusal states is that
// of the device: its free memory by the page rule, the segments without a tensor and what the call holds. (The code of
// the kernels that the call loaded is stated by every refusal itself: memory_refusal.h.)
// The stack: before a launch of the call grows the stack limit, the growth that its launches may still take is the
// launch reserve of each plan (stage_kernel_stack_growth, which also clears the pending stack of the first uses of the
// call: kernel_code.h); once the launches grew the limit that reserve is 0 and the growth is held by the call, outside
// the allocator. A refusal states it in one of the two places, never both: for 70,000 cells and 20 lineages a first
// call at 49 pages was refused by the check of the cluster codes with a need of 190,840,832 bytes (155,189,248 of them
// for the stack), and at 92 pages, past that check, by the curve stage with 115,343,360 bytes, the stack left out.
// end_call_memory ends it.
struct CallMemory {
    int64_t device = -1;
    int64_t first_held = 0;
    size_t first_stack_limit = 0;   // (the stack limit of the device when the call began, cudaLimitStackSize)
};
inline CallMemory& call_memory() {
    thread_local CallMemory state;
    return state;
}
inline int64_t held_now(c10::DeviceIndex device) {
    ensure_cuda_allocator();
    const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(device);
    const auto all = static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
    return stats.allocated_bytes[all].current + stats.inactive_split_bytes[all].current;
}
// The stack limit of `device` (cudaLimitStackSize; 0 when it cannot be read).
inline size_t device_stack_limit(c10::DeviceIndex device) {
    const c10::cuda::CUDAGuard guard(device);
    size_t limit = 0;
    if (cudaDeviceGetLimit(&limit, cudaLimitStackSize) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return limit;
}
// The growth of the stack reservation of `device` from the limit `from` to the limit now, by the rounding of the
// launch reserve (tenex_stack::stack_growth_bytes: the limit difference for every thread that can be resident, in
// whole pages of 2 MiB and two pages more), so that the stack a refusal states as held is never less than the reserve
// that an earlier refusal of the call stated for it; 0 when the limit did not grow.
inline int64_t stack_growth_since(c10::DeviceIndex device, size_t from) {
    const size_t now = device_stack_limit(device);
    if (now <= from) return 0;
    int multiprocessors = 0, threads = 0;
    if (cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&threads, cudaDevAttrMaxThreadsPerMultiProcessor, device) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    constexpr int64_t page = int64_t{2} << 20;
    const int64_t growth = static_cast<int64_t>(now - from) * multiprocessors * threads;
    return (growth + page - 1) / page * page + 2 * page;
}
inline void begin_call_memory(c10::DeviceIndex device) {
    call_memory() = CallMemory{device, held_now(device), device_stack_limit(device)};
    tenex_code::attempt_call_code();    // (the code that the call loads: kernel_code.h)
}
inline void end_call_memory() { call_memory() = CallMemory{}; }
inline int64_t call_held_bytes(c10::DeviceIndex device) {
    const CallMemory state = call_memory();
    // (an emulated device, the hook native_device_bytes, is the whole room of the call: nothing beside it is held)
    if (state.device < 0 || state.device != device || device_bound() >= 0) return 0;
    const int64_t stack = stack_growth_since(device, state.first_stack_limit);
    // (the stack that the launches of the call took is no longer pending: the first uses of the call stated it until
    // then, kernel_code.h; stage_kernel_stack_growth clears it as well once it counts the stack of the stage)
    if (stack > 0) tenex_code::clear_pending(tenex_code::kPendingStack, static_cast<int>(device));
    return std::max<int64_t>(0, held_now(device) - state.first_held) + stack;
}

// The room that decides whether a unit that does not split can run (bounded by the hook native_device_bytes), with the
// part of the launch reserve that the device does not hold.
inline RoomParts device_capacity_parts(c10::DeviceIndex device) {
    RoomParts parts = unbounded_device_room_parts(device);
    const int64_t limit = device_bound();
    if (limit >= 0) parts.room = std::min<int64_t>(parts.room, limit);
    return parts;
}

// The room of device_capacity_parts.
inline int64_t device_capacity(c10::DeviceIndex device) { return device_capacity_parts(device).room; }

// The free blocks inside the segments of the PyTorch allocator on `device` that also hold tensors (device_room leaves
// them out: they are not released to a new segment), by pool, of the current stream (the allocator gives a block the
// free blocks of its stream only, as tenex/_memory_plan.py held_free_blocks reads them); a later block that fits takes
// one of them.
inline void free_split_blocks(c10::DeviceIndex device, std::vector<int64_t>* small_free,
                              std::vector<int64_t>* large_free) {
    ensure_cuda_allocator();
    const auto info = c10::cuda::CUDACachingAllocator::snapshot({0, 0}, false);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device).stream();
    for (const auto& segment : info.segments) {
        if (segment.device != device || segment.stream != stream) continue;
        bool holds = false;
        for (const auto& block : segment.blocks) holds = holds || block.allocated;
        if (!holds) continue;
        for (const auto& block : segment.blocks)
            if (!block.allocated && !block.active)
                (segment.is_large ? large_free : small_free)->push_back(static_cast<int64_t>(block.size));
    }
}

// The local memory that a launch of `kernel` may still reserve on `device` outside the PyTorch allocator: the
// growth of the stack reservation when its frame exceeds the stack limit (kernel_stack.h; 0 once the limit holds
// it). A plan of the buffers of a launch leaves it free on the device (device_room with `local`).
inline int64_t launch_local_bytes(const void* kernel, c10::DeviceIndex device) {
    const c10::cuda::CUDAGuard guard(device);
    cudaFuncAttributes attributes{};
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));
    return static_cast<int64_t>(tenex_stack::stack_growth_bytes(attributes.localSizeBytes));
}
#endif

// The rules of the PyTorch caching allocator for a block, with the settings that change where it puts one
// (PYTORCH_CUDA_ALLOC_CONF, else PYTORCH_ALLOC_CONF, as c10::CachingAllocator::AcceleratorAllocatorConfig holds them; the
// model of tenex/_memory_plan.py _allocator_settings): roundup_power2_divisions rounds a request, max_split_size_mb keeps
// a request below it out of the blocks of at least it, and a request of at least it takes a block below the request and
// max_non_split_rounding_mb only, whole; large_segment_size_mb is the segment of a request below 10 MiB (and the page
// of an expandable segment, which keeps every rest of 512 bytes or more). Under backend:cudaMallocAsync the allocator has
// no segments to model: tenex_memory::UnsupportedAllocatorSettings.
struct AllocatorRules {
    int64_t max_split = std::numeric_limits<int64_t>::max();
    int64_t non_split_rounding = int64_t{20} << 20;
    int64_t large_segment = int64_t{20} << 20;
    bool expandable = false;

    // the block of a request (round_size of the allocator): whole units of 512 bytes, or the next division of its
    // power-of-two interval
    static int64_t request(int64_t size) {
        constexpr int64_t unit = 512;
        if (size < unit) return unit;
#if defined(TNX_HAS_ALLOCATOR_CONFIG)
        const size_t divisions =
            c10::CachingAllocator::AcceleratorAllocatorConfig::roundup_power2_divisions(static_cast<size_t>(size));
#else
        // PyTorch 2.2 CPU builds have no configurable CUDA allocation policy.
        constexpr size_t divisions = 0;
#endif
        const uint64_t value = static_cast<uint64_t>(size);
        if (divisions > 1 && value > static_cast<uint64_t>(unit) * divisions && (value & (value - 1)) != 0) {
            uint64_t floor = 1;
            while (floor <= value / 2) floor <<= 1;
            int shift = 0;
            for (size_t d = divisions; d > 1; d >>= 1) ++shift;
            const uint64_t step = floor >> shift;
            if (step == 0) return static_cast<int64_t>(floor << 1);
            const uint64_t low = value & ~(step - 1);
            return static_cast<int64_t>(low == value ? value : low + step);
        }
        return (size + unit - 1) / unit * unit;
    }
    // the segment that a request of `size` bytes of the large pool makes when no free block takes it
    int64_t new_segment(int64_t size) const {
        constexpr int64_t mib = int64_t{1} << 20;
        if (expandable) return (size + large_segment - 1) / large_segment * large_segment;
        return size < 10 * mib ? large_segment : (size + 2 * mib - 1) / (2 * mib) * (2 * mib);
    }
    // whether a free block of `block` bytes of the large pool takes a request of `size` bytes
    bool takes(int64_t block, int64_t size) const {
        if (max_split == std::numeric_limits<int64_t>::max()) return true;
        if (size < max_split) return block < max_split;
        return block < size + non_split_rounding;
    }
    // whether the rest of a block that a request of `size` bytes took stays a free block of its own
    bool keeps_rest(int64_t rest, bool small, int64_t size) const {
        constexpr int64_t mib = int64_t{1} << 20;
        if (small || expandable) return rest >= 512;
        if (size >= max_split) return false;
        return rest > mib;
    }
};

inline AllocatorRules allocator_rules() {
    AllocatorRules rules;
#if defined(TNX_HAS_ALLOCATOR_CONFIG)
    using Config = c10::CachingAllocator::AcceleratorAllocatorConfig;
#if defined(TENEX_WITH_CUDA)
    if (c10::cuda::CUDACachingAllocator::name() != "native")
        throw tenex_memory::UnsupportedAllocatorSettings(
            "the PyTorch allocator runs with the backend " + c10::cuda::CUDACachingAllocator::name() +
            ": the memory plans of tenex model the segments of its native caching allocator only (unset "
            "backend:cudaMallocAsync)");
#endif
    // (the setting itself: CUDAAllocatorConfig::expandable_segments() is inline and reads a macro of the build of
    // PyTorch, PYTORCH_C10_DRIVER_API_SUPPORTED, which an extension is not built with, so it would read false)
    rules.expandable = Config::use_expandable_segments();
    const size_t max_split = Config::max_split_size();
    if (max_split < static_cast<size_t>(std::numeric_limits<int64_t>::max()))
        rules.max_split = static_cast<int64_t>(max_split);
    rules.non_split_rounding = static_cast<int64_t>(Config::max_non_split_rounding_size());
    rules.large_segment = static_cast<int64_t>(Config::large_segment_size());
#endif
    return rules;
}

#undef TNX_HAS_ALLOCATOR_CONFIG

// The bytes of the new segments of the PyTorch caching allocator that blocks of the given sizes (made in the order
// given and held at one time) take beside the free blocks `small_free` (of its small pool) and `large_free` (of its
// large pool) inside segments that also hold tensors: a block (its request rounded, AllocatorRules) takes the smallest
// free block of its pool that holds it (a block of at most 1 MiB is of the small pool), keeping the rest free when the
// allocator splits it (512 bytes or more in the small pool, more than 1 MiB in the large pool), else a new segment:
// 2 MiB for a small block, the large segment (20 MiB) for a block below 10 MiB, else its size rounded up to 2 MiB,
// whose rest is free in the same way (AllocatorRules: the settings of the allocator).
inline int64_t new_segment_bytes(const std::vector<int64_t>& sizes, std::vector<int64_t> small_free,
                                 std::vector<int64_t> large_free) {
    constexpr int64_t mib = int64_t{1} << 20;
    const AllocatorRules rules = allocator_rules();
    int64_t total = 0;
    int64_t tails[2] = {0, 0};   // (the free tails of the expandable segments of the two pools, expandable_segments)
    for (int64_t size : sizes) {
        if (size <= 0) continue;
        size = AllocatorRules::request(size);
        const bool small = size <= mib;
        std::vector<int64_t>& free = small ? small_free : large_free;
        int64_t best = -1;
        for (std::size_t i = 0; i < free.size(); ++i)
            if (free[i] >= size && (small || rules.takes(free[i], size)) &&
                (best < 0 || free[i] < free[static_cast<std::size_t>(best)]))
                best = static_cast<int64_t>(i);
        if (rules.expandable) {
            // (one segment of each pool that grows by pages: its free tail takes a request that fits it as a free block
            // does, and a request that no free block holds takes the tail and the pages that it lacks)
            int64_t& tail = tails[small ? 0 : 1];
            if (tail >= size && (best < 0 || tail < free[static_cast<std::size_t>(best)])) {
                tail -= size;
                continue;
            }
            if (best < 0) {
                const int64_t page = small ? 2 * mib : rules.large_segment;
                const int64_t grow = (size - tail + page - 1) / page * page;
                total += grow;
                tail += grow - size;
                continue;
            }
        }
        if (best >= 0) {
            const int64_t rest = free[static_cast<std::size_t>(best)] - size;
            if (rules.keeps_rest(rest, small, size)) free[static_cast<std::size_t>(best)] = rest;
            else free.erase(free.begin() + best);
            continue;
        }
        const int64_t segment = small ? 2 * mib : rules.new_segment(size);
        total += segment;
        if (rules.keeps_rest(segment - size, small, size)) free.push_back(segment - size);
    }
    return total;
}

// The device memory that the PyTorch allocator takes for blocks of `sizes` bytes made in the order given and held at
// one time when it has no cached room for them (new_segment_bytes beside no free block, the rule of the allocator as
// tenex/_memory_plan.py reserved_bytes counts it). A stage that holds back allocations still to come counts them with
// it.
inline int64_t allocator_bytes(std::initializer_list<int64_t> sizes) {
    return new_segment_bytes(std::vector<int64_t>(sizes), {}, {});
}

// The bytes of the segments of the PyTorch caching allocator that blocks of the given sizes held at one time take
// (new_segment_bytes beside no free block).
inline int64_t shared_segment_bytes(const std::vector<int64_t>& sizes) { return new_segment_bytes(sizes, {}, {}); }

// Items of a step that holds `blocks` blocks of `item_bytes` bytes for each item: every one of `count` when their
// segments (shared_segment_bytes) fit in `room`, else as many as fit, at least one. When not even one item fits in
// new segments (a room below a segment of the small pool), the allocator can serve the step only from free parts of
// its segments: the items that the bytes of the room hold.
inline int64_t segment_items(int64_t count, int64_t item_bytes, int64_t blocks, int64_t room) {
    auto need = [&](int64_t items) {
        return shared_segment_bytes(std::vector<int64_t>(static_cast<std::size_t>(std::max<int64_t>(1, blocks)),
                                                         items * item_bytes));
    };
    count = std::max<int64_t>(1, count);
    if (need(count) <= room) return count;
    if (need(1) > room)
        return std::max<int64_t>(1, std::min<int64_t>(count, std::max<int64_t>(0, room) /
                                                           std::max<int64_t>(1, item_bytes * std::max<int64_t>(1, blocks))));
    int64_t low = 1, high = count;
    while (low < high) {
        const int64_t middle = low + (high - low + 1) / 2;
        if (need(middle) <= room) low = middle;
        else high = middle - 1;
    }
    return low;
}

// Items of a step that holds, at one time, one block of items x per_item[b] bytes for each b: every one of `count`
// when the segments of these blocks (shared_segment_bytes) fit in `room`, else as many as fit, at least one and at
// most `limit` (a bound of correctness, such as the grid size of a launch). Each block is rounded up to its segment of
// the PyTorch allocator, so a plan of several blocks cannot count their bytes as one sum. When not even one item fits
// in new segments, the items that the bytes of the room hold (at least one), as segment_items above.
inline int64_t segment_items(int64_t count, const std::vector<int64_t>& per_item, int64_t room,
                             int64_t limit = std::numeric_limits<int64_t>::max()) {
    auto need = [&](int64_t items) {
        std::vector<int64_t> sizes;
        for (const int64_t bytes : per_item) sizes.push_back(items * bytes);
        return shared_segment_bytes(sizes);
    };
    int64_t item_sum = 0;
    for (const int64_t bytes : per_item) item_sum += bytes;
    count = std::max<int64_t>(1, std::min(count, std::max<int64_t>(1, limit)));
    if (need(count) <= room) return count;
    if (need(1) > room)
        return std::max<int64_t>(1, std::min<int64_t>(count, std::max<int64_t>(0, room) / std::max<int64_t>(1, item_sum)));
    int64_t low = 1, high = count;
    while (low < high) {
        const int64_t middle = low + (high - low + 1) / 2;
        if (need(middle) <= room) low = middle;
        else high = middle - 1;
    }
    return low;
}

// Items of `item_bytes` each that a buffer of a stage holds: every one of `count` when they fit in `room` bytes after
// the `held` bytes that the stage still allocates beside the buffer, else as many as fit, at least `minimum` (one
// indivisible item) and at most `limit` (a bound of correctness, such as the grid size of a launch).
inline int64_t planned_items(int64_t count, int64_t item_bytes, int64_t room, int64_t held = 0,
                             int64_t limit = std::numeric_limits<int64_t>::max(), int64_t minimum = 1) {
    const int64_t left = std::max<int64_t>(0, room - held);
    const int64_t fit = left / std::max<int64_t>(1, item_bytes);
    return std::max<int64_t>(std::min<int64_t>(minimum, count), std::min<int64_t>({count, limit, fit}));
}

#if defined(TENEX_WITH_CUDA)
// The free blocks of the PyTorch allocator on `device`, by pool: the free parts of segments that also hold tensors,
// and the segments that hold no tensor (whole), which the allocator releases when an allocation finds no room. A block
// takes the free blocks of its stream only: the free parts of the segments of other streams do not count, and their
// segments that hold no tensor count only when the allocator releases them (other_whole). The blocks carry no order
// among blocks of one size: the allocator orders them by the age of their Block object, which the snapshot does not
// give (blocks_fit).
struct CachedBlocks {
    std::vector<int64_t> small_free, large_free;
    std::vector<int64_t> small_whole, large_whole;
    std::vector<int64_t> other_whole;
};

inline CachedBlocks cached_blocks(c10::DeviceIndex device) {
    CachedBlocks cache;
    // (a test bound, the hook native_device_bytes or the hook native_plan_bytes, emulates a device that holds none of the
    // segments of this process, as plan_free_blocks: their free parts and whole segments are not counted, the room
    // being the bound)
    if (device_bound() >= 0 || plan_bound() >= 0) return cache;
    ensure_cuda_allocator();
    const auto info = c10::cuda::CUDACachingAllocator::snapshot({0, 0}, false);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device).stream();
    for (const auto& segment : info.segments) {
        if (segment.device != device) continue;
        bool holds = false;
        for (const auto& block : segment.blocks) holds = holds || block.allocated || block.active;
        if (segment.stream != stream) {
            if (!holds) cache.other_whole.push_back(static_cast<int64_t>(segment.total_size));
            continue;
        }
        if (!holds) {
            (segment.is_large ? cache.large_whole : cache.small_whole)
                .push_back(static_cast<int64_t>(segment.total_size));
            continue;
        }
        for (const auto& block : segment.blocks)
            if (!block.allocated && !block.active)
                (segment.is_large ? cache.large_free : cache.small_free).push_back(static_cast<int64_t>(block.size));
    }
    return cache;
}

// Whether blocks of `sizes` bytes, made in this order and held at one time, fit as the PyTorch allocator places them
// beside the cached blocks `cache`, with `fresh` bytes of new segments available: a block (512-byte units; a block of
// at most 1 MiB is of the small pool) takes the smallest free block of its pool that holds it, a free part of a
// segment or a segment that holds no tensor (which then holds one; of a segment and a free part of one size, the plan
// takes the segment), keeping the rest free when the allocator splits it (512 bytes or more in the small pool, more
// than 1 MiB in the large pool); else a new segment out of the fresh bytes (2 MiB for a small block, 20 MiB for a
// block below 10 MiB, else its size in whole 2 MiB pages), whose rest is free the same way. When the fresh bytes do not hold that segment, the allocator releases the segments that still
// hold no tensor and tries again; a segment that one of the blocks took is no longer released. The rounding, the
// segments, the blocks that a request takes and the rests follow the settings of the allocator (AllocatorRules).
inline bool blocks_fit(const std::vector<int64_t>& sizes, const CachedBlocks& cache, int64_t fresh) {
    constexpr int64_t mib = int64_t{1} << 20;
    const AllocatorRules rules = allocator_rules();
    std::vector<int64_t> other_whole = cache.other_whole;
    struct Free {
        int64_t size;
        bool whole;
    };
    std::vector<Free> pools[2];
    for (const int64_t size : cache.small_free) pools[0].push_back({size, false});
    for (const int64_t size : cache.small_whole) pools[0].push_back({size, true});
    for (const int64_t size : cache.large_free) pools[1].push_back({size, false});
    for (const int64_t size : cache.large_whole) pools[1].push_back({size, true});
    // (the free tails that the expandable segments grow from in this plan, as new_segment_bytes counts them; the tail
    // of a segment cached before it is a free block of the cache, which does not grow)
    int64_t tails[2] = {0, 0};
    for (int64_t size : sizes) {
        if (size <= 0) continue;
        size = AllocatorRules::request(size);
        const bool small = size <= mib;
        std::vector<Free>& free = pools[small ? 0 : 1];
        // (PyTorch 2.12.1 takes, among free blocks of one size, the one whose Block object is the oldest:
        // BlockComparatorRegistrationCounter of c10/cuda/CUDACachingAllocator.cpp, and the rest of a split keeps the
        // older Block. The snapshot gives no such age, so of a segment without a tensor and a free part of a held
        // segment of one size the plan takes the segment, which then holds a tensor and is not released: that never
        // counts less than the allocator needs.)
        std::size_t best = free.size();
        for (std::size_t i = 0; i < free.size(); ++i)
            if (free[i].size >= size && (small || rules.takes(free[i].size, size)) &&
                (best == free.size() || free[i].size < free[best].size ||
                 (free[i].size == free[best].size && free[i].whole && !free[best].whole)))
                best = i;
        int64_t grow = -1;
        if (rules.expandable) {
            int64_t& tail = tails[small ? 0 : 1];
            if (tail >= size && (best == free.size() || tail < free[best].size)) {
                tail -= size;
                continue;
            }
            if (best == free.size()) {
                const int64_t page = small ? 2 * mib : rules.large_segment;
                grow = (size - tail + page - 1) / page * page;
            }
        }
        if (best < free.size()) {
            const int64_t rest = free[best].size - size;
            if (rules.keeps_rest(rest, small, size)) free[best] = {rest, false};
            else free.erase(free.begin() + static_cast<std::ptrdiff_t>(best));
            continue;
        }
        const int64_t segment = grow >= 0 ? grow : (small ? 2 * mib : rules.new_segment(size));
        if (segment > fresh) {
            for (auto& pool : pools) {
                for (const Free& block : pool)
                    if (block.whole) fresh += block.size;
                pool.erase(std::remove_if(pool.begin(), pool.end(), [](const Free& block) { return block.whole; }),
                           pool.end());
            }
            // (the segments of other streams that hold no tensor are released as well)
            for (const int64_t size : other_whole) fresh += size;
            other_whole.clear();
            if (segment > fresh) return false;
        }
        fresh -= segment;
        if (grow >= 0) {
            tails[small ? 0 : 1] += grow - size;
            continue;
        }
        if (rules.keeps_rest(segment - size, small, size)) free.push_back({segment - size, false});
    }
    return true;
}

// The device memory that blocks of `sizes` bytes, made in this order and held at one time, take now on `device`, in
// the terms of device_capacity (the fresh bytes of new segments and the cached segments that hold no tensor): the
// least fresh bytes, in whole 2 MiB pages, with which they fit as the allocator places them (blocks_fit) and the
// bytes of the cached segments that hold no tensor. A plan of these blocks fits when this need is at most the room.
inline int64_t blocks_need(const std::vector<int64_t>& sizes, c10::DeviceIndex device) {
    constexpr int64_t page = int64_t{2} << 20;
    const CachedBlocks cache = cached_blocks(device);
    int64_t whole = 0;
    for (const int64_t size : cache.small_whole) whole += size;
    for (const int64_t size : cache.large_whole) whole += size;
    for (const int64_t size : cache.other_whole) whole += size;
    // (every block in its own new segment fits: an upper bound of the fresh bytes)
    int64_t high = 0;
    for (const int64_t size : sizes)
        if (size > 0) high += new_segment_bytes({size}, {}, {});
    high = (high + page - 1) / page;
    int64_t low = 0;
    while (low < high) {
        const int64_t middle = low + (high - low) / 2;
        if (blocks_fit(sizes, cache, middle * page)) high = middle;
        else low = middle + 1;
    }
    return low * page + whole;
}

// The free blocks inside the segments of the PyTorch allocator on `device` that also hold tensors (free_split_blocks),
// which the blocks of a plan take beside its room, or none when a test bound (the hook native_device_bytes or
// the hook native_plan_bytes) emulates a device that does not hold the segments of this process.
inline void plan_free_blocks(c10::DeviceIndex device, std::vector<int64_t>* small_free,
                             std::vector<int64_t>* large_free) {
    if (device_bound() < 0 && plan_bound() < 0) free_split_blocks(device, small_free, large_free);
}

// Items of a step that holds, at one time, the blocks `blocks_of(items)` (bytes, in the order made): every one of
// `count` when the new segments that these blocks take beside the free blocks of the segments that hold tensors
// (plan_free_blocks, new_segment_bytes) fit in `room`, else as many as fit. When not even one item fits that way, the
// items that the bytes of the room hold at `item_bytes` each (at least one), as segment_items.
template <typename BlocksOf>
inline int64_t placed_items(int64_t count, const BlocksOf& blocks_of, int64_t room, c10::DeviceIndex device,
                            int64_t item_bytes) {
    std::vector<int64_t> small_free, large_free;
    plan_free_blocks(device, &small_free, &large_free);
    const auto need = [&](int64_t items) { return new_segment_bytes(blocks_of(items), small_free, large_free); };
    count = std::max<int64_t>(1, count);
    if (need(count) <= room) return count;
    if (need(1) > room)
        return std::max<int64_t>(1, std::min<int64_t>(count, std::max<int64_t>(0, room) / std::max<int64_t>(1, item_bytes)));
    int64_t low = 1, high = count;
    while (low < high) {
        const int64_t middle = low + (high - low + 1) / 2;
        if (need(middle) <= room) low = middle;
        else high = middle - 1;
    }
    return low;
}

// Whether `need` bytes (beside the part of the launch reserve that the device does not hold) fit the capacity of the
// device, read again after a release of the cached segments when they do not: the allocator caches segments that hold
// no tensor, which a plan counts as releasable room, but the stack of a launch takes free memory only, and a block that
// a plan places in such a segment takes the whole segment. So, as the native plans do when the free memory cannot hold
// a launch (free_device_bytes_for), a unit that does not fit is refused only after the cache of its device, when it
// holds segments without a tensor, is released (release_cache_for); a unit that fits releases nothing.
struct CapacityCheck {
    bool fits;
    int64_t need;       // the need of the unit with the part of the launch reserve that the device does not hold
    RoomParts parts;
};

template <typename NeedOf>
inline CapacityCheck check_capacity(const NeedOf& need_of, c10::DeviceIndex device) {
    RoomParts parts = device_capacity_parts(device);
    int64_t need = need_of() + parts.shortfall;
    // (a unit that does not fit the room with the cache, which its need counts in the whole segments that its blocks
    // would take, releases it when the device holds segments without a tensor: release_cache_for)
    if (need > parts.room && release_cache_for(device, need - parts.room)) {
        parts = device_capacity_parts(device);
        need = need_of() + parts.shortfall;
    }
    return {need <= parts.room, need, parts};
}

// The refusal of a unit that does not fit (check_capacity), in the one wording (tenex_memory::refusal): with a launch
// reserve, the stated need holds the whole reserve and the stated memory is the memory before it, so that both figures
// are true: "<what> needs N bytes of device memory (R of them for the stack of its kernels)<detail>, and M bytes are
// available on GPU d". In a call that began its call memory (begin_call_memory) both figures also hold the memory that
// the call holds since then, " (H of them held by the call)", as the refusals of the native pipeline state it, so that
// the stated need is that of the call and not of its unit alone.
inline tenex_memory::DeviceRefusal capacity_refusal(const std::string& what, const CapacityCheck& check,
                                                    c10::DeviceIndex device, const std::string& detail = "",
                                                    const std::string& advice = "") {
    const int64_t reserve = check.parts.reserve;
    const int64_t held = call_held_bytes(device);
    const std::string held_text =
        held > 0 ? " (" + tenex_memory::grouped(static_cast<uint64_t>(held)) + " of them held by the call)" : "";
    if (reserve <= 0) {
        return tenex_memory::DeviceRefusal(tenex_memory::refusal(what, static_cast<uint64_t>(check.need + held),
                                                                 check.parts.room + held, static_cast<int>(device),
                                                                 held_text + detail) +
                                           advice);
    }
    // (the part of the reserve that the room had left out, added to both)
    const int64_t covered = reserve - check.parts.shortfall;
    return tenex_memory::DeviceRefusal(
        tenex_memory::refusal(what, static_cast<uint64_t>(check.need + covered + held),
                              check.parts.room + covered + held, static_cast<int>(device),
                              " (" + tenex_memory::grouped(static_cast<uint64_t>(reserve)) +
                                  " of them for the stack of its kernels)" + held_text + detail) +
        advice);
}

// A unit of `need` bytes that does not split, refused (capacity_refusal) before it allocates when it does not fit the
// device (check_capacity).
inline void require_bytes_room(const std::string& what, int64_t need, c10::DeviceIndex device,
                               const std::string& detail = "", const std::string& advice = "") {
    const CapacityCheck check = check_capacity([&] { return need; }, device);
    if (!check.fits) throw capacity_refusal(what, check, device, detail, advice);
}

// A step of a stage that does not split: its blocks of `sizes` bytes (made in this order and held at one time) are
// refused before the step allocates any of them when their need (blocks_need, with the part of the launch reserve
// that the device does not hold) exceeds the room of the device for such a unit (device_capacity) also after a
// release of the cache (check_capacity), with the typed refusal (tenex_memory::DeviceRefusal, MemoryRefusalError in
// Python), so that the device never runs out of memory in the step.
inline void require_blocks_room(const std::string& what, const std::vector<int64_t>& sizes, c10::DeviceIndex device,
                                const std::string& detail = "", const std::string& advice = "") {
    const CapacityCheck check = check_capacity([&] { return blocks_need(sizes, device); }, device);
    if (!check.fits) throw capacity_refusal(what, check, device, detail, advice);
}
#endif

// The device bytes that cudaMalloc takes for allocations of `sizes` bytes made in this order (outside the PyTorch
// allocator) in a context that holds no page yet: an allocation of at most 2 MiB takes whole 512-byte units in the page
// of such allocations with the least room that holds it, else a new page of 2 MiB; a larger one takes whole pages of
// its own (the rule of the native plans, native_pipeline_cuda.cu allocated_bytes, measured on the RTX PRO 6000, the
// RTX A5000 and the RTX 2080 Ti: tests/test_allocation_bytes.py).
inline int64_t cuda_malloc_bytes(const std::vector<int64_t>& sizes) {
    constexpr int64_t page = int64_t{2} << 20, unit = 512;
    int64_t large = 0;
    std::vector<int64_t> rooms;
    for (const int64_t size : sizes) {
        if (size <= 0) continue;
        if (size > page) {
            large += (size + page - 1) / page * page;
            continue;
        }
        const int64_t units = (size + unit - 1) / unit * unit;
        auto best = rooms.end();
        for (auto each = rooms.begin(); each != rooms.end(); ++each)
            if (*each >= units && (best == rooms.end() || *each < *best)) best = each;
        if (best != rooms.end()) *best -= units;
        else rooms.push_back(page - units);
    }
    return large + static_cast<int64_t>(rooms.size()) * page;
}

// The device blocks of ATen operations, as the PyTorch allocator records them on the PyTorch of the build (its memory
// history, for 1e3 to 1e8 entries). A reduction to one value of `value_bytes` takes the value, a staging block of at
// most 8 KiB (6,104 bytes at 1e8 entries) and a count of 4 bytes.
inline void append_reduction_blocks(std::vector<int64_t>& blocks, int64_t value_bytes) {
    blocks.insert(blocks.end(), {value_bytes, 8192, 4});
}
// torch::nonzero of `flags` flags with at most `positions` set: a count of 4 bytes, a reduction temporary of at most
// 23,040 bytes (23,039 from 6e4 flags on), 8 bytes for each position and a selection temporary of at most
// flags / 256 + 1,024 bytes (1,023 bytes at 6e4 flags, 228,095 at 1e8).
inline void append_nonzero_blocks(std::vector<int64_t>& blocks, int64_t flags, int64_t positions) {
    blocks.insert(blocks.end(), {4, 23040, 8 * positions, flags / 256 + 1024});
}

}  // namespace tnx_pt::memory
