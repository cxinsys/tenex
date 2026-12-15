#pragma once

// The kernels that a stage launches, for the launch reserve of its memory plans (kernel_stack.h).
//
// A kernel whose stack frame exceeds the stack limit of the device raises the limit when it launches, and the driver
// then reserves the larger stack for every thread that can be resident. A plan that reads the free memory before such
// a launch counts that growth (stage_kernel_stack_growth). The plans count the kernels of the registered modules,
// except the kernels of a group (TENEX_KERNEL_STACK_GROUP), which only the plans of a stage that launches them count:
//   - an entry point of an extension opens a stage that launches no group (StageEntry);
//   - an entry point or a function that launches the kernels of a group declares them (StageKernels) before its
//     plans read the reserve;
//   - a declaration inside a stage whose plans have already read the reserve without that group (a declaration that
//     came too late: the earlier plans left out the growth of the launch) adds the group for the later plans and is
//     counted (StageState::late, for the tests), never raised;
//   - a plan outside any stage (on a thread that no entry point opened) counts every group;
//   - the stack limit belongs to the device, so a plan on a device also counts the groups of the stages of every
//     thread of every extension of the process that have read the reserve on that device and not yet ended: their
//     launches raise the limit of that device too. Those stages count their groups in one registry of the process
//     (StageRegistry), with the stack frame of each group on each device, which the extension that holds the kernels
//     of the group writes there (kernel_stack.h); the extensions share it through Python when they load
//     (kernel_stack_bindings.h join_stage_registry). Of two stages that read the reserve on one device at once, at
//     least one counts the groups of the other, and that one leaves the growth of both out of its plans;
//   - a worker of a pool that a thread inside a stage starts (tenex_threads::start, thread_group.h) runs in a stage of
//     the same groups for as long as it runs, so that its plans count those groups and its device counts them for the
//     stages of the other threads (an extension without stage state starts its workers as they are);
//   - every launch of a kernel of a group notes its group (note_launch, before the launch): a launch whose group the
//     stage of the launching thread did not declare is counted (StageReport::undeclared, for the tests), never raised;
//   - a child of fork() has only the thread that forked: its registry holds the stages of that thread alone (none when
//     it was outside a stage), and the counts of each extension (the threads inside a stage, the late declarations
//     and the undeclared launches) are those of that thread (stage_fork_child, a pthread_atfork handler of each
//     extension).
// The state of the stages of a thread lives in one function of each extension (stage_state, defined where the
// extension defines TENEX_KERNEL_STACK_STAGE_DEFINE), and a stage enters and leaves it through out-of-line functions,
// so that every translation unit and every cleanup of an exception reads and writes the same state. The counts of the
// stages of every thread of the extension (stage_counters) live there too.
// No header of CUDA or of the tensor library is included: the host builds take the same entry points.
#include <algorithm>
#include <atomic>
#include <cstdint>
#if !defined(_WIN32)
#include <pthread.h>
#include <unistd.h>
#endif

#include "thread_group.h"

#if defined(__GNUC__)
#define TENEX_KERNEL_STACK_STAGE_HIDDEN __attribute__((visibility("hidden")))
#define TENEX_KERNEL_STACK_STAGE_NOINLINE __attribute__((noinline, noipa))  // (no clone)
#else
#define TENEX_KERNEL_STACK_STAGE_HIDDEN
#define TENEX_KERNEL_STACK_STAGE_NOINLINE
#endif

namespace tenex_stack {

// The groups (bits of a mask): kernels whose stack frame exceeds the default stack limit of 1,024 bytes on some GPU,
// and the stages that launch them. The bits are those of every extension (one registry counts them for the process).
namespace groups {
constexpr unsigned kKnn = 1u << 0;               // the neighbor search (pseudotime_cuda.cu: knn_cuda)
constexpr unsigned kNumpySum = 1u << 1;          // the NumPy pairwise sum on the device (pseudotime_cuda.cu)
constexpr unsigned kCurveProjection = 1u << 2;   // the projection onto a curve (trajectory/curve/curve_projection.cu)
constexpr unsigned kSlingshotGeometry = 1u << 3; // the cluster pair distances (slingshot_geometry/geometry_cuda.cu)
constexpr unsigned kNativeKmeans = 1u << 4;      // the k-means binning (native_pipeline_cuda.cu)
// (the Gaussian TE: gaussian_te_cuda.cu, gaussian_te_multivariate.cuh, gaussian_surrogate_cuda.cu)
constexpr unsigned kGaussianLagPairs = 1u << 5;           // the pairs of source blocks of several lags
constexpr unsigned kGaussianWidePairs = 1u << 6;          // the pairs of a conditioning set above 24 values
constexpr unsigned kGaussianMultivariateScores = 1u << 7; // the scores of mGTE
constexpr unsigned kGaussianSurrogatePairs = 1u << 8;     // the pair TE of a unit of the surrogate test
constexpr unsigned kGaussianSurrogateSparse = 1u << 9;    // the moments of the sparse sources of the surrogate test
constexpr unsigned kAll = ~0u;
constexpr int kBits = 32;
}  // namespace groups

// The devices whose stages count each other's groups (the device indices below this bound, as the plan shares; a plan
// on a device above it counts the frames of every group of the registry).
constexpr int kStageDevices = 64;

// The registry of the stages of the process: for each device and group, the stages of every thread of every extension
// that count the group there (they have read the reserve on that device and have not ended), and the stack frame of the
// kernels of the group on that device (bytes; written by the extension that holds them); `process`, the process in
// which the first extension of a child of fork() dropped the stages of the threads of the parent (0 before any fork).
// Its layout is part of its name (kStageRegistryName): extensions that share it are built from this header.
struct StageRegistry {
    std::atomic<int32_t> stages[kStageDevices][groups::kBits] = {};
    std::atomic<uint32_t> frames[kStageDevices][groups::kBits] = {};
    std::atomic<int64_t> process{0};
};
constexpr const char* kStageRegistryName = "tenex_stack.StageRegistry.v2.64x32";

// The stage of the calling thread: its depth (0 outside every stage), the groups whose kernels it launches, whether
// one of its plans has read the launch reserve, the declarations of this thread that came too late, the devices on
// which a plan of the stage has read the reserve (bit d: the groups of the stage count on device d), and the launches
// of this thread whose group its stage had not declared, with those groups.
struct StageState {
    int depth = 0;
    unsigned groups = groups::kAll;
    bool reserve_read = false;
    int64_t late = 0;
    uint64_t devices = 0;
    int64_t undeclared = 0;
    unsigned undeclared_groups = 0;
};

// The stage state of the calling thread and the counts of every thread of the extension (for the tests): the threads
// inside a stage, the declarations that came too late, and the launches of a group that the stage of the launching
// thread had not declared, with those groups; and whether the extension shares the registry of the process.
struct StageReport {
    int depth = 0;
    unsigned groups = groups::kAll;
    bool reserve_read = false;
    int64_t late = 0;
    int64_t open = 0;
    int64_t late_all = 0;
    int64_t undeclared = 0;
    unsigned undeclared_groups = 0;
    bool shared_registry = false;
};

// (defined once in each extension, TENEX_KERNEL_STACK_STAGE_DEFINE)
TENEX_KERNEL_STACK_STAGE_HIDDEN StageState& stage_state();
TENEX_KERNEL_STACK_STAGE_HIDDEN void stage_enter(unsigned launched);
TENEX_KERNEL_STACK_STAGE_HIDDEN void stage_leave();
// the groups of the stage of the calling thread (every group outside a stage)
TENEX_KERNEL_STACK_STAGE_HIDDEN unsigned stage_groups();
// the largest stack frame of the groups that the stages of the process count on `device` (the largest frame of every
// group of the registry for a device outside 0 to kStageDevices - 1)
TENEX_KERNEL_STACK_STAGE_HIDDEN uint32_t stage_device_frame(int device);
// the stack frame of the kernels of group `group` (one bit) on `device`, for the stages of the other extensions
TENEX_KERNEL_STACK_STAGE_HIDDEN void publish_group_frame(int device, unsigned group, uint32_t frame);
// the groups that the stages of the process count on `device` now (for the tests; 0 for a device outside 0 to
// kStageDevices - 1)
TENEX_KERNEL_STACK_STAGE_HIDDEN unsigned stage_registry_groups(int device);
// a plan of the stage of the calling thread reads the launch reserve on `device` (-1: unknown)
TENEX_KERNEL_STACK_STAGE_HIDDEN void note_reserve_read(int device);
// the calling thread launches a kernel of `group` (before the launch)
TENEX_KERNEL_STACK_STAGE_HIDDEN void note_launch(unsigned group);
TENEX_KERNEL_STACK_STAGE_HIDDEN StageReport stage_report();
// the registry of the process for the stages of this extension (kernel_stack_bindings.h join_stage_registry; until
// then, and in a process without it, the registry of the extension alone)
TENEX_KERNEL_STACK_STAGE_HIDDEN void use_stage_registry(StageRegistry* registry);

// A stage that launches the kernels of `launched` (or, nested in a stage, the declaration that the stage launches
// them). The stage ends with the outermost scope.
class StageKernels {
public:
    explicit StageKernels(unsigned launched) { stage_enter(launched); }
    ~StageKernels() { stage_leave(); }
    StageKernels(const StageKernels&) = delete;
    StageKernels& operator=(const StageKernels&) = delete;
};

// The stage of an entry point: one that launches no group, or nothing more inside a stage.
class StageEntry : public StageKernels {
public:
    StageEntry() : StageKernels(0u) {}
};

#if defined(TENEX_KERNEL_STACK_STAGE_DEFINE)
// The counts of the stages of every thread of the extension.
struct StageCounters {
    std::atomic<int64_t> open{0};
    std::atomic<int64_t> late{0};
    std::atomic<int64_t> undeclared{0};
    std::atomic<unsigned> undeclared_groups{0};
    std::atomic<StageRegistry*> shared{nullptr};
};

TENEX_KERNEL_STACK_STAGE_HIDDEN TENEX_KERNEL_STACK_STAGE_NOINLINE StageCounters& stage_counters() {
    static StageCounters counters;
    return counters;
}

TENEX_KERNEL_STACK_STAGE_HIDDEN TENEX_KERNEL_STACK_STAGE_NOINLINE StageRegistry& stage_registry() {
    StageRegistry* shared = stage_counters().shared.load();
    if (shared != nullptr) return *shared;
    static StageRegistry alone;
    return alone;
}

TENEX_KERNEL_STACK_STAGE_HIDDEN TENEX_KERNEL_STACK_STAGE_NOINLINE void use_stage_registry(StageRegistry* registry) {
    stage_counters().shared.store(registry);
}

// Adds `delta` to the stages of `launched` on the devices of `devices`.
TENEX_KERNEL_STACK_STAGE_HIDDEN TENEX_KERNEL_STACK_STAGE_NOINLINE void count_device_groups(uint64_t devices,
                                                                                         unsigned launched,
                                                                                         int32_t delta) {
    StageRegistry& registry = stage_registry();
    for (int device = 0; device < kStageDevices; ++device) {
        if (((devices >> device) & 1u) == 0) continue;
        for (int group = 0; group < groups::kBits; ++group)
            if (((launched >> group) & 1u) != 0) registry.stages[device][group].fetch_add(delta);
    }
}

TENEX_KERNEL_STACK_STAGE_HIDDEN TENEX_KERNEL_STACK_STAGE_NOINLINE StageState& stage_state() {
    thread_local StageState state;
    return state;
}

TENEX_KERNEL_STACK_STAGE_HIDDEN TENEX_KERNEL_STACK_STAGE_NOINLINE void stage_enter(unsigned launched) {
    StageState& state = stage_state();
    if (state.depth <= 0) {
        state.depth = 0;
        state.groups = launched;
        state.reserve_read = false;
        state.devices = 0;
        stage_counters().open.fetch_add(1);
    } else if ((state.groups & launched) != launched) {
        if (state.reserve_read) {
            ++state.late;
            stage_counters().late.fetch_add(1);
        }
        // (the added groups count on the devices where the stage has read the reserve)
        count_device_groups(state.devices, launched & ~state.groups, 1);
        state.groups |= launched;
    }
    ++state.depth;
}

TENEX_KERNEL_STACK_STAGE_HIDDEN TENEX_KERNEL_STACK_STAGE_NOINLINE void stage_leave() {
    StageState& state = stage_state();
    if (state.depth <= 0) {                     // (no stage to leave)
        state.depth = 0;
        return;
    }
    if (--state.depth == 0) {
        count_device_groups(state.devices, state.groups, -1);
        stage_counters().open.fetch_sub(1);
        StageState ended;
        ended.late = state.late;
        ended.undeclared = state.undeclared;
        ended.undeclared_groups = state.undeclared_groups;
        state = ended;
    }
}

TENEX_KERNEL_STACK_STAGE_HIDDEN TENEX_KERNEL_STACK_STAGE_NOINLINE unsigned stage_groups() {
    return stage_state().groups;
}

TENEX_KERNEL_STACK_STAGE_HIDDEN TENEX_KERNEL_STACK_STAGE_NOINLINE uint32_t stage_device_frame(int device) {
    StageRegistry& registry = stage_registry();
    uint32_t frame = 0;
    if (device < 0 || device >= kStageDevices) {
        for (int each = 0; each < kStageDevices; ++each)
            for (int group = 0; group < groups::kBits; ++group)
                frame = std::max<uint32_t>(frame, registry.frames[each][group].load());
        return frame;
    }
    for (int group = 0; group < groups::kBits; ++group)
        if (registry.stages[device][group].load() > 0)
            frame = std::max<uint32_t>(frame, registry.frames[device][group].load());
    return frame;
}

TENEX_KERNEL_STACK_STAGE_HIDDEN TENEX_KERNEL_STACK_STAGE_NOINLINE void publish_group_frame(int device, unsigned group,
                                                                                         uint32_t frame) {
    if (device < 0 || device >= kStageDevices) return;
    StageRegistry& registry = stage_registry();
    for (int bit = 0; bit < groups::kBits; ++bit) {
        if (((group >> bit) & 1u) == 0) continue;
        std::atomic<uint32_t>& known = registry.frames[device][bit];
        uint32_t current = known.load();
        while (current < frame && !known.compare_exchange_weak(current, frame)) {
        }
    }
}

TENEX_KERNEL_STACK_STAGE_HIDDEN TENEX_KERNEL_STACK_STAGE_NOINLINE void note_reserve_read(int device) {
    StageState& state = stage_state();
    if (state.depth <= 0) return;
    state.reserve_read = true;
    if (device >= 0 && device < kStageDevices && ((state.devices >> device) & 1u) == 0) {
        // (the groups of the stage count on the device before this plan reads those of the other stages there)
        count_device_groups(uint64_t{1} << device, state.groups, 1);
        state.devices |= uint64_t{1} << device;
    }
}

TENEX_KERNEL_STACK_STAGE_HIDDEN TENEX_KERNEL_STACK_STAGE_NOINLINE void note_launch(unsigned group) {
    StageState& state = stage_state();
    const unsigned counted = state.depth > 0 ? state.groups : groups::kAll;
    if ((counted & group) != group) {
        ++state.undeclared;
        state.undeclared_groups |= group & ~counted;
        StageCounters& counters = stage_counters();
        counters.undeclared.fetch_add(1);
        counters.undeclared_groups.fetch_or(group & ~counted);
    }
}

TENEX_KERNEL_STACK_STAGE_HIDDEN TENEX_KERNEL_STACK_STAGE_NOINLINE unsigned stage_registry_groups(int device) {
    if (device < 0 || device >= kStageDevices) return 0;
    StageRegistry& registry = stage_registry();
    unsigned found = 0;
    for (int group = 0; group < groups::kBits; ++group)
        if (registry.stages[device][group].load() > 0) found |= 1u << group;
    return found;
}

#if !defined(_WIN32)
// In a child of fork(), which has only the thread that forked: the first extension drops the stages of the parent from
// the registry (each extension that shares it runs this handler, in the order of their loads), then each extension
// counts the stage of that thread again, and its counts become those of that thread (the frames stay: the child has the
// same devices).
TENEX_KERNEL_STACK_STAGE_HIDDEN TENEX_KERNEL_STACK_STAGE_NOINLINE void stage_fork_child() {
    StageRegistry& registry = stage_registry();
    const int64_t process = static_cast<int64_t>(getpid());
    if (registry.process.load() != process) {
        for (int device = 0; device < kStageDevices; ++device)
            for (int group = 0; group < groups::kBits; ++group) registry.stages[device][group].store(0);
        registry.process.store(process);
    }
    const StageState& state = stage_state();
    StageCounters& counters = stage_counters();
    counters.open.store(state.depth > 0 ? 1 : 0);
    counters.late.store(state.late);
    counters.undeclared.store(state.undeclared);
    counters.undeclared_groups.store(state.undeclared_groups);
    if (state.depth > 0) count_device_groups(state.devices, state.groups, 1);
}

[[maybe_unused]] static const bool tenex_stage_fork_handler_installed =
    pthread_atfork(nullptr, nullptr, &stage_fork_child) == 0;
#endif

TENEX_KERNEL_STACK_STAGE_HIDDEN TENEX_KERNEL_STACK_STAGE_NOINLINE StageReport stage_report() {
    const StageState& state = stage_state();
    StageCounters& counters = stage_counters();
    StageReport report;
    report.depth = state.depth;
    report.groups = state.groups;
    report.reserve_read = state.reserve_read;
    report.late = state.late;
    report.open = counters.open.load();
    report.late_all = counters.late.load();
    report.undeclared = counters.undeclared.load();
    report.undeclared_groups = counters.undeclared_groups.load();
    report.shared_registry = counters.shared.load() != nullptr;
    return report;
}

// Whether the calling thread is inside a stage, with its groups (for the workers that it starts, thread_group.h).
TENEX_KERNEL_STACK_STAGE_HIDDEN TENEX_KERNEL_STACK_STAGE_NOINLINE bool stage_of_thread(unsigned* launched) {
    const StageState& state = stage_state();
    if (state.depth <= 0) return false;
    *launched = state.groups;
    return true;
}

// (the workers of the pools of this extension run in the stage of the thread that starts them)
[[maybe_unused]] static const bool tenex_stage_hooks_installed = [] {
    tenex_threads::StageHooks& hooks = tenex_threads::stage_hooks();
    hooks.stage_of_thread = &stage_of_thread;
    hooks.enter = &stage_enter;
    hooks.leave = &stage_leave;
    return true;
}();
#endif

}  // namespace tenex_stack
