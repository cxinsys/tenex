#pragma once

// The bindings of the stage state of the launch reserve (kernel_stack_stage.h) for the tests, the same in every
// extension that defines the stage state (TENEX_KERNEL_STACK_STAGE_DEFINE):
//   - stack_stage_state(): the stage of the calling thread (depth, groups, reserve_read, late) and the counts of every
//     thread of the extension (open: the threads inside a stage; late_all: the declarations that came too late;
//     undeclared: the launches of a group that the stage of the launching thread had not declared, and
//     undeclared_groups, those groups);
//   - stack_stage_enter(groups) and stack_stage_leave(): a stage of the calling thread that launches the kernels of
//     `groups` (a mask of stack_groups), as StageKernels opens and ends it;
//   - stack_stage_device_groups(device): the groups that the stages of the process count on a device, from the registry
//     alone (no CUDA call: also in a child of fork()); stack_stage_note_launch(group): a launch note of the calling
//     thread, as a launch site makes it;
//   - stage_launch_reserve(device), in the builds with CUDA: the launch reserve of a plan of the stage of the calling
//     thread on `device` (stage_kernel_stack_growth), which notes that read as a plan does;
//   - stack_stage_pool_hold(groups, device) and stack_stage_pool_release(), in the builds with CUDA: a stage of the
//     calling thread that launches the kernels of `groups` starts one worker of a pool (tenex_threads::start), which
//     reads the launch reserve on `device` and runs until the release; the hold returns that reserve after the stage
//     of the calling thread has ended.
// define_stage_bindings also joins the registry of the stages of the process (join_stage_registry), as an extension
// that defines the stage state does when it loads.
#include <pybind11/pybind11.h>

#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "kernel_stack_stage.h"
#include "thread_group.h"

namespace tenex_stack {

// The stages of this extension count their groups in the registry of the process, which the first extension that
// joins puts into the Python module tenex._stack_registry (a capsule for each layout, kStageRegistryName) and the
// others take from there. It lives for the process: every extension that joins keeps a pointer to it. Outside the
// package (no tenex._stack_registry) the extension keeps its own registry.
inline void join_stage_registry() {
    pybind11::dict registries;
    try {
        registries = pybind11::module_::import("tenex._stack_registry").attr("registries");
    } catch (const pybind11::error_already_set&) {
        return;
    }
    const pybind11::str name(kStageRegistryName);
    StageRegistry* registry = nullptr;
    if (registries.contains(name)) {
        const auto found = registries[name].cast<pybind11::capsule>();
        if (found.name() == nullptr || std::strcmp(found.name(), kStageRegistryName) != 0)
            throw std::runtime_error("tenex._stack_registry holds another object under the name of the registry");
        registry = found.get_pointer<StageRegistry>();
    } else {
        registry = new StageRegistry();
        registries[name] = pybind11::capsule(static_cast<const void*>(registry), kStageRegistryName);
    }
    use_stage_registry(registry);
}

// The worker of stack_stage_pool_hold.
struct StagePoolHold {
    std::vector<std::thread> threads;
    std::mutex mutex;
    std::condition_variable changed;
    bool ready = false;
    bool release = false;
    int64_t reserve = -1;
};

// `reserve`: stage_launch_reserve (nullptr in a build without CUDA).
template <class Module>
void define_stage_bindings(Module& module, int64_t (*reserve)(int64_t device)) {
    join_stage_registry();
    module.def(
        "stack_stage_state",
        [] {
            const StageReport report = stage_report();
            pybind11::dict out;
            out["depth"] = report.depth;
            out["groups"] = report.groups;
            out["reserve_read"] = report.reserve_read;
            out["late"] = report.late;
            out["open"] = report.open;
            out["late_all"] = report.late_all;
            out["undeclared"] = report.undeclared;
            out["undeclared_groups"] = report.undeclared_groups;
            out["shared_registry"] = report.shared_registry;
            return out;
        },
        "The stage state of the launch reserve (kernel_stack_stage.h; for the tests): of the calling thread, the depth "
        "(0 between calls), the groups, whether a plan read the reserve and the declarations that came too late; of "
        "every thread, the threads inside a stage (open), the declarations that came too late (late_all) and the "
        "launches of a group that the stage of the launching thread had not declared (undeclared, with "
        "undeclared_groups); and whether the extension counts its stages in the registry of the process "
        "(shared_registry).");
    module.def(
        "stack_stage_enter", [](int64_t groups) { stage_enter(static_cast<unsigned>(groups)); }, pybind11::arg("groups"),
        "Opens a stage of the calling thread that launches the kernels of `groups` (a mask of stack_groups), or "
        "declares them inside its stage, as StageKernels does (for the tests; stack_stage_leave ends it).");
    module.def(
        "stack_stage_leave", [] { stage_leave(); },
        "Ends the innermost stage_enter of the calling thread (for the tests).");
    module.def(
        "stack_stage_device_groups", [](int64_t device) { return stage_registry_groups(static_cast<int>(device)); },
        pybind11::arg("device"),
        "The groups (a mask of stack_groups) that the stages of every thread of every extension count on CUDA device "
        "`device` now, from the registry of the process without a CUDA call (for the tests).");
    module.def(
        "stack_stage_note_launch", [](int64_t group) { note_launch(static_cast<unsigned>(group)); },
        pybind11::arg("group"),
        "Notes a launch of a kernel of `group` on the calling thread, as a launch site does (for the tests).");
    if (reserve != nullptr) {
        module.def("stage_launch_reserve", reserve, pybind11::arg("device"),
                   "The launch reserve of a plan of the stage of the calling thread on CUDA device `device` "
                   "(kernel_stack.h stage_kernel_stack_growth), noted as a plan notes it (for the tests).");
        static StagePoolHold hold;
        module.def(
            "stack_stage_pool_hold",
            [reserve](int64_t groups, int64_t device) {
                const pybind11::gil_scoped_release release;
                if (!hold.threads.empty()) throw std::runtime_error("a pool worker is already held");
                hold.ready = false;
                hold.release = false;
                hold.reserve = -1;
                {
                    // (the stage of the calling thread, which the worker of the pool runs in)
                    const StageKernels stage(static_cast<unsigned>(groups));
                    tenex_threads::start(hold.threads, [reserve, device] {
                        int64_t value = -1;
                        try {
                            value = reserve(device);
                        } catch (...) {
                        }
                        std::unique_lock<std::mutex> lock(hold.mutex);
                        hold.reserve = value;
                        hold.ready = true;
                        hold.changed.notify_all();
                        hold.changed.wait(lock, [] { return hold.release; });
                    });
                }
                std::unique_lock<std::mutex> lock(hold.mutex);
                hold.changed.wait(lock, [] { return hold.ready; });
                return hold.reserve;
            },
            pybind11::arg("groups"), pybind11::arg("device"),
            "Starts one worker of a pool in a stage of the calling thread that launches the kernels of `groups`; the "
            "worker reads the launch reserve on CUDA device `device` and runs until stack_stage_pool_release. Returns "
            "that reserve once the stage of the calling thread has ended (for the tests).");
        module.def(
            "stack_stage_pool_release",
            [] {
                const pybind11::gil_scoped_release release;
                {
                    const std::lock_guard<std::mutex> lock(hold.mutex);
                    hold.release = true;
                }
                hold.changed.notify_all();
                tenex_threads::join_all(hold.threads);
                hold.threads.clear();
            },
            "Ends the worker of stack_stage_pool_hold (for the tests).");
    }
}

}  // namespace tenex_stack
