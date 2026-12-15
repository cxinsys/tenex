#pragma once

// A read-only report of the pieces of the last call of an entry of the pseudotime extension on the calling thread (for
// the tests and the edge gates): for every step of the call that can split, the most pieces of one run of the step (1
// when it ran whole), the route of the call when it has more than one, and whether the call has any step that splits.
// The report is reset when a call of an entry begins (StagePlanScope at the outermost entry of the thread: a nested
// entry, such as the neighbor search of the DPT, adds its steps to the report of its caller) and read by the binding
// last_stage_plan. Recording it changes no plan and no value.
//
// The state of a thread lives in one function of each extension (stage_plan, defined where the extension defines
// TENEX_STAGE_PLAN_REPORT_DEFINE), and it is entered and left through out-of-line functions, as the stage state of
// kernel_stack_stage.h, so that every translation unit and every cleanup of an exception reads and writes the same
// state. No header of CUDA or of the tensor library is included.
#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#if defined(__GNUC__)
#define TENEX_STAGE_PLAN_HIDDEN __attribute__((visibility("hidden")))
#define TENEX_STAGE_PLAN_NOINLINE __attribute__((noinline, noipa))  // (no clone)
#else
#define TENEX_STAGE_PLAN_HIDDEN
#define TENEX_STAGE_PLAN_NOINLINE
#endif

namespace tnx_pt::stage_plan {

struct Report {
    std::vector<std::pair<std::string, int64_t>> steps;   // (step, the most pieces of one run), in the order recorded
    std::string route;                                      // the route of the call ("" when it has one)
    bool splits = false;                                    // whether a step of the call can split
    int depth = 0;                                          // the entries open on the thread
};

TENEX_STAGE_PLAN_HIDDEN Report& report();
TENEX_STAGE_PLAN_HIDDEN void enter();
TENEX_STAGE_PLAN_HIDDEN void leave();

// A run of a step that can split, in `pieces` pieces.
inline void record(const std::string& step, int64_t pieces) {
    Report& state = report();
    state.splits = true;
    pieces = std::max<int64_t>(1, pieces);
    for (auto& [name, most] : state.steps) {
        if (name == step) {
            most = std::max(most, pieces);
            return;
        }
    }
    state.steps.emplace_back(step, pieces);
}

// A run of a step that does not split (its least unit is the whole step): one piece, without making the call split.
inline void record_whole(const std::string& step) {
    Report& state = report();
    for (const auto& entry : state.steps)
        if (entry.first == step) return;
    state.steps.emplace_back(step, 1);
}

inline void set_route(const std::string& route) { report().route = route; }

// The scope of an entry: the outermost one of a thread resets the report when it begins.
class StagePlanScope {
public:
    StagePlanScope() { enter(); }
    ~StagePlanScope() { leave(); }
    StagePlanScope(const StagePlanScope&) = delete;
    StagePlanScope& operator=(const StagePlanScope&) = delete;
};

#if defined(TENEX_STAGE_PLAN_REPORT_DEFINE)
TENEX_STAGE_PLAN_HIDDEN TENEX_STAGE_PLAN_NOINLINE Report& report() {
    thread_local Report state;
    return state;
}

TENEX_STAGE_PLAN_HIDDEN TENEX_STAGE_PLAN_NOINLINE void enter() {
    Report& state = report();
    if (state.depth <= 0) state = Report{};
    ++state.depth;
}

TENEX_STAGE_PLAN_HIDDEN TENEX_STAGE_PLAN_NOINLINE void leave() {
    Report& state = report();
    state.depth = std::max(0, state.depth - 1);
}
#endif

}  // namespace tnx_pt::stage_plan
