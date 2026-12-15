// Instruction-set selection of the kNN block kernels (knn_block.h).
#include "knn_block.h"

#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include "../test_hooks.h"

namespace tnx_pt {
namespace knn_block {
namespace {

Isa detect_best() {
#if (defined(__x86_64__) || defined(__i386__)) && !defined(TNX_DISABLE_X86_SIMD)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx2") &&
        __builtin_cpu_supports("fma"))
        return Isa::avx512;
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return Isa::avx2;
#endif
    return Isa::scalar;
}

const KernelTable* table_for(Isa isa) {
    switch (isa) {
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(TNX_DISABLE_X86_SIMD)
        case Isa::avx512: return &kAvx512Kernels;
        case Isa::avx2: return &kAvx2Kernels;
#endif
        default: return &kScalarKernels;
    }
}

struct State {
    Isa isa;
    const KernelTable* table;
};

const State& state() {
    static const State s = [] {
        const Isa best = detect_best();
        Isa isa = best;
        if (const char* env = tenex_hooks::get("knn_isa")) {
            Isa want;
            if (std::strcmp(env, "scalar") == 0) want = Isa::scalar;
            else if (std::strcmp(env, "avx2") == 0) want = Isa::avx2;
            else if (std::strcmp(env, "avx512") == 0) want = Isa::avx512;
            else throw std::invalid_argument("the hook knn_isa must be scalar, avx2 or avx512");
            if (static_cast<int>(want) > static_cast<int>(best))
                throw std::runtime_error("the hook knn_isa requests an instruction set this CPU or build does not "
                                         "support, and no other one is used instead");
            isa = want;
        }
        return State{isa, table_for(isa)};
    }();
    return s;
}

}  // namespace

const KernelTable& kernels() { return *state().table; }

Isa current_isa() { return state().isa; }

const char* isa_name(Isa isa) {
    switch (isa) {
        case Isa::avx512: return "avx512";
        case Isa::avx2: return "avx2";
        default: return "scalar";
    }
}

}  // namespace knn_block
}  // namespace tnx_pt
