#include <metal_stdlib>
using namespace metal;

// Each group owns a single source/target table. A sample's conditional
// summary and quantile decisions are already encoded in its state byte.
kernel void joint_states(const device uchar* codes, device uint* out, constant uint& n,
                         uint pair [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint counts[B];
    for (uint j = lane; j < B; j += GROUP)
        atomic_store_explicit(counts + j, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < n; i += GROUP)
        atomic_fetch_add_explicit(counts + codes[pair * n + i], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = lane; j < B; j += GROUP)
        out[pair * B + j] = atomic_load_explicit(counts + j, memory_order_relaxed);
}
