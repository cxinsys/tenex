#include <metal_stdlib>
using namespace metal;

// One row for each occupied (future, past) state of the target. Only
// non-modal source values are counted from the observation list.
kernel void compact(device float* out, const device ushort* rows,
                    const device uint2* pairs, constant uint& n,
                    constant uint& t, constant uint& lag, constant uint& offset,
                    constant uint& listed, const device uint* samples,
                    const device uint* metadata,
                    uint p [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_threadgroup]]) {
    uint index = p + offset;
    uint i = index / (n - 1), j = index % (n - 1);
    j += (j >= i);
#ifdef TENEX_NATIVE_APPLE
    if (listed == 4) {
        p = j*n + i;
    } else
#endif
    if (listed) {
        uint2 pair = pairs[index];
        i = pair.x;
        j = pair.y;
    }
    constexpr uint stride = 4 + B + 2*ROWS;
    const device uint* target = metadata + i*stride;
    const device uint* source = metadata + j*stride;
    uint active = target[0], mode = source[1];
    const device uint* past = target + 4;
    const device uint* ab = past + B;
    const device uint* state = ab + ROWS;
    threadgroup atomic_uint abc[ROWS*B], bc[B*B];
    threadgroup float partial[GROUP/32];
    for (uint k = lane; k < active*B; k += GROUP)
        atomic_store_explicit(abc+k, 0, memory_order_relaxed);
    for (uint k = lane; k < B*B; k += GROUP)
        atomic_store_explicit(bc+k, 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = source[2]+lane; k < source[3]; k += GROUP) {
        uint sample = samples[k];
        uint row = rows[i*t + sample/B];
        atomic_fetch_add_explicit(abc + row*B + sample%B, 1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The modal column was left at zero. Complete it by subtraction.
    for (uint r = lane; r < active; r += GROUP) {
        uint left = ab[r];
        for (uint c = 0; c < B; ++c) {
            uint v = atomic_load_explicit(abc + r*B+c, memory_order_relaxed);
            if (v) atomic_fetch_add_explicit(bc + state[r]*B+c, v, memory_order_relaxed);
            left -= v;
        }
        atomic_store_explicit(abc + r*B+mode, left, memory_order_relaxed);
        atomic_fetch_add_explicit(bc + state[r]*B+mode, left, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0;
    for (uint k = lane; k < active*B; k += GROUP) {
        uint count = atomic_load_explicit(abc+k, memory_order_relaxed);
        if (count) {
            uint r = k/B, b = state[r];
            uint marginal = atomic_load_explicit(bc + b*B + k%B, memory_order_relaxed);
            float ratio = (float(count)*past[b]) / (float(ab[r])*marginal);
            total += float(count)*precise::log2(ratio);
        }
    }
    float sum = simd_sum(total);
    if (!(lane % 32)) partial[lane/32] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        float all = 0;
        for (uint d = 0; d < GROUP/32; ++d) all += partial[d];
        out[p] = max(0.f, all) / float(t);
    }
}
