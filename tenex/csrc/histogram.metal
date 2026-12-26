#include <metal_stdlib>
using namespace metal;

// One group per ordered non-self pair, target-major like compute_pairfree.
// B and GROUP are supplied by the kernel loader at compilation.
kernel void histogram(device float* out, const device char* x,
                      const device uint2* pairs, constant uint& n,
                      constant uint& t, constant uint& lag, constant uint& offset,
                      constant uint& listed,
                      uint p [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_threadgroup]]) {
    // Each tile owns disjoint past-target states. All counts for a given
    // conditioning state fit in one pass, so no bins are merged.
    // Apple Silicon threadgroup storage budget, in 32-bit words.
    constexpr uint capacity = (32768u / sizeof(uint) - GROUP / 32) / (B * B + 2 * B + 1);
    constexpr uint width = B < capacity ? B : capacity;
    constexpr uint square = B * width, cube = square * B;
    threadgroup atomic_uint abc[cube];
    threadgroup uint ab[square], bc[square], past[width];
    threadgroup float partial[GROUP / 32];
    uint index = p + offset;
    uint i = index / (n - 1), j = index % (n - 1);
    j += (j >= i);
    if (listed) {
        uint2 pair = pairs[index];
        i = pair.x;
        j = pair.y;
    }
    float total = 0;
    for (uint base = 0; base < B; base += width) {
        for (uint k = lane; k < cube; k += GROUP)
            atomic_store_explicit(abc + k, 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint q = lane; q < t - lag; q += GROUP) {
            uint state = uint(x[i*t+q]) - base;
            if (state >= width) continue;
            uint key = (uint(x[i*t+q+lag])*width + state)*B + uint(x[j*t+q]);
            atomic_fetch_add_explicit(abc + key, 1, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = lane; k < square; k += GROUP) {
            uint s = 0, r = 0;
            for (uint d = 0; d < B; ++d) {
                s += atomic_load_explicit(abc + k*B+d, memory_order_relaxed);
                r += atomic_load_explicit(abc + d*square+k, memory_order_relaxed);
            }
            ab[k] = s;
            bc[k] = r;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < width) {
            uint s = 0;
            for (uint d = 0; d < B; ++d) s += bc[lane*B+d];
            past[lane] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = lane; k < cube; k += GROUP) {
            uint count = atomic_load_explicit(abc+k, memory_order_relaxed);
            if (count) {
                float ratio = (float(count)*past[k/B%width]) / (float(ab[k/B])*bc[k%square]);
                total += float(count)*precise::log2(ratio);
            }
        }
        if (base + width < B) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float sum = simd_sum(total);
    if (!(lane % 32)) partial[lane / 32] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        float all = 0;
        for (uint d = 0; d < GROUP/32; ++d) all += partial[d];
        out[p] = max(0.f, all) / float(t-lag);
    }
}
