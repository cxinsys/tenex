#include <metal_stdlib>
using namespace metal;

// Emit occupied joint cells in lexicographic order. The large-alphabet
// route emits one packed key per sample for a device sort instead.
kernel void exact_counts(device uint* out, const device short* x,
                         const device uint2* pairs, constant uint& n,
                         constant uint& t, constant uint& lag, constant uint& offset,
                         constant uint& listed, constant uint& stride,
#if ROWS && ROWS < B*B*B
                         const device ushort* ids, const device uint* inverse,
#endif
                         uint p [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]],
                         uint simd [[simdgroup_index_in_threadgroup]],
                         uint local [[thread_index_in_simdgroup]]) {
    uint index = p + offset;
    uint i = index / (n-1), j = index % (n-1);
    j += j >= i;
    if (listed) {
        uint2 pair = pairs[index];
        i = pair.x;
        j = pair.y;
    }
    device uint* row = out + p * stride;
#if ROWS == 0
    // Bias the 30-bit key into positive normal float32 bit patterns.
    // Their sort order is the integer order, including adjacent keys above 2^24.
    for (uint q = lane; q < t-lag; q += GROUP) {
        uint key = (uint(x[i*t+q+lag])*B + uint(x[i*t+q]))*B + uint(x[j*t+q]);
        row[q] = key + (1u << 23);
    }
#else
    threadgroup atomic_uint counts[ROWS];
    threadgroup uint sizes[GROUP/32];
    for (uint k = lane; k < ROWS; k += GROUP)
        atomic_store_explicit(counts + k, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint q = lane; q < t-lag; q += GROUP) {
#if ROWS < B*B*B
        uint key = uint(ids[i*(t-lag)+q])*B + uint(x[j*t+q]);
#else
        uint key = (uint(x[i*t+q+lag])*B + uint(x[i*t+q]))*B + uint(x[j*t+q]);
#endif
        atomic_fetch_add_explicit(counts + key, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint written = 0;
    for (uint base = 0; base < ROWS; base += GROUP) {
        uint key = base + lane;
        uint count = key < ROWS ? atomic_load_explicit(counts+key, memory_order_relaxed) : 0;
        uint rank = simd_prefix_exclusive_sum(uint(count != 0));
        uint active = simd_sum(uint(count != 0));
        if (!local) sizes[simd] = active;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint pos = written + rank;
        for (uint s = 0; s < GROUP/32; ++s) {
            if (s < simd) pos += sizes[s];
            written += sizes[s];
        }
        if (count) {
#if ROWS < B*B*B
            key = inverse[i*(ROWS/B) + key/B]*B + key%B;
#endif
#if defined(TENEX_NATIVE_APPLE) && B <= 20
            // Native shared buffers can store each (key,count) in one word.
            if (t - lag <= 65535) {
                row[1 + pos] = (key << 16) | count;
            } else
#endif
            {
                row[1 + 2*pos] = key;
                row[2 + 2*pos] = count;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!lane) row[0] = written;
#endif
}
