#include <metal_stdlib>
using namespace metal;

// One threadgroup per ordered pair. The launcher specializes the bin type and
// storage, and supplies one disjoint scratch slice per group for large tables.
kernel void tenex_hte(
    device float* scores,
    device const TNX_BIN* bins,
    device const int* counts,
    device const int* sources,
    device const int* targets,
    device const long* terms,
    device atomic_uint* scratch,
    constant long& variables,
    constant long& samples,
    constant long& lag,
    constant long& target_count,
    constant long& offset,
    constant long& stride,
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
    const long pair_id = offset + group;
    const uint s = sources[pair_id / target_count];
    const uint t = targets[pair_id % target_count];
    if (s == t) return;
    const uint bs = counts[s], bt = counts[t];
    const uint cells = bt * bt * bs;
#if TNX_LOCAL
    threadgroup atomic_uint joint[TNX_LOCAL];
    const auto fence = mem_flags::mem_threadgroup;
#else
    device atomic_uint* joint = scratch + group * stride;
    const auto fence = mem_flags::mem_device;
#endif
    for (uint i = lane; i < cells; i += TNX_THREADS)
        atomic_store_explicit(joint + i, 0u, memory_order_relaxed);
    threadgroup_barrier(fence);

    // Each time point has K adjacent components, so the lag in this
    // flattened array is tau * K. b is the target's conditioning state.
    device const TNX_BIN* src = bins + s * samples;
    device const TNX_BIN* dst = bins + t * samples;
    for (long q = lane; q < samples - lag; q += TNX_THREADS) {
        const uint a = dst[q + lag], b = dst[q], c = src[q];
        atomic_fetch_add_explicit(joint + (b * bt + a) * bs + c, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(fence);

    // TE = sum f(abc) - sum f(ab) - sum f(bc) + sum f(b).
    // Read the marginals out of the same histogram, with no extra atomics.
    long total = 0;
    for (uint ab = lane; ab < bt * bt; ab += TNX_THREADS) {
        uint row = 0;
        for (uint c = 0; c < bs; ++c) {
            const uint n = atomic_load_explicit(joint + ab * bs + c, memory_order_relaxed);
            row += n;
            total += terms[n];
        }
        total -= terms[row];
    }
    for (uint bc = lane; bc < bt * bs; bc += TNX_THREADS) {
        const uint start = (bc / bs) * bt * bs + bc % bs;
        uint col = 0;
        for (uint a = 0; a < bt; ++a)
            col += atomic_load_explicit(joint + start + a * bs, memory_order_relaxed);
        total -= terms[col];
    }
    for (uint b = lane; b < bt; b += TNX_THREADS) {
        uint past = 0;
        for (uint i = 0; i < bt * bs; ++i)
            past += atomic_load_explicit(joint + b * bt * bs + i, memory_order_relaxed);
        total += terms[past];
    }
    threadgroup long sums[TNX_THREADS];
    sums[lane] = total;
    for (uint step = TNX_THREADS / 2; step > 0; step >>= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < step) sums[lane] += sums[lane + step];
    }
    if (lane == 0)
        scores[s * variables + t] = sums[0] > 0 ? float(sums[0]) * 0x1p-57f : 0.0f;
}
