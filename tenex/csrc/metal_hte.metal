#include <metal_stdlib>
using namespace metal;

struct Params {
    uint n, samples, lag, observations;
    uint source, target, width, stride;
    ulong offset;
    uint segmented;
};

// One threadgroup per ordered pair. f(b) - f(ab) is shared across every
// source of a target. Collect f(abc) and f(bc) in a single scan of the table.
template <typename Histogram>
inline void histogram(device float* scores, device const uchar* bins, device const int* counts,
                      device const uint* rows, device const long* terms, device const long* correction,
                      device const uint* past, constant Params& p, Histogram joint,
                      threadgroup long* sums, uint group, uint lane, uint simd_group, uint simd_lane) {
    const ulong pair = p.offset + group;
    const uint s = rows[p.source + uint(pair / p.width)];
    const uint t = rows[p.target + uint(pair % p.width)];
    if (s == t) return;
    const uint bs = counts[s], bt = counts[t];
    const uint cells = bt * bt * bs;
    for (uint i = lane; i < cells; i += 128)
        atomic_store_explicit(joint + i, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    device const uchar* src = bins + ulong(s) * p.samples;
    device const uchar* dst = bins + ulong(t) * p.samples;
    uint zeros = 0;
    for (uint i = lane; i < p.observations; i += 128) {
        const uint q = p.segmented ? past[i] : i;
        const uint a = dst[q + p.lag], b = dst[q], c = src[q];
        const uint key = (b * bt + a) * bs + c;
        if (key == 0) ++zeros;
        else atomic_fetch_add_explicit(joint + key, 1u, memory_order_relaxed);
    }
    if (zeros) atomic_fetch_add_explicit(joint, zeros, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

    long total = 0;
    for (uint bc = lane; bc < bt * bs; bc += 128) {
        const uint start = (bc / bs) * bt * bs + bc % bs;
        uint col = 0;
        for (uint a = 0; a < bt; ++a) {
            const uint n = atomic_load_explicit(joint + start + a * bs, memory_order_relaxed);
            col += n;
            total += terms[n];
        }
        total -= terms[col];
    }
    // Metal SIMD reductions take 32-bit integers. Sum four 16-bit pieces
    // independently, carry in unsigned arithmetic, then recover the signed
    // subtotal. Each piece sums to at most 32 * 65535. Only one barrier
    // is needed to combine the four SIMD groups.
    const ulong bits = as_type<ulong>(total);
    const uint lo = uint(bits), hi = uint(bits >> 32);
    const uint a0 = simd_sum(lo & 65535u), a1 = simd_sum(lo >> 16);
    const uint a2 = simd_sum(hi & 65535u), a3 = simd_sum(hi >> 16);
    if (!simd_lane) {
        const ulong sum = ulong(a0) + (ulong(a1) << 16) + (ulong(a2) << 32) + (ulong(a3) << 48);
        sums[simd_group] = as_type<long>(sum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!lane) {
        const long value = sums[0] + sums[1] + sums[2] + sums[3] + correction[t];
        scores[ulong(s) * p.n + t] = value > 0 ? float(value) * 0x1p-57f : 0.0f;
    }
}

#define HTE_ARGS \
    device float* scores [[buffer(0)]], device const uchar* bins [[buffer(1)]], \
    device const int* counts [[buffer(2)]], device const uint* rows [[buffer(3)]], \
    device const long* terms [[buffer(4)]], device const long* correction [[buffer(5)]], \
    device const uint* past [[buffer(6)]], constant Params& p [[buffer(7)]], \
    uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]], \
    uint simd_group [[simdgroup_index_in_threadgroup]], uint simd_lane [[thread_index_in_simdgroup]]

kernel void hte_local(HTE_ARGS, threadgroup atomic_uint* joint [[threadgroup(0)]]) {
    threadgroup long sums[4];
    histogram(scores, bins, counts, rows, terms, correction, past, p, joint, sums, group, lane, simd_group, simd_lane);
}

kernel void hte_large(HTE_ARGS, device atomic_uint* scratch [[buffer(8)]]) {
    threadgroup long sums[4];
    histogram(scores, bins, counts, rows, terms, correction, past, p,
              scratch + ulong(group) * p.stride, sums, group, lane, simd_group, simd_lane);
}

// One bit per observation for the past and future. A zero-padded final
// word contributes no events to any count with source state 1.
kernel void hte_pack(device const uchar* bins [[buffer(1)]], device const uint* past [[buffer(6)]],
                     constant Params& p [[buffer(7)]], device uint2* words [[buffer(8)]],
                     uint2 xy [[thread_position_in_grid]]) {
    const uint first = xy.x * 32;
    device const uchar* row = bins + ulong(xy.y) * p.samples;
    uint before = 0, after = 0;
    for (uint i = first; i < min(first + 32, p.observations); ++i) {
        uint q = p.segmented ? past[i] : i;
        before |= uint(row[q]) << (i - first);
        after |= uint(row[q + p.lag]) << (i - first);
    }
    words[ulong(xy.y) * p.stride + xy.x] = uint2(before, after);
}

// Four intersections recover all eight joint counts. The target-only
// counts provide the complements without a second pass or atomics.
kernel void hte_binary(device float* scores [[buffer(0)]], device const uint* rows [[buffer(3)]],
                       device const long* terms [[buffer(4)]], device const long* correction [[buffer(5)]],
                       constant Params& p [[buffer(7)]], device const uint2* words [[buffer(8)]],
                       device const uint4* ab [[buffer(9)]],
                       uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    const ulong pair = p.offset + group;
    const uint s = rows[p.source + uint(pair / p.width)];
    const uint t = rows[p.target + uint(pair % p.width)];
    if (s == t) return;
    uint4 active = uint4(0);
    for (uint i = lane; i < p.stride; i += 32) {
        const uint c = words[ulong(s) * p.stride + i].x;
        const uint2 target = words[ulong(t) * p.stride + i];
        const uint b = target.x, a = target.y;
        active += popcount(uint4(c & ~b & ~a, c & ~b & a, c & b & ~a, c & b & a));
    }
    active = uint4(simd_sum(active.x), simd_sum(active.y), simd_sum(active.z), simd_sum(active.w));
    if (lane == 0) {
        const uint4 inactive = ab[t] - active;
        long value = correction[t];
        for (uint i = 0; i < 4; ++i) value += terms[active[i]] + terms[inactive[i]];
        for (uint i = 0; i < 4; i += 2) {
            value -= terms[active[i] + active[i + 1]];
            value -= terms[inactive[i] + inactive[i + 1]];
        }
        scores[ulong(s) * p.n + t] = value > 0 ? float(value) * 0x1p-57f : 0.0f;
    }
}
