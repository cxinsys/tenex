#include <metal_stdlib>
using namespace metal;

// Short histories use one pair per lane. Longer histories share a pair
// across a SIMD group to parallelize the time dimension.
kernel void binary(device float* out, const device uint* x,
                   const device uint2* pairs, constant uint& n,
                   constant uint& t, constant uint& lag, constant uint& offset,
                   constant uint& listed,
#if ROWS == 1
                   uint p [[thread_position_in_grid]]) {
    constexpr uint lane = 0;
#else
                   uint p [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_threadgroup]]) {
#endif
    uint index = p + offset;
    uint i = index / (n - 1), j = index % (n - 1);
    j += (j >= i);
#if defined(TENEX_NATIVE_APPLE)
    // Dense output advances target within a source row, skipping the diagonal.
    if (listed == 2) {
        uint source = i;
        i = j;
        j = source;
        p = j * n + i;
    } else
#endif
    if (listed) {
        uint2 pair = pairs[index];
        i = pair.x;
        j = pair.y;
    }
    uint words = (t + 31) / 32;
    uint counts[8] = {};
#if ROWS == 1
    for (uint q = 0; q < words; ++q) {
        uint base = q * (2*n);
        uint a = x[base+n+i], b = x[base+i], c = x[base+j];
#else
    for (uint q = lane; q < words; q += 32) {
        uint a = x[(n+i)*words+q], b = x[i*words+q], c = x[j*words+q];
#endif
#if ROWS == 2
        // Count only source=1. Past/future target marginals are shared by all sources.
        counts[1] += popcount(~a & ~b & c);
        counts[3] += popcount(~a & b & c);
        counts[5] += popcount(a & ~b & c);
        counts[7] += popcount(a & b & c);
#else
        for (uint k = 0; k < 8; ++k)
            counts[k] += popcount(((k&4) ? a : ~a) & ((k&2) ? b : ~b) & ((k&1) ? c : ~c));
#endif
    }
#if ROWS == 2
    for (uint k = 0; k < 8; k += 2) {
        counts[k+1] = simd_sum(counts[k+1]);
        if (!lane) counts[k] = x[2*n*words + 4*i + k/2] - counts[k+1];
    }
#else
#if ROWS != 1
    for (uint k = 0; k < 8; ++k) counts[k] = simd_sum(counts[k]);
#endif
    // Both time slices have zero padding, which only affects state 000.
    counts[0] -= words * 32 - t;
#endif
    if (lane == 0) {
        float sum = 0;
        for (uint k = 0; k < 8; ++k) {
            uint v = counts[k];
            if (!v) continue;
            uint ab = v + counts[k^1], bc = v + counts[k^4];
            uint b = ab + counts[k^4] + counts[k^5];
            sum += float(v)*precise::log2((float(v)*b)/(float(ab)*bc));
        }
        out[p] = max(sum, 0.f)/float(t);
    }
}
