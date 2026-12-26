#include <metal_stdlib>
using namespace metal;

// Each SIMD group counts all eight joint states with bitwise operations.
kernel void binary(device float* out, const device uint* x,
                   const device uint2* pairs, constant uint& n,
                   constant uint& t, constant uint& lag, constant uint& offset,
                   constant uint& listed,
                   uint p [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_threadgroup]]) {
    uint index = p + offset;
    uint i = index / (n - 1), j = index % (n - 1);
    j += (j >= i);
    if (listed) {
        uint2 pair = pairs[index];
        i = pair.x;
        j = pair.y;
    }
    uint words = (t + 31) / 32;
    uint counts[8] = {};
    for (uint q = lane; q < words; q += 32) {
        uint a = x[(n+i)*words+q], b = x[i*words+q], c = x[j*words+q];
        for (uint k = 0; k < 8; ++k)
            counts[k] += popcount(((k&4) ? a : ~a) & ((k&2) ? b : ~b) & ((k&1) ? c : ~c));
    }
    for (uint k = 0; k < 8; ++k) counts[k] = simd_sum(counts[k]);
    // Both time slices have zero padding, which only affects state 000.
    counts[0] -= words * 32 - t;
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
