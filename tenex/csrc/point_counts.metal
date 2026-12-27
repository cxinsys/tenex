#include <metal_stdlib>
using namespace metal;

// One thread per ordered pair. Past/future bits are interleaved by word.
// The fourth intersection follows from the source marginal on the host.
kernel void point_counts(device uint *out, const device uint *bits,
                         const device uint2 *unused, constant uint &n,
                         constant uint &length, constant uint &lag,
                         constant uint &offset, constant uint &listed,
                         constant uint &stride, uint p [[thread_position_in_grid]]) {
    uint idx = p + offset, t = idx / n, s = idx % n;
    uint3 counts = 0;
    for (uint word = 0; word < (length + 31) / 32; ++word) {
        uint base = word * 2 * n;
        uint a = bits[base + n + t], b = bits[base + t], x = bits[base + s];
        counts += popcount(uint3(x & ~a & ~b, x & ~a & b, x & a & ~b));
    }
    out[p * stride] = counts.x;
    out[p * stride + 1] = counts.y;
    out[p * stride + 2] = counts.z;
}
