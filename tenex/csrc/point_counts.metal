#include <metal_stdlib>
using namespace metal;

// A lane owns one source and ROWS targets. Source lanes share a packed timeline with the CPU.
// The fourth intersection follows from the source marginal on the host.
kernel void point_counts(device uint *out, const device uint *bits,
                         const device uint2 *unused, constant uint &n,
                         constant uint &length, constant uint &lag,
                         constant uint &offset, constant uint &listed,
                         constant uint &stride, uint p [[thread_position_in_grid]]) {
#if ROWS == 1
    uint first = (offset + p) / n, s = (offset + p) % n;
#else
    uint first = offset / n + ROWS * (p / n), s = p % n;
#endif
    // Same 32-source panels as BinaryPanels. The future window is a
    // shifted view of the history, or a separate word-aligned run.
    uint words = (length + 31) / 32;
    uint shift = B == 1 ? lag : words * 32;
    uint pitch = words + (shift + 31) / 32;
    uint padded = (n + 3) & ~3u;
    uint src = s & ~31u;
    uint step = min(32u, padded - src);
    uint start = src * pitch + s % 32;
    uint3 counts[ROWS] = {};
    for (uint q = 0; q < words; ++q) {
        uint x = bits[start + q * step];
        if (B == 1 && q == words - 1) x &= ~0u >> (words * 32 - length);
        #pragma unroll
        for (uint r = 0; r < ROWS; ++r) {
            uint t = min(first + r, n - 1);
            uint base = t & ~31u;
            uint width = min(32u, padded - base);
            uint past = base * pitch + t % 32 + q * width;
            uint future = past + (shift / 32) * width;
            uint a = bits[future] >> (shift % 32), b = bits[past];
            if (shift % 32) a |= bits[future + width] << (32 - shift % 32);
            counts[r] += popcount(uint3(x & ~a & ~b, x & ~a & b, x & a & ~b));
        }
    }
    for (uint r = 0; r < ROWS && first + r < n; ++r) {
        uint dst = ((first + r) * n + s - offset) * stride;
        // Each count is bounded by length. Fuse packing with the final
        // store so that the host reads only the words the counts need.
        uint3 c = counts[r];
        if (stride == 1) {
            out[dst] = c.x | (c.y << 10) | (c.z << 20);
        } else if (stride == 2) {
            out[dst] = c.x | (c.y << 16);
            out[dst + 1] = c.z;
        } else {
            out[dst] = c.x;
            out[dst + 1] = c.y;
            out[dst + 2] = c.z;
        }
    }
}
