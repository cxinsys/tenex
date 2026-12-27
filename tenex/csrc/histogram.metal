#include <metal_stdlib>
using namespace metal;

// One group per ordered non-self pair, target-major like compute_pairfree.
// B and GROUP are supplied by the kernel loader at compilation.
kernel void histogram(device float* out, const device char* x,
                      const device uint2* pairs, constant uint& n,
                      constant uint& t, constant uint& lag, constant uint& offset,
                      constant uint& listed,
#if (ROWS & 4)
                      const device uint* samples, const device uint* metadata,
#endif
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
#if (ROWS & 2)
    // Listed modes 2/3 cover disjoint parts of a permuted square. The
    // small square is compiled with B=4, the rest with the original B.
    if (listed >= 2) {
        uint m = pairs[0].y;
        if (listed == 2) {
            i = index / m;
            j = index % m;
        } else if (index < (n-m)*n) {
            i = m + index / n;
            j = index % n;
        } else {
            index -= (n-m)*n;
            i = index / (n-m);
            j = m + index % (n-m);
        }
        if (i == j) return;
        i = pairs[i].x;
        j = pairs[j].x;
        p = i*(n-1) + j - uint(j > i);
    } else
#endif
#ifdef TENEX_NATIVE_APPLE
    // The public result is source-major. Skip the diagonal and write
    // directly into the allocation owned by the returned tensor.
    if (listed == 4) {
        p = j*n + i;
    } else
#endif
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
#if (ROWS & 4)
        // One byte stores the target transition. Only nonzero source
        // samples need to touch the joint histogram. B <= 5, width == B.
        constexpr uint stride = 2 + B*B;
        const device uint* src = metadata + j*stride;
        const device uint* target = metadata + i*stride + 2;
        for (uint q = src[0] + lane; q < src[1]; q += GROUP) {
            uint packed = samples[q];
            uint row = uint(x[i*t + packed/B]);
            atomic_fetch_add_explicit(abc + row*B + packed%B, 1, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < square) {
            uint used = 0;
            for (uint c = 1; c < B; ++c)
                used += atomic_load_explicit(abc+lane*B+c, memory_order_relaxed);
            ab[lane] = target[lane];
            atomic_store_explicit(abc+lane*B, target[lane]-used, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < square) {
            uint col = 0;
            for (uint a = 0; a < B; ++a)
                col += atomic_load_explicit(abc+a*square+lane, memory_order_relaxed);
            bc[lane] = col;
        }
#else
#if (ROWS & 1)
        uint zeros = 0;
#endif
        uint q = lane;
#if B >= 10 && B <= 16
        // The whole cube fits in one tile. Load independent keys before
        // issuing the atomics, as in the CUDA POINT histogram loop.
        if (t - lag >= 4096) {
            for (; q + 3 * GROUP < t - lag; q += 4 * GROUP) {
                uint keys[4];
                #pragma unroll
                for (uint k = 0; k < 4; ++k) {
                    uint pos = q + k * GROUP;
                    keys[k] = (uint(x[i*t+pos+lag])*B + uint(x[i*t+pos]))*B + uint(x[j*t+pos]);
                }
                #pragma unroll
                for (uint k = 0; k < 4; ++k) {
#if (ROWS & 1)
                    if (!keys[k]) ++zeros;
                    else
#endif
                        atomic_fetch_add_explicit(abc + keys[k], 1, memory_order_relaxed);
                }
            }
        }
#endif
        for (; q < t - lag; q += GROUP) {
            uint state = uint(x[i*t+q]) - base;
            if (state >= width) continue;
            uint key = (uint(x[i*t+q+lag])*width + state)*B + uint(x[j*t+q]);
#if (ROWS & 1)
            // Aggregate a hot histogram cell in registers, one atomic per SIMD group.
            if (!key) ++zeros;
            else
#endif
                atomic_fetch_add_explicit(abc + key, 1, memory_order_relaxed);
        }
#if (ROWS & 1)
        uint hits = simd_sum(zeros);
        if (!(lane % 32) && hits)
            atomic_fetch_add_explicit(abc, hits, memory_order_relaxed);
#endif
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
#endif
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
#if GROUP == 32
    if (!lane) out[p] = max(0.f, sum) / float(t-lag);
#else
    if (!(lane % 32)) partial[lane / 32] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        float all = 0;
        for (uint d = 0; d < GROUP/32; ++d) all += partial[d];
        out[p] = max(0.f, all) / float(t-lag);
    }
#endif
}
