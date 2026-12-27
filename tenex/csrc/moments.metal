#include <metal_stdlib>
using namespace metal;

// MPS has no double type. Operate on the binary64 encodings of finite
// centered samples. Preserve the CPU loop's two separate roundings per term.
constant ulong SIGN = 1ul << 63;
constant ulong ONE = 1ul << 52;
constant ulong TOP = ONE << 3;

inline ulong shift_jam(ulong x, int d) {
    if (d == 0) return x;
    if (d >= 64) return ulong(x != 0);
    return (x >> d) | ulong((x << (64 - d)) != 0);
}

inline int exponent(ulong x) { return max(1, int(x >> 52)); }
inline ulong mantissa(ulong x) { return (x & (ONE - 1)) | (x >= ONE ? ONE : 0ul); }

// m has three low guard, round and sticky bits. Rounding can carry into e.
inline ulong pack64(ulong sign, int e, ulong m) {
    if (e < 1) m = shift_jam(m, 1 - e);
    ulong rounded = (m + 3 + ((m >> 3) & 1ul)) >> 3;
    if (e >= 2047) return sign | (2047ul << 52);
    return sign | ((ulong(max(e - 1, 0)) << 52) + rounded);
}

inline ulong product64(ulong a, ulong b) {
    ulong sign = (a ^ b) & SIGN;
    a &= ~SIGN;
    b &= ~SIGN;
    if (!a || !b) return sign;
    ulong x = mantissa(a), y = mantissa(b);
    int dx = int(clz(x)) - 11, dy = int(clz(y)) - 11;
    x <<= dx;
    y <<= dy;
    ulong hi = mulhi(x, y), lo = x * y;
    int carry = int(hi >> 41);
    int shift = 49 + carry;
    ulong m = (hi << (64 - shift)) | (lo >> shift) | ulong((lo << (64 - shift)) != 0);
    return pack64(sign, exponent(a) + exponent(b) - 1023 + carry - dx - dy, m);
}

inline ulong sum64(ulong a, ulong b) {
    bool subtract = ((a ^ b) & SIGN) != 0;
    ulong x = a & ~SIGN, y = b & ~SIGN;
    ulong sign = (x < y ? b : a) & SIGN;
    ulong big = max(x, y), small = min(x, y);
    if (!small) return big ? (sign | big) : 0ul;
    int e = exponent(big);
    ulong m = mantissa(big) << 3;
    ulong r = shift_jam(mantissa(small) << 3, e - exponent(small));
    if (subtract) {
        m -= r;
        if (!m) return 0;
        int d = min(e - 1, int(clz(m)) - 8);
        m <<= d;
        e -= d;
    } else {
        m += r;
        if (m >= 2 * TOP) {
            m = shift_jam(m, 1);
            ++e;
        }
    }
    return pack64(sign, e, m);
}

kernel void moments(const device ulong* x, const device ulong* y,
                    device ulong* out, constant uint& n, constant uint& cols,
#ifdef TENEX_NATIVE_APPLE
                    constant uint& cell_rows, constant uint& first_row,
#if ROWS == 1
                    constant uint* layout,
#elif ROWS == 2
                    const device uint* activity,
#endif
#endif
                    uint idx [[thread_position_in_grid]]) {
#if defined(TENEX_NATIVE_APPLE) && ROWS == 2
    idx = activity[idx];
#endif
    ulong s = 0;
    uint a = (idx / cols) * n, b = idx % cols;
#ifdef TENEX_NATIVE_APPLE
#if ROWS == 1
    // The diagonal square of a panel can reuse its upper triangle.
    // Unsigned subtraction also excludes rows preceding the panel.
    out += layout[3];
    const uint local_row = idx / cols - layout[2];
    const bool symmetric = layout[1] && local_row < cols;
    if (symmetric && b < local_row) return;
#endif
    b += ((idx / cols + first_row) / cell_rows) * cols * n;
#endif
    uint start = b, stride = cols;
#if defined(TENEX_NATIVE_APPLE) && ROWS == 1
    if (layout[0]) {
        start = (layout[2] + b)*n;
        stride = 1;
    }
#endif
    for (uint i = 0; i < n; ++i)
        s = sum64(s, product64(x[a+i], y[start+i*stride]));
    out[idx] = s;
#if defined(TENEX_NATIVE_APPLE) && ROWS == 1
    if (symmetric && b != local_row) out[(layout[2] + b) * cols + local_row] = s;
#endif
}
