// Checks of the 128-bit integers of portable_int128.h (tests/test_portable_int128.py).
//
// Built twice: as it is (the built-in 128-bit types of GCC and Clang) and with TENEX_FORCE_NO_INT128 (the classes
// U128 and I128, the branch of MSVC). Both builds print the same digest of the routines that use the 128-bit types or
// the bit scans of portable_int128.h (the label formatting and its decimal expansion, the spline, cluster-tree and
// curve arithmetic, the order of the host sort of the curves and the 64-bit products of the canonical histogram TE)
// on fixed pseudo-random operands. The forced build also compares every operation of the classes with the built-in
// types.
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "histogram_te_canonical.h"
#include "portable_int128.h"
#include "trajectory/cluster_tree/cluster_tree_ext80.h"
#include "trajectory/curve/curve_ext80.h"
#include "trajectory/curve/curve_host_order.h"
#include "trajectory/labels/binary80_soft.h"
#include "trajectory/labels/decimal_expansion.h"
#include "trajectory/smoothing_spline/spline_ext80.h"

#ifndef CHECK_ITERATIONS
#define CHECK_ITERATIONS 200000
#endif

namespace {

uint64_t state = 0x9e3779b97f4a7c15ull;
uint64_t next() {   // SplitMix64
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
double random_double() {
    const uint64_t kind = next() % 4;
    double x;
    if (kind == 0) {
        uint64_t bits = next();
        std::memcpy(&x, &bits, sizeof x);
        if (x != x || x - x != 0.0) x = 1.5;   // finite values only
    } else {
        x = static_cast<double>(static_cast<int64_t>(next() >> 11)) * (kind == 1 ? 1e-9 : 1.0);
        if (next() & 1) x = -x;
    }
    return x;
}

uint64_t digest = 1469598103934665603ull;   // FNV-1a over the result words
void mix(uint64_t value) {
    for (int i = 0; i < 8; ++i) {
        digest ^= (value >> (8 * i)) & 0xff;
        digest *= 1099511628211ull;
    }
}
uint64_t bits_of(double x) {
    uint64_t b;
    std::memcpy(&b, &x, sizeof b);
    return b;
}

int compare_classes() {
#if !TENEX_HAS_INT128 && defined(__SIZEOF_INT128__)
    using tnx_wide::I128;
    using tnx_wide::U128;
    typedef unsigned __int128 B;
    typedef __int128 S;
    const auto b = [](U128 x) { return (static_cast<B>(x.hi) << 64) | x.lo; };
    const auto u = [](B x) { return U128(static_cast<uint64_t>(x >> 64), static_cast<uint64_t>(x), true); };
    const uint64_t edges[] = {0, 1, 2, 0x7fffffffffffffffull, 0x8000000000000000ull, ~0ull, 0xffffffffull};
    const auto pick = [&]() {
        const uint64_t hi = next() % 3 == 0 ? 0 : (next() % 2 ? edges[next() % 7] : next());
        const uint64_t lo = next() % 3 == 0 ? edges[next() % 7] : next();
        return u((static_cast<B>(hi) << 64) | lo);
    };
    int bad = 0;
    for (int i = 0; i < CHECK_ITERATIONS; ++i) {
        const U128 x = pick(), y = pick();
        const B X = b(x), Y = b(y);
        const int s = static_cast<int>(next() % 128);
        const int32_t k = static_cast<int32_t>(next());
        bad += b(x + y) != X + Y;
        bad += b(x - y) != X - Y;
        bad += b(x * y) != X * Y;
        bad += b(x << s) != (X << s);
        bad += b(x >> s) != (X >> s);
        bad += b(x & y) != (X & Y);
        bad += b(x | y) != (X | Y);
        bad += b(-x) != static_cast<B>(-X);
        bad += (x < y) != (X < Y);
        bad += (x == y) != (X == Y);
        bad += b(x * k + k) != X * static_cast<B>(static_cast<S>(k)) + static_cast<B>(static_cast<S>(k));
        if (Y != 0) {
            bad += b(x / y) != X / Y;
            bad += b(x % y) != X % Y;
        }
        const I128 p(x), q(y);
        const S P = static_cast<S>(X), Q = static_cast<S>(Y);
        bad += static_cast<S>(b(static_cast<U128>(p * q + k))) != static_cast<S>(static_cast<B>(P) * static_cast<B>(Q) +
                                                                                 static_cast<B>(static_cast<S>(k)));
        bad += (p < q) != (P < Q);
        bad += (p < 0) != (P < 0);
        bad += static_cast<long long>(p - q) != static_cast<long long>(static_cast<S>(static_cast<B>(P) - static_cast<B>(Q)));
        if (Q != 0 && !(Q == -1 && P == static_cast<S>(static_cast<B>(1) << 127))) {
            bad += static_cast<S>(b(static_cast<U128>(p / q))) != P / Q;
            bad += static_cast<S>(b(static_cast<U128>(p % q))) != P % Q;
        }
        const uint64_t a1 = next(), a2 = next() | 1;
        bad += tnx_wide::multiply_high64(a1, a2) != static_cast<uint64_t>((static_cast<B>(a1) * a2) >> 64);
        bad += tnx_wide::count_leading_zeros64(a2) != __builtin_clzll(a2);
        bad += tnx_wide::count_trailing_zeros64(a2 << (a1 % 64)) != __builtin_ctzll(a2 << (a1 % 64));
        bad += tnx_wide::count_set_bits32(static_cast<uint32_t>(a1)) != __builtin_popcount(static_cast<uint32_t>(a1));
    }
    return bad;
#else
    return 0;
#endif
}

}  // namespace

int main() {
    const int bad = compare_classes();
    state = 0x9e3779b97f4a7c15ull;   // the same operands in both builds
    namespace lab = tnx_traj::labels::detail;
    namespace spl = tnx_traj::spline::detail;
    namespace mst = tnx_traj::mst::detail;
    namespace cur = tnx_traj::curve::detail;
    for (int i = 0; i < CHECK_ITERATIONS; ++i) {
        double a = random_double(), c = random_double();
        // the binary80 routines of the label formatting (positive normal operands)
        const double pa = a == 0.0 ? 1.0 : (a < 0.0 ? -a : a), pc = c == 0.0 ? 3.0 : (c < 0.0 ? -c : c);
        const lab::Binary80Bits x = lab::b80_from_binary64(pa), y = lab::b80_from_binary64(pc);
        const lab::Binary80Bits m = lab::b80_mul(x, y), d = lab::b80_div(x, y);
        mix(m.significand); mix(static_cast<uint64_t>(m.exponent));
        mix(d.significand); mix(static_cast<uint64_t>(d.exponent));
        uint64_t rounded = 0;
        mix(lab::b80_round_to_integer(d, &rounded) ? rounded : 0xffffffffffffffffull);
        // the extended arithmetic of the smoothing spline
        const spl::Ext80 sa = spl::ext_from_double(a), sc = spl::ext_from_double(c);
        mix(bits_of(spl::ext_to_double(spl::ext_add(sa, sc))));
        if (c != 0.0) mix(bits_of(spl::ext_to_double(spl::ext_div(sa, sc))));
        // the extended sums of the cluster tree
        mix(bits_of(mst::ext80_to_double(mst::ext80_add(mst::ext80_from_double(a), mst::ext80_from_double(c)), false)));
        // the extended division of the curves
        const tnx_traj::curve::Ext80 q = cur::divide(cur::from_double(a, true), cur::from_double(c, true));
        mix(q.significand); mix(q.sign_exp);
        // the 64-bit products of the canonical histogram TE
        const uint64_t w1 = next(), w2 = next();
        uint64_t high = 0, low = 0;
        histogram_te::canonical::mul64(w1, w2, high, low);
        mix(high); mix(low);
        // the exact decimal expansion of the label formatting and its rounding
        if (i % 16 == 0) {
            lab::DecimalExpansion expansion{};
            if (lab::expand_binary64(pa, &expansion)) {
                mix(static_cast<uint64_t>(expansion.count)); mix(static_cast<uint64_t>(expansion.point10));
                for (int k = 0; k < expansion.count; ++k) mix(expansion.d[k]);
                lab::RoundedDecimal rounded_decimal{};
                if (lab::round_to_unit(expansion, expansion.point10 - static_cast<int>(next() % 12), &rounded_decimal)) {
                    mix(static_cast<uint64_t>(rounded_decimal.count));
                    for (int k = 0; k < rounded_decimal.count; ++k) mix(rounded_decimal.d[k]);
                }
            }
        }
        // the order of the host sort of the curves (on keys with repeated values)
        if (i % 64 == 0) {
            tnx_traj::curve::host_order::OrderSlot slots[41];
            for (int k = 0; k < 41; ++k) slots[k] = {static_cast<double>(next() % 9) + (k % 3 == 0 ? 0.0 : a), k};
            const bool ordered = tnx_traj::curve::host_order::order_slots_as_host(slots, 41);
            mix(ordered ? 1u : 0u);
            for (int k = 0; k < 41; ++k) mix(static_cast<uint64_t>(slots[k].index));
        }
    }
    std::printf("int128 %d mismatches %d digest %016llx\n", TENEX_HAS_INT128, bad,
                static_cast<unsigned long long>(digest));
    return bad != 0;
}
