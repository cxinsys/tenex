// Host-order sort of (key, index) slots, for the host and for a single CUDA thread.
//
// order_slots_status reorders n slots so that slot r ends up holding the slot that the
// GCC 13 libstdc++ std::sort places at position r when it sorts the index sequence 0..n-1
// with the comparison key[a] < key[b]. The result is the same permutation in every case,
// including the order inside runs of equivalent keys and arrays that contain NaN keys. The
// device routine uses fixed automatic storage. On libc++ the host follows
// the local std::sort of indices in curve_projection.cpp, using O(n) temporary storage.
//
// Method. That library sort is an introspective sort (D. R. Musser, Softw. Pract. Exper.
// 27(8), 1997): median-of-three quicksort with a two-sided partition (R. Sedgewick, CACM
// 21(10), 1978), ranges of at most 16 elements left to an insertion pass over the whole
// array at the end, and a separate sort of every range on which the depth allowance
// 2 floor(log2 n) runs out. This routine makes the same pivot choices and produces the same
// partitions and the same final arrangement, with these faster computations:
//   - A partition is fixed by the positions of the "up stops" (slots whose key is not less
//     than the pivot), the "down stops" (slots whose key the pivot is not less than) and the
//     rule that the k-th up stop, counted from the bottom, is exchanged with the k-th down
//     stop, counted from the top, while it lies below it. The stops are found 64 slots at a
//     time as bit masks, without data-dependent branches.
//   - A strictly increasing or strictly decreasing input has only one sorted order.
//   - Without NaN keys, `<` is a strict weak order. The final insertion pass is then a
//     stable sort that never moves a slot out of its final range, so each final range is
//     put in stable order as soon as it is reached. A range whose keys are all equivalent
//     receives its fixed permutation directly, two partition levels per pass over the slots.
//     On the device, keys without NaN are compared through an integer image with the same
//     order (FP64 comparisons are slow on many GPUs); the host compares the doubles.
//   - With NaN keys the final insertion pass is run over the whole array exactly as the
//     library runs it, and the routine fails where that pass would read before the first slot.
// Depth limit. On the host, a range on which the depth allowance runs out is sorted with
// the public library calls std::make_heap followed by std::sort_heap on that range with the
// same comparison; this is the permutation that the library sort gives such a range. The
// device form has no such step: it stops and returns OrderStatus::unsupported_on_device
// (unsupported input for the device sort), and the CUDA callers raise an error.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "../../portable_int128.h"
#include "../common/traj_common.h"

#if !defined(__CUDA_ARCH__)
#include <algorithm>
#if defined(_LIBCPP_VERSION)
#include <vector>
#endif
#endif

#if !defined(__CUDA_ARCH__) && (defined(__SSE2__) || defined(_M_X64))
#include <emmintrin.h>
#define TNX_TRAJ_HOST_ORDER_SSE2 1
#endif

namespace tnx_traj::curve::host_order {

// One element of the sequence to order. The key is compared with the binary64 relation
// key_a < key_b (false when either is NaN). The index is carried along and never read.
struct OrderSlot {
    double key;
    int64_t index;
};
static_assert(sizeof(OrderSlot) == 16, "OrderSlot is 16 bytes");
static_assert(alignof(OrderSlot) == 8, "OrderSlot is 8-byte aligned");
static_assert(offsetof(OrderSlot, key) == 0 && offsetof(OrderSlot, index) == 8,
              "OrderSlot layout: key at byte 0, index at byte 8");

// Result of order_slots_status.
enum class OrderStatus : int {
    ok = 0,                     // the slots hold the order of the library sort
    invalid_argument = 1,       // n < 0, slots == nullptr with n > 0, or n above 2^40
    outside_array = 3,          // the library call reads outside its array on these keys
    unsupported_on_device = 4,  // device only: a range reached the depth limit, which the
                                // device sort does not support
};

namespace internal {

constexpr int64_t k_small_range = 16;                 // ranges up to this size are not split
constexpr int64_t k_largest_count = int64_t{1} << 40;  // supported maximum of n
constexpr int k_pending_capacity = 80;                 // 2 * floor(log2(2^40)) pending ranges
constexpr int64_t k_mask_width = 64;                   // slots examined per stop mask
constexpr uint16_t k_flag_equivalent = 0x100;          // pending range: all keys equivalent
constexpr uint16_t k_flag_prepared = 0x200;            // pending range: first level already applied
constexpr int k_move_batch = 16;   // GPU thread: slots moved per batch, loads before stores

// The bit pattern of a binary64 value (a register move, no arithmetic).
TNX_TRAJ_HD int64_t bits_of(double x) {
#if defined(__CUDA_ARCH__)
    return __double_as_longlong(x);
#else
    int64_t v;
#if defined(_MSC_VER)
    std::memcpy(&v, &x, sizeof v);
#else
    __builtin_memcpy(&v, &x, sizeof v);
#endif
    return v;
#endif
}

// Comparison policies. Both compare Order::of(a) < Order::of(b).
// ValueOrder: the binary64 keys themselves (every input).
struct ValueOrder {
    using Key = double;
    static constexpr bool by_value = true;
    TNX_TRAJ_HD static Key of(const OrderSlot& s) { return s.key; }
};
// ImageOrder: a signed integer image of the key that is strictly increasing in the key on all
// values that are not NaN and maps -0 and +0 to the same image, so that for keys without NaN
// image(a) < image(b) exactly when a < b. Patterns with the sign bit clear keep their value
// (larger magnitude, larger image); patterns with the sign bit set map to INT64_MIN - v,
// which reverses their order, sends -0 to 0 and every other negative value below 0.
struct ImageOrder {
    using Key = int64_t;
    static constexpr bool by_value = false;
    TNX_TRAJ_HD static Key of(const OrderSlot& s) {
        const int64_t v = bits_of(s.key);
        return v >= 0 ? v
                      : static_cast<int64_t>(static_cast<uint64_t>(INT64_MIN) - static_cast<uint64_t>(v));
    }
};

TNX_TRAJ_HD int floor_log2_of(int64_t n) {
    int r = 0;
    while (n > 1) {
        n >>= 1;
        ++r;
    }
    return r;
}

// Position of the lowest / highest set bit of a non-zero word.
TNX_TRAJ_HD int lowest_set(uint64_t m) {
#if defined(__CUDA_ARCH__)
    return __ffsll(static_cast<long long>(m)) - 1;
#elif defined(_MSC_VER)
    return tnx_wide::count_trailing_zeros64(m);
#else
    return __builtin_ctzll(m);
#endif
}
TNX_TRAJ_HD int highest_set(uint64_t m) {
#if defined(__CUDA_ARCH__)
    return 63 - __clzll(static_cast<long long>(m));
#elif defined(_MSC_VER)
    return 63 - tnx_wide::count_leading_zeros64(m);
#else
    return 63 - __builtin_clzll(m);
#endif
}

// Slots move as whole 16-byte records; no arithmetic ever touches a key, so NaN payloads
// and signaling NaNs keep their bits.
TNX_TRAJ_HD void exchange_slots(OrderSlot* a, OrderSlot* b) {
    const OrderSlot t = *a;
    *a = *b;
    *b = t;
}

// Reverses s[lo .. hi). Pairs move in batches with all loads before the stores, so that a
// single GPU thread keeps several loads in flight.
TNX_TRAJ_HD void reverse_slots(OrderSlot* s, int64_t lo, int64_t hi) {
#if defined(__CUDA_ARCH__)
    while (hi - lo >= 2 * k_move_batch) {
        OrderSlot a[k_move_batch], b[k_move_batch];
#pragma unroll
        for (int k = 0; k < k_move_batch; ++k) {
            a[k] = s[lo + k];
            b[k] = s[hi - 1 - k];
        }
#pragma unroll
        for (int k = 0; k < k_move_batch; ++k) {
            s[lo + k] = b[k];
            s[hi - 1 - k] = a[k];
        }
        lo += k_move_batch;
        hi -= k_move_batch;
    }
#endif
    while (lo + 1 < hi) {
        --hi;
        exchange_slots(s + lo, s + hi);
        ++lo;
    }
}

// Exchanges a[t] with b[t] for t < count (the two blocks do not overlap).
TNX_TRAJ_HD void exchange_blocks(OrderSlot* a, OrderSlot* b, int64_t count) {
    int64_t t = 0;
#if defined(__CUDA_ARCH__)
    for (; t + k_move_batch <= count; t += k_move_batch) {
        OrderSlot x[k_move_batch], y[k_move_batch];
#pragma unroll
        for (int k = 0; k < k_move_batch; ++k) {
            x[k] = a[t + k];
            y[k] = b[t + k];
        }
#pragma unroll
        for (int k = 0; k < k_move_batch; ++k) {
            a[t + k] = y[k];
            b[t + k] = x[k];
        }
    }
#endif
    for (; t < count; ++t) exchange_slots(a + t, b + t);
}

// Bit i (i < 64) set when !(key_i < pivot): slot i stops the upward scan.
template <class Order>
TNX_TRAJ_HD uint64_t up_stop_mask(const OrderSlot* s, typename Order::Key pivot) {
    uint64_t m = 0;
#if defined(TNX_TRAJ_HOST_ORDER_SSE2)
    if constexpr (Order::by_value) {
        const __m128d p = _mm_set1_pd(pivot);
        for (int i = 0; i < 64; i += 4) {
            const __m128d k01 = _mm_loadh_pd(_mm_load_sd(&s[i].key), &s[i + 1].key);
            const __m128d k23 = _mm_loadh_pd(_mm_load_sd(&s[i + 2].key), &s[i + 3].key);
            const uint64_t b = static_cast<uint64_t>(_mm_movemask_pd(_mm_cmpnlt_pd(k01, p))) |
                               (static_cast<uint64_t>(_mm_movemask_pd(_mm_cmpnlt_pd(k23, p))) << 2);
            m |= b << i;
        }
        return m;
    }
#endif
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int i = 0; i < 64; ++i) m |= static_cast<uint64_t>(!(Order::of(s[i]) < pivot)) << i;
    return m;
}

// Bit i (i < 64) set when !(pivot < key_i): slot i stops the downward scan.
template <class Order>
TNX_TRAJ_HD uint64_t down_stop_mask(const OrderSlot* s, typename Order::Key pivot) {
    uint64_t m = 0;
#if defined(TNX_TRAJ_HOST_ORDER_SSE2)
    if constexpr (Order::by_value) {
        const __m128d p = _mm_set1_pd(pivot);
        for (int i = 0; i < 64; i += 4) {
            const __m128d k01 = _mm_loadh_pd(_mm_load_sd(&s[i].key), &s[i + 1].key);
            const __m128d k23 = _mm_loadh_pd(_mm_load_sd(&s[i + 2].key), &s[i + 3].key);
            const uint64_t b = static_cast<uint64_t>(_mm_movemask_pd(_mm_cmpnlt_pd(p, k01))) |
                               (static_cast<uint64_t>(_mm_movemask_pd(_mm_cmpnlt_pd(p, k23))) << 2);
            m |= b << i;
        }
        return m;
    }
#endif
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int i = 0; i < 64; ++i) m |= static_cast<uint64_t>(!(pivot < Order::of(s[i]))) << i;
    return m;
}

// Both stop masks of s[0 .. count), count <= 64.
template <class Order>
TNX_TRAJ_HD void stop_masks(const OrderSlot* s, int count, typename Order::Key pivot, uint64_t& up,
                            uint64_t& down) {
    uint64_t u = 0, d = 0;
    int i = 0;
#if defined(TNX_TRAJ_HOST_ORDER_SSE2)
    if constexpr (Order::by_value) {
        const __m128d p = _mm_set1_pd(pivot);
        for (; i + 2 <= count; i += 2) {
            const __m128d k = _mm_loadh_pd(_mm_load_sd(&s[i].key), &s[i + 1].key);
            u |= static_cast<uint64_t>(_mm_movemask_pd(_mm_cmpnlt_pd(k, p))) << i;
            d |= static_cast<uint64_t>(_mm_movemask_pd(_mm_cmpnlt_pd(p, k))) << i;
        }
    }
#endif
#if defined(__CUDA_ARCH__)
    for (; i + 8 <= count; i += 8) {
        typename Order::Key x[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) x[k] = Order::of(s[i + k]);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            u |= static_cast<uint64_t>(!(x[k] < pivot)) << (i + k);
            d |= static_cast<uint64_t>(!(pivot < x[k])) << (i + k);
        }
    }
#endif
    for (; i < count; ++i) {
        const typename Order::Key x = Order::of(s[i]);
        u |= static_cast<uint64_t>(!(x < pivot)) << i;
        d |= static_cast<uint64_t>(!(pivot < x)) << i;
    }
    up = u;
    down = d;
}

// Moves the median of the candidates at positions a, b, c to position dst, choosing with
// the same comparisons as the library. Returns true when all three comparisons made were
// false (for NaN-free keys: key[a] >= key[b] >= key[c]).
template <class Order>
TNX_TRAJ_HD bool pivot_to_front(OrderSlot* s, int64_t dst, int64_t a, int64_t b, int64_t c) {
    const typename Order::Key ka = Order::of(s[a]), kb = Order::of(s[b]), kc = Order::of(s[c]);
    int64_t pick;
    bool all_false = false;
    if (ka < kb) {
        if (kb < kc) pick = b;
        else if (ka < kc) pick = c;
        else pick = a;
    } else if (ka < kc) {
        pick = a;
    } else if (kb < kc) {
        pick = c;
    } else {
        pick = b;
        all_false = true;
    }
    exchange_slots(s + dst, s + pick);
    return all_false;
}

// Last part of a partition. Every slot of the window [wl, wr) (fewer than 192 slots) still
// holds the value it had when the partition started; the slot at wl - 1 stops a downward
// scan and the slot at wr stops an upward scan. last_r is the upper slot of the last
// exchange so far (the end of the range when there was none). Returns the cut.
template <class Order>
TNX_TRAJ_HD int64_t finish_split(OrderSlot* s, typename Order::Key pivot, int64_t wl, int64_t wr,
                                 int64_t last_r) {
    const int width = static_cast<int>(wr - wl);
    uint64_t up0 = 0, up1 = 0, up2 = 0, dn0 = 0, dn1 = 0, dn2 = 0;
    stop_masks<Order>(s + wl, width < 64 ? width : 64, pivot, up0, dn0);
    if (width > 64) stop_masks<Order>(s + wl + 64, width < 128 ? width - 64 : 64, pivot, up1, dn1);
    if (width > 128) stop_masks<Order>(s + wl + 128, width - 128, pivot, up2, dn2);
    for (;;) {
        int64_t lo_pos = wr;   // next up stop (wr when none is left in the window)
        if (up0) lo_pos = wl + lowest_set(up0);
        else if (up1) lo_pos = wl + 64 + lowest_set(up1);
        else if (up2) lo_pos = wl + 128 + lowest_set(up2);
        int64_t hi_pos = wl - 1;   // next down stop (wl - 1 when none is left)
        if (dn2) hi_pos = wl + 128 + highest_set(dn2);
        else if (dn1) hi_pos = wl + 64 + highest_set(dn1);
        else if (dn0) hi_pos = wl + highest_set(dn0);
        if (!(lo_pos < hi_pos)) return lo_pos < last_r ? lo_pos : last_r;
        exchange_slots(s + lo_pos, s + hi_pos);
        last_r = hi_pos;
        if (up0) up0 &= up0 - 1;
        else if (up1) up1 &= up1 - 1;
        else up2 &= up2 - 1;
        const int64_t off = hi_pos - wl;
        if (off >= 128) dn2 ^= uint64_t{1} << (off - 128);
        else if (off >= 64) dn1 ^= uint64_t{1} << (off - 64);
        else dn0 ^= uint64_t{1} << off;
    }
}

// Partition of s[f .. l) (more than 16 slots) with the pivot at s[f], with the result of
// the library's two-sided scan. Returns the cut, or -1 if the upward scan would leave the
// range (impossible after pivot_to_front; kept as a guard).
template <class Order>
TNX_TRAJ_HD int64_t split_range(OrderSlot* s, int64_t f, int64_t l) {
    const typename Order::Key pivot = Order::of(s[f]);
    int64_t lo = f + 1, hi = l;   // slots not examined yet: [lo, hi)
    uint64_t up = 0, dn = 0;      // pending stops of the current lower / upper block
    int64_t up_base = lo, dn_base = hi;
    int64_t last_r = l;
    for (;;) {
        if (up == 0) {
            if (hi - lo < k_mask_width) break;
            up = up_stop_mask<Order>(s + lo, pivot);
            up_base = lo;
            lo += k_mask_width;
            continue;
        }
        if (dn == 0) {
            if (hi - lo < k_mask_width) break;
            dn_base = hi - k_mask_width;
            dn = down_stop_mask<Order>(s + dn_base, pivot);
            hi = dn_base;
            continue;
        }
#if defined(__CUDA_ARCH__)
        // Four pairs at a time (distinct slots), loads first: several loads in flight.
        while (__popcll(up) >= 4 && __popcll(dn) >= 4) {
            int64_t i[4], j[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                i[k] = up_base + lowest_set(up);
                up &= up - 1;
                const int bit = highest_set(dn);
                j[k] = dn_base + bit;
                dn ^= uint64_t{1} << bit;
            }
            OrderSlot x[4], y[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                x[k] = s[i[k]];
                y[k] = s[j[k]];
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                s[i[k]] = y[k];
                s[j[k]] = x[k];
            }
            last_r = j[3];
        }
#endif
        while (up != 0 && dn != 0) {
            const int64_t i = up_base + lowest_set(up);
            const int bit = highest_set(dn);
            const int64_t j = dn_base + bit;
            exchange_slots(s + i, s + j);
            up &= up - 1;
            dn ^= uint64_t{1} << bit;
            last_r = j;
        }
    }
    const int64_t wl = up ? up_base + lowest_set(up) : lo;
    const int64_t wr = dn ? dn_base + highest_set(dn) + 1 : hi;
    const int64_t cut = finish_split<Order>(s, pivot, wl, wr, last_r);
    return cut < l ? cut : -1;
}

// The binary64 comparison of the library call, for the host's library calls.
struct SlotKeyLess {
    bool operator()(const OrderSlot& a, const OrderSlot& b) const { return a.key < b.key; }
};

// True when every key of s[f .. l) is equivalent to the key of s[f] (neither is less).
template <class Order>
TNX_TRAJ_HD bool all_equivalent(const OrderSlot* s, int64_t f, int64_t l) {
    const typename Order::Key p = Order::of(s[f]);
    int64_t i = f + 1;
    for (; i + 16 <= l; i += 16) {
        bool differ = false;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int k = 0; k < 16; ++k) {
            const typename Order::Key x = Order::of(s[i + k]);
            differ = differ | (x < p) | (p < x);
        }
        if (differ) return false;
    }
    for (; i < l; ++i) {
        const typename Order::Key x = Order::of(s[i]);
        if ((x < p) | (p < x)) return false;
    }
    return true;
}

// Two partition levels of a range of m >= 34 slots whose keys are all equivalent, in one
// pass. One level on [f, l) exchanges s[f] with the middle slot, reverses [f + 1, l) and
// cuts at f + ceil(m/2); applying it to [f, l) and then to both halves moves the block
// [mid + 1, l) to [f + 1, c), the block [f + 1, mid) to [c + 1, l) and four single slots,
// where mid = f + floor(m/2) and c = f + ceil(m/2).
TNX_TRAJ_HD void equivalent_two_levels(OrderSlot* s, int64_t f, int64_t l) {
    const int64_t m = l - f;
    const int64_t half = m / 2;
    const int64_t mid = f + half, c = l - half;
    const OrderSlot first = s[f];
    OrderSlot middle;
    if ((m & 1) == 0) {   // blocks of equal size: exchange them pairwise
        middle = s[mid];
        exchange_blocks(s + f + 1, s + mid + 1, half - 1);
    } else {              // the upper block is one slot longer: rotate with a carried slot
        OrderSlot carry = s[mid + 1];
        int64_t t = 0;
#if defined(__CUDA_ARCH__)
        for (; t + k_move_batch < half; t += k_move_batch) {   // k_move_batch steps at once
            OrderSlot low[k_move_batch], upper[k_move_batch];
#pragma unroll
            for (int k = 0; k < k_move_batch; ++k) {
                low[k] = s[f + 1 + t + k];
                upper[k] = s[mid + 2 + t + k];
            }
            s[f + 1 + t] = carry;
#pragma unroll
            for (int k = 1; k < k_move_batch; ++k) s[f + 1 + t + k] = upper[k - 1];
#pragma unroll
            for (int k = 0; k < k_move_batch; ++k) s[mid + 2 + t + k] = low[k];
            carry = upper[k_move_batch - 1];
        }
#endif
        for (; t + 1 < half; ++t) {
            const OrderSlot low = s[f + 1 + t];
            s[f + 1 + t] = carry;
            carry = s[mid + 2 + t];
            s[mid + 2 + t] = low;
        }
        middle = s[mid];
        s[mid] = carry;
    }
    const int64_t q_low = c - (c - f) / 2;   // where the lower half's first-level exchange ends
    const int64_t q_high = l - (l - c) / 2;  // the same for the upper half
    s[f] = s[q_low];
    s[q_low] = middle;
    s[c] = s[q_high];
    s[q_high] = first;
}

// Stable order of a final range of at most 16 slots (NaN-free keys only). On the host,
// insertion when there are few descents, otherwise each slot goes straight to its stable
// rank #{j < i : !(k_i < k_j)} + #{j > i : k_j < k_i}; on the device always by rank.
template <class Order>
TNX_TRAJ_HD void small_stable_order(OrderSlot* r, int64_t count) {
    const int m = static_cast<int>(count);
#if !defined(__CUDA_ARCH__)
    int descents = 0;
    for (int i = 1; i < m; ++i) descents += static_cast<int>(Order::of(r[i]) < Order::of(r[i - 1]));
    if (descents == 0) return;
    if (descents > 2) {
        int rank[k_small_range];
        for (int i = 0; i < m; ++i) rank[i] = 0;
        for (int i = 1; i < m; ++i) {
            const typename Order::Key ki = Order::of(r[i]);
            int ri = 0;
            for (int j = 0; j < i; ++j) {
                const int before = static_cast<int>(ki < Order::of(r[j]));
                rank[j] += before;
                ri += 1 - before;
            }
            rank[i] += ri;
        }
        OrderSlot tmp[k_small_range];
        for (int i = 0; i < m; ++i) tmp[rank[i]] = r[i];
        for (int i = 0; i < m; ++i) r[i] = tmp[i];
        return;
    }
    for (int i = 1; i < m; ++i) {
        const typename Order::Key ki = Order::of(r[i]);
        if (!(ki < Order::of(r[i - 1]))) continue;
        const OrderSlot v = r[i];
        int j = i;
        do {
            r[j] = r[j - 1];
            --j;
        } while (j > 0 && ki < Order::of(r[j - 1]));
        r[j] = v;
    }
#else
    // One GPU thread: hold the whole range in registers (all loads issued together), rank it
    // there and store every slot once at its rank.
    OrderSlot v[k_small_range];
    typename Order::Key key[k_small_range];
    int rank[k_small_range];
#pragma unroll
    for (int i = 0; i < k_small_range; ++i) {
        rank[i] = 0;
        if (i < m) v[i] = r[i];
    }
#pragma unroll
    for (int i = 0; i < k_small_range; ++i) key[i] = i < m ? Order::of(v[i]) : typename Order::Key(0);
    bool in_order = true;
#pragma unroll
    for (int i = 1; i < k_small_range; ++i)
        if (i < m) in_order = in_order & !(key[i] < key[i - 1]);
    if (in_order) return;
#pragma unroll
    for (int i = 1; i < k_small_range; ++i) {
#pragma unroll
        for (int j = 0; j < i; ++j) {
            if (i < m) {
                const int before = static_cast<int>(key[i] < key[j]);
                rank[j] += before;
                rank[i] += 1 - before;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < k_small_range; ++i)
        if (i < m) r[rank[i]] = v[i];
#endif
}

// The insertion pass of the library over the whole array, step for step (used when some
// key is a NaN). Returns false exactly where the pass would compare with the slot before s[0].
TNX_TRAJ_HD bool insertion_pass(OrderSlot* s, int64_t n) {
    const int64_t first_part = n < k_small_range ? n : k_small_range;
    for (int64_t i = 1; i < first_part; ++i) {
        const OrderSlot v = s[i];
        if (v.key < s[0].key) {
            for (int64_t j = i; j > 0; --j) s[j] = s[j - 1];
            s[0] = v;
        } else {
            int64_t j = i;
            while (v.key < s[j - 1].key) {
                s[j] = s[j - 1];
                --j;
            }
            s[j] = v;
        }
    }
    for (int64_t i = first_part; i < n; ++i) {
        const OrderSlot v = s[i];
        int64_t j = i;
        while (v.key < s[j - 1].key) {
            s[j] = s[j - 1];
            --j;
            if (j == 0) return false;
        }
        s[j] = v;
    }
    return true;
}

// The partition procedure with an explicit stack of pending lower ranges (the library
// finishes the upper part of a split before the lower part). weak_order: no key is a NaN.
// library_heap_step (host only): a range on which the depth allowance runs out is sorted
// with std::make_heap and std::sort_heap; without it such a range ends the call with
// unsupported_on_device.
template <bool weak_order, bool library_heap_step, class Order>
TNX_TRAJ_HD OrderStatus order_by_partitions(OrderSlot* s, int64_t n) {
    static_assert(!library_heap_step || Order::by_value, "the library step compares the keys");
    int64_t pending_begin[k_pending_capacity];
    uint16_t pending_state[k_pending_capacity];   // depth allowance | flags
    int top = 0;
    int64_t f = 0, l = n;
    int depth = 2 * floor_log2_of(n);
    bool equivalent = false, prepared = false;
    for (;;) {
        while (l - f > k_small_range) {
            if (depth == 0) {
#if !defined(__CUDA_ARCH__)
                if constexpr (library_heap_step) {
                    std::make_heap(s + f, s + l, SlotKeyLess{});
                    std::sort_heap(s + f, s + l, SlotKeyLess{});
                    break;
                }
#endif
                return OrderStatus::unsupported_on_device;
            }
            --depth;
            const int64_t m = l - f;
            const int64_t mid = f + m / 2;
            int64_t cut = f + (m + 1) / 2;   // the cut of a range of equivalent keys
            bool halves_prepared = false;
            if (!equivalent) {
                const bool all_false = pivot_to_front<Order>(s, f, f + 1, mid, l - 1);
                if (weak_order && all_false && all_equivalent<Order>(s, f, l)) {
                    equivalent = true;
                    exchange_slots(s + f, s + mid);   // undo the median exchange; redone below
                } else {
                    cut = split_range<Order>(s, f, l);
                    if (cut < 0) return OrderStatus::outside_array;
                }
            }
            if (equivalent) {
                if (prepared) {
                    prepared = false;   // this level was applied by the parent's two-level pass
                } else if (depth >= 1 && m / 2 > k_small_range) {
                    equivalent_two_levels(s, f, l);
                    halves_prepared = true;
                } else {
                    exchange_slots(s + f, s + mid);
                    reverse_slots(s, f + 1, l);
                }
            }
            if (top == k_pending_capacity) return OrderStatus::invalid_argument;   // unreachable: one entry per level
            pending_begin[top] = f;
            pending_state[top] = static_cast<uint16_t>(depth | (equivalent ? k_flag_equivalent : 0) |
                                                       (halves_prepared ? k_flag_prepared : 0));
            ++top;
            f = cut;
            prepared = halves_prepared;
        }
        if (weak_order && !equivalent && l - f <= k_small_range) small_stable_order<Order>(s + f, l - f);
        if (top == 0) break;
        --top;
        l = f;
        f = pending_begin[top];
        depth = pending_state[top] & 0xFF;
        equivalent = (pending_state[top] & k_flag_equivalent) != 0;
        prepared = (pending_state[top] & k_flag_prepared) != 0;
    }
    if (weak_order || insertion_pass(s, n)) return OrderStatus::ok;
    return OrderStatus::outside_array;
}

// 1 when the keys are strictly increasing, 2 when strictly decreasing, 0 otherwise. Either
// chain implies that no key is a NaN and that all keys are distinct.
template <class Order>
TNX_TRAJ_HD int monotone_kind(const OrderSlot* s, int64_t n) {
    bool rising = true, falling = true;
    int64_t i = 1;
    for (; i + 16 <= n && (rising || falling); i += 16) {
#if defined(__CUDA_ARCH__)
        typename Order::Key k[17];
#pragma unroll
        for (int t = 0; t < 17; ++t) k[t] = Order::of(s[i - 1 + t]);
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            rising = rising & (k[t] < k[t + 1]);
            falling = falling & (k[t + 1] < k[t]);
        }
#else
        if (!falling) {
            for (int t = 0; t < 16; ++t) rising = rising & (Order::of(s[i + t - 1]) < Order::of(s[i + t]));
        } else if (!rising) {
            for (int t = 0; t < 16; ++t) falling = falling & (Order::of(s[i + t]) < Order::of(s[i + t - 1]));
        } else {
            for (int t = 0; t < 16; ++t) {
                const typename Order::Key a = Order::of(s[i + t - 1]), b = Order::of(s[i + t]);
                rising = rising & (a < b);
                falling = falling & (b < a);
            }
        }
#endif
    }
    for (; i < n && (rising || falling); ++i) {
        const typename Order::Key a = Order::of(s[i - 1]), b = Order::of(s[i]);
        rising = rising & (a < b);
        falling = falling & (b < a);
    }
    return rising ? 1 : (falling ? 2 : 0);
}

// True when no key is a NaN.
TNX_TRAJ_HD bool all_keys_ordered(const OrderSlot* s, int64_t n) {
    int64_t i = 0;
    bool ordered = true;
#if defined(__CUDA_ARCH__)
    // A NaN is exactly a pattern whose magnitude bits exceed those of infinity.
    for (; i + 16 <= n; i += 16) {
        uint64_t worst = 0;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const uint64_t mag = static_cast<uint64_t>(bits_of(s[i + k].key)) & 0x7FFFFFFFFFFFFFFFull;
            worst = mag > worst ? mag : worst;
        }
        ordered = ordered & (worst <= 0x7FF0000000000000ull);
    }
    for (; i < n; ++i)
        ordered = ordered & ((static_cast<uint64_t>(bits_of(s[i].key)) & 0x7FFFFFFFFFFFFFFFull) <= 0x7FF0000000000000ull);
#else
#if defined(TNX_TRAJ_HOST_ORDER_SSE2)
    // Every value except a NaN compares below 1 or above 0.
    const __m128d one = _mm_set1_pd(1.0), zero = _mm_setzero_pd();
    __m128d acc = _mm_castsi128_pd(_mm_set1_epi32(-1));
    for (; i + 2 <= n; i += 2) {
        const __m128d k = _mm_loadh_pd(_mm_load_sd(&s[i].key), &s[i + 1].key);
        acc = _mm_and_pd(acc, _mm_or_pd(_mm_cmplt_pd(k, one), _mm_cmplt_pd(zero, k)));
    }
    ordered = _mm_movemask_pd(acc) == 3;
#endif
    for (; i < n; ++i) {
        const double x = s[i].key;
        ordered = ordered & ((x < 1.0) | (0.0 < x));
    }
#endif
    return ordered;
}

// The whole routine. library_heap_step selects the host's depth-limit step; without it
// (the device form, which a host build can also evaluate) a range that reaches the depth
// limit returns unsupported_on_device. On the device NaN-free keys are compared through
// ImageOrder, which makes the same decisions as ValueOrder.
template <bool library_heap_step>
TNX_TRAJ_HD OrderStatus order_slots(OrderSlot* slots, int64_t n) {
    if (n < 0) return OrderStatus::invalid_argument;
    if (n == 0) return OrderStatus::ok;
    if (slots == nullptr) return OrderStatus::invalid_argument;
    if (n == 1) return OrderStatus::ok;
    if (n > k_largest_count) return OrderStatus::invalid_argument;
#if defined(__CUDA_ARCH__)
    if (!all_keys_ordered(slots, n)) return order_by_partitions<false, false, ValueOrder>(slots, n);
    const int kind = monotone_kind<ImageOrder>(slots, n);
    if (kind == 1) return OrderStatus::ok;
    if (kind == 2) {
        reverse_slots(slots, 0, n);
        return OrderStatus::ok;
    }
    return order_by_partitions<true, false, ImageOrder>(slots, n);
#elif defined(_LIBCPP_VERSION)
    // Apple libc++ has a different permutation of equal keys. Keep the
    // device depth-limit check for host simulations of the CUDA contract.
    if constexpr (!library_heap_step) {
        std::vector<OrderSlot> probe(slots, slots + n);
        const auto status = all_keys_ordered(slots, n)
            ? order_by_partitions<true, false, ValueOrder>(probe.data(), n)
            : order_by_partitions<false, false, ValueOrder>(probe.data(), n);
        if (status != OrderStatus::ok) return status;
    }
    // Sort indices just as curve_projection.cpp does. libc++ changes its
    // insertion sort threshold depending on the value type.
    std::vector<int64_t> order(n);
    for (int64_t i = 0; i < n; ++i) order[i] = i;
    std::sort(order.data(), order.data() + n,
              [slots](int64_t a, int64_t b) { return slots[a].key < slots[b].key; });
    std::vector<OrderSlot> copy(slots, slots + n);
    for (int64_t i = 0; i < n; ++i) slots[i] = copy[order[i]];
    return OrderStatus::ok;
#else
    const int kind = monotone_kind<ValueOrder>(slots, n);
    if (kind == 1) return OrderStatus::ok;
    if (kind == 2) {
        reverse_slots(slots, 0, n);
        return OrderStatus::ok;
    }
    return all_keys_ordered(slots, n) ? order_by_partitions<true, library_heap_step, ValueOrder>(slots, n)
                                      : order_by_partitions<false, library_heap_step, ValueOrder>(slots, n);
#endif
}

}  // namespace internal

// Reorders slots[0..n) into the order that the host library sort gives: on return ok,
// slot r holds the input slot that the library places at position r, bit for bit.
// Otherwise the contents of slots are then arbitrary, and nothing outside slots[0..n) was
// accessed: invalid_argument when n < 0, when slots == nullptr and n > 0 or when n exceeds
// the supported maximum; outside_array on an input on which the library call reads outside
// its index array; on the device, unsupported_on_device when a range reaches the depth
// limit (unsupported input for the device sort).
// Host and device; on the device it is called by one thread.
TNX_TRAJ_HD OrderStatus order_slots_status(OrderSlot* slots, int64_t n) {
#if defined(__CUDA_ARCH__)
    return internal::order_slots<false>(slots, n);
#else
    return internal::order_slots<true>(slots, n);
#endif
}

// order_slots_status(slots, n) == OrderStatus::ok.
TNX_TRAJ_HD bool order_slots_as_host(OrderSlot* slots, int64_t n) {
    return order_slots_status(slots, n) == OrderStatus::ok;
}

}  // namespace tnx_traj::curve::host_order
