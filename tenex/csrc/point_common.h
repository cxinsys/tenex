#pragma once
// Shared POINT count arithmetic and permutation streams for native host and CUDA execution.
#if defined(__CUDACC__)
#define TNX_POINT_HD __host__ __device__ __forceinline__
#else
#define TNX_POINT_HD inline
#endif
static const uint64_t MASK62 = (1ULL << 62) - 1;
static const unsigned EMPTY_KEY = 0xFFFFFFFFu;

// ------------------------------------------------------------------------------------------------ host arithmetic
// (a * b) >> 126 for a, b < 2^128 with a * b < 2^254
static inline u128 mul_shr126(u128 a, u128 b) {
    uint64_t a0 = (uint64_t)a, a1 = (uint64_t)(a >> 64), b0 = (uint64_t)b, b1 = (uint64_t)(b >> 64);
    u128 p00 = (u128)a0 * b0, p01 = (u128)a0 * b1, p10 = (u128)a1 * b0, p11 = (u128)a1 * b1;
    u128 mid = p01 + p10;
    u128 mid_carry = (mid < p01) ? ((u128)1 << 64) : 0;
    u128 lo = p00 + (mid << 64);
    u128 c1 = (lo < p00) ? 1 : 0;
    u128 hi = p11 + (mid >> 64) + mid_carry + c1;
    return (hi << 2) | (lo >> 126);
}

static inline int bitlen128(u128 v) {
    uint64_t h = (uint64_t)(v >> 64), l = (uint64_t)v;
    if (h) return 128 - tnx_wide::count_leading_zeros64(h);
    if (l) return 64 - tnx_wide::count_leading_zeros64(l);
    return 0;
}

// correctly rounded double of log2(c) for an integer c >= 1 (integer squaring algorithm, 120 fraction bits)
double cr_log2_u64(uint64_t c) {
    if (c <= 1) return 0.0;
    int e = 63 - tnx_wide::count_leading_zeros64(c);
    if ((c & (c - 1)) == 0) return (double)e;
    u128 y = ((u128)c) << (126 - e);  // c / 2^e in (1, 2), Q2.126
    const int NB = 120;
    u128 f = 0;
    for (int i = 0; i < NB; i++) {
        y = mul_shr126(y, y);
        f <<= 1;
        if (y >> 127) {
            y >>= 1;
            f |= 1;
        }
    }
    u128 V = ((u128)e << NB) + f;
    int drop = bitlen128(V) - 53;
    u128 mant = V >> drop;
    u128 rem = V & (((u128)1 << drop) - 1);
    u128 half = (u128)1 << (drop - 1);
    if (rem > half || (rem == half && (mant & 1))) mant += 1;
    return std::ldexp((double)(uint64_t)mant, drop - NB);
}

int table_shift(int64_t L) {
    double lg = std::max(cr_log2_u64((uint64_t)std::max<int64_t>(L, 2)), 1.0);
    double v = (double)L * lg + 2.0;
    int k = 0;
    while (std::ldexp(1.0, k) < v) k++;  // k = ceil(log2(v))
    return 61 - k;
}

// table[c] = c * (the sum of rint(log2(p) * 2^shift) over the prime factors p of c, with multiplicity). A sum of
// table entries is the sum over the primes of (an integer exponent) * rint(log2(p) * 2^shift), and two sums of
// c log2(c) that are equal mathematically have the same exponent of every prime (the logarithms of the primes are
// linearly independent over the rationals), so they are equal integers: ties are exact.
std::vector<int64_t> host_table(int64_t L, int shift) {
    TORCH_CHECK(L < ((int64_t)1 << 32), "POINT takes fewer than 2^32 samples");
    std::vector<int64_t> t(L + 1, 0);
    if (L < 2) return t;
    const double sc = std::ldexp(1.0, shift);
    std::vector<uint32_t> factor(L + 1, 0);  // the smallest prime factor
    std::vector<int64_t> lg(L + 1, 0);       // the sum of rint(log2(p) * 2^shift) over the prime factors
    for (int64_t c = 2; c <= L; c++) {
        if (factor[c] == 0) {
            for (int64_t j = c; j <= L; j += c)
                if (factor[j] == 0) factor[j] = (uint32_t)c;
            lg[c] = (int64_t)std::nearbyint(cr_log2_u64((uint64_t)c) * sc);
        } else {
            lg[c] = lg[c / factor[c]] + lg[factor[c]];
        }
        t[c] = c * lg[c];
    }
    return t;
}

// numpy SeedSequence(entropy).generate_state(n_words64, uint64) for entropy words < 2^32 (pool size 4)
std::vector<uint64_t> seedseq_u64(const std::vector<uint64_t>& entropy_in, int n_words64) {
    std::vector<uint32_t> ent;
    for (uint64_t v : entropy_in) {
        if (v == 0) {
            ent.push_back(0);
            continue;
        }
        while (v) {
            ent.push_back((uint32_t)(v & 0xFFFFFFFFu));
            v >>= 32;
        }
    }
    const uint32_t INIT_A = 0x43b0d7e5u, MULT_A = 0x931e8875u, INIT_B = 0x8b51f9ddu, MULT_B = 0x58f38dedu;
    const uint32_t MIX_L = 0xca01f9ddu, MIX_R = 0x4973f715u;
    uint32_t hc = INIT_A;
    auto hashmix = [&](uint32_t v) {
        v ^= hc;
        hc *= MULT_A;
        v *= hc;
        v ^= v >> 16;
        return v;
    };
    auto mix = [&](uint32_t x, uint32_t y) {
        uint32_t r = MIX_L * x - MIX_R * y;
        r ^= r >> 16;
        return r;
    };
    uint32_t pool[4];
    for (int i = 0; i < 4; i++) pool[i] = hashmix(i < (int)ent.size() ? ent[i] : 0u);
    for (int s = 0; s < 4; s++)
        for (int d = 0; d < 4; d++)
            if (s != d) pool[d] = mix(pool[d], hashmix(pool[s]));
    for (size_t s = 4; s < ent.size(); s++)
        for (int d = 0; d < 4; d++) pool[d] = mix(pool[d], hashmix(ent[s]));
    std::vector<uint32_t> st(2 * n_words64);
    uint32_t hb = INIT_B;
    for (int i = 0; i < 2 * n_words64; i++) {
        uint32_t v = pool[i % 4];
        v ^= hb;
        hb *= MULT_B;
        v *= hb;
        v ^= v >> 16;
        st[i] = v;
    }
    std::vector<uint64_t> out(n_words64);
    for (int i = 0; i < n_words64; i++) out[i] = (uint64_t)st[2 * i] | ((uint64_t)st[2 * i + 1] << 32);
    return out;
}

uint64_t key_seed(const std::vector<uint64_t>& parts) { return seedseq_u64(parts, 1)[0] & MASK62; }

// numpy PCG64 (XSL-RR 128/64) seeded as default_rng(seed); random_interval and Generator.permutation(n)
struct Pcg64 {
    u128 state = 0, inc = 0;
    bool has32 = false;
    uint32_t u32 = 0;
    static u128 mult() { return ((u128)0x2360ED051FC65DA4ULL << 64) | (u128)0x4385DF649FCCF645ULL; }
    void step() { state = state * mult() + inc; }
    explicit Pcg64(uint64_t seed) {
        std::vector<uint64_t> v = seedseq_u64({seed}, 4);
        u128 s = ((u128)v[0] << 64) | v[1], i = ((u128)v[2] << 64) | v[3];
        state = 0;
        inc = (i << 1) | 1;
        step();
        state += s;
        step();
    }
    uint64_t next64() {
        step();
        uint64_t hi = (uint64_t)(state >> 64), lo = (uint64_t)state;
        unsigned rot = (unsigned)(hi >> 58);
        uint64_t x = hi ^ lo;
        return (x >> rot) | (x << ((64 - rot) & 63));
    }
    uint32_t next32() {
        if (has32) {
            has32 = false;
            return u32;
        }
        uint64_t n = next64();
        has32 = true;
        u32 = (uint32_t)(n >> 32);
        return (uint32_t)(n & 0xFFFFFFFFu);
    }
    uint64_t interval(uint64_t mx) {
        if (mx == 0) return 0;
        uint64_t mask = mx;
        mask |= mask >> 1;
        mask |= mask >> 2;
        mask |= mask >> 4;
        mask |= mask >> 8;
        mask |= mask >> 16;
        mask |= mask >> 32;
        uint64_t v;
        if (mx <= 0xFFFFFFFFULL) {
            while ((v = (next32() & mask)) > mx) {
            }
        } else {
            while ((v = (next64() & mask)) > mx) {
            }
        }
        return v;
    }
    void permutation(int64_t n, int* out) {
        for (int64_t i = 0; i < n; i++) out[i] = (int)i;
        for (int64_t i = n - 1; i >= 1; i--) {
            int64_t j = (int64_t)interval((uint64_t)i);
            std::swap(out[i], out[j]);
        }
    }
};

// ------------------------------------------------------------------------------------------------ keyed bijection
// rng='bijection' (no sort, no stored keys): row r of the stream with 64-bit key K is a permutation pi_r of [0, n).
// Every value is a pure function of (K, r, position), so any launch shape, chunking, number of GPUs and GPU model give
// the same bits. SplitMix64 outputs with state K: s(t) = mix64(K + t 0x9E3779B97F4A7C15), mix64 the Mix13 finalizer
// (Stafford 2011; Steele, Lea and Flood, OOPSLA 2014).
//  - n <= fy_max: Fisher-Yates (Durstenfeld) from i = n - 1 down to 1, j_i uniform in [0, i] by Lemire's bounded
//    method (ACM TOMACS 2019, rejection, unbiased) on u(i, 0), u(i, 1), ... with u(i, k) = mix64(K_r + (2^32 i + k
//    + 1) 0x9E3779B97F4A7C15) and K_r = s(r + 1): every j_i has its own counters, so all draws of a row are made in
//    parallel and only the swaps are sequential; O(n) per row, the row in shared memory.
//  - n > fy_max: keyed generalized Feistel network on Z_a x Z_c (Black and Rogaway, CT-RSA 2002), a = ceil(sqrt(n)),
//    c = ceil(n / a) (+1 when a and c are both odd, so that both parities are reachable), restricted to [0, n) by
//    cycle walking (apply the network again while the value is >= n; a c - n < 2a, so a walk is rare). The value
//    x = h c + l (h < a, l < c) passes `rounds` rounds; a round with moduli (mh, ml) maps (h, l) to
//    (l, (h + F(l)) mod mh) and swaps the moduli, F(l) = floor(mix64(l ^ k_i) mh / 2^64), round keys
//    k_i = s(r rounds + i + 1). One row costs O(n), a value at one position O(rounds).
static const int BIJ_MAX_ROUNDS = 32;
static const uint64_t BIJ_GAMMA = 0x9E3779B97F4A7C15ULL;

TNX_POINT_HD uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

TNX_POINT_HD uint64_t mulhi64(uint64_t x, uint64_t y) {
#ifdef __CUDA_ARCH__
    return __umul64hi(x, y);
#elif !TENEX_HAS_INT128
    return tnx_wide::multiply_high64(x, y);
#else
    return (uint64_t)(((unsigned __int128)x * y) >> 64);
#endif
}

TNX_POINT_HD uint64_t bij_round_key(uint64_t K, uint64_t row, int rounds, int i) {
    return mix64(K + (row * (uint64_t)rounds + (uint64_t)i + 1) * BIJ_GAMMA);
}

struct BijDom {
    uint32_t n, a, c;
    int rounds;
    int fy;  // 1: Fisher-Yates row (n <= fy_max)
};

static inline BijDom bij_dom(int64_t n, int rounds, int64_t fy_max) {
    TORCH_CHECK(n >= 1 && n < (1LL << 31), "bijection domain out of range");
    TORCH_CHECK(rounds >= 1 && rounds <= BIJ_MAX_ROUNDS, "bij_rounds out of range");
    uint64_t a = (uint64_t)std::sqrt((double)n);
    while (a * a < (uint64_t)n) a++;
    while (a > 1 && (a - 1) * (a - 1) >= (uint64_t)n) a--;
    uint64_t c = ((uint64_t)n + a - 1) / a;
    if ((a & 1) && (c & 1)) c++;
    TORCH_CHECK(fy_max <= 6144, "bij_fy_max above 6144 (Fisher-Yates rows use 8 n bytes of shared memory)");
    return BijDom{(uint32_t)n, (uint32_t)a, (uint32_t)c, rounds, n <= fy_max ? 1 : 0};
}

TNX_POINT_HD uint64_t fy_row_key(uint64_t K, uint64_t r) { return mix64(K + (r + 1) * BIJ_GAMMA); }

// j_i of Fisher-Yates step i (uniform in [0, i]) of the row with key Kr
TNX_POINT_HD uint32_t fy_draw(uint64_t Kr, uint32_t i) {
    const uint64_t s = (uint64_t)i + 1, base = (uint64_t)i << 32;
    uint64_t k = 0;
    uint64_t u = mix64(Kr + (base + (++k)) * BIJ_GAMMA);
    uint64_t lo = u * s, hi = mulhi64(u, s);
    if (lo < s) {
        uint64_t thr = (0ULL - s) % s;
        while (lo < thr) {
            u = mix64(Kr + (base + (++k)) * BIJ_GAMMA);
            lo = u * s;
            hi = mulhi64(u, s);
        }
    }
    return (uint32_t)hi;
}

// Fisher-Yates row r of [0, n) in p (host reference; p holds 0 .. n - 1 on entry)
static inline void fy_row_host(uint64_t K, uint64_t r, uint32_t n, int* p) {
    uint64_t Kr = fy_row_key(K, r);
    for (uint32_t i = n - 1; i >= 1; i--) {
        uint32_t j = fy_draw(Kr, i);
        int v = p[i];
        p[i] = p[j];
        p[j] = v;
    }
}

// one pass of the network on [0, a c)
TNX_POINT_HD uint32_t bij_net(uint32_t x, uint32_t a, uint32_t c, int rounds,
                                                     const uint64_t* k) {
    uint32_t h = x / c, l = x - h * c, mh = a, ml = c;
    for (int i = 0; i < rounds; i++) {
        uint32_t f = (uint32_t)mulhi64(mix64((uint64_t)l ^ k[i]), (uint64_t)mh);
        uint32_t t = h + f;
        if (t >= mh) t -= mh;
        h = l;
        l = t;
        uint32_t m = mh;
        mh = ml;
        ml = m;
    }
    return h * ml + l;
}

TNX_POINT_HD uint32_t bij_apply(uint32_t j, const BijDom& d, const uint64_t* k) {
    uint32_t y = bij_net(j, d.a, d.c, d.rounds, k);
    while (y >= d.n) y = bij_net(y, d.a, d.c, d.rounds, k);
    return y;
}

// inverse pass of the network: the rounds backwards, (h, l) of a round from (l, (h + F(l)) mod mh)
TNX_POINT_HD uint32_t bij_net_inv(uint32_t y, uint32_t a, uint32_t c, int rounds,
                                                         const uint64_t* k) {
    uint32_t mh = (rounds & 1) ? c : a, ml = (rounds & 1) ? a : c;  // moduli after the last round
    uint32_t h = y / ml, l = y - h * ml;
    for (int i = rounds - 1; i >= 0; i--) {
        const uint32_t pmh = ml, pml = mh;  // moduli before round i
        const uint32_t pl = h;
        const uint32_t f = (uint32_t)mulhi64(mix64((uint64_t)pl ^ k[i]), (uint64_t)pmh);
        h = l >= f ? l - f : l + pmh - f;
        l = pl;
        mh = pmh;
        ml = pml;
    }
    return h * ml + l;
}

// pi^-1(y) of a network row: cycle walking backwards (the first value of the backward orbit below n)
TNX_POINT_HD uint32_t bij_apply_inv(uint32_t y, const BijDom& d, const uint64_t* k) {
    uint32_t x = bij_net_inv(y, d.a, d.c, d.rounds, k);
    while (x >= d.n) x = bij_net_inv(x, d.a, d.c, d.rounds, k);
    return x;
}


#undef TNX_POINT_HD
