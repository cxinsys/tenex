// MT19937 for the host and the device: the generator of M. Matsumoto and T. Nishimura, "Mersenne Twister: a
// 623-dimensionally equidistributed uniform pseudo-random number generator", ACM Transactions on Modeling and Computer
// Simulation 8(1), 3-30, 1998, with word size w = 32, degree n = 624, middle distance m = 397, separation point r = 31,
// twist matrix A with last row a = 0x9908B0DF and tempering (u, s, b, t, c, l) = (11, 7, 0x9D2C5680, 15, 0xEFC60000,
// 18). The words of an integer seed are those of the mersenne_twister_engine of ISO/IEC 14882:2011 (section 26.5.3.2)
// with initialization multiplier f = 1812433253.
//
// The state is an array of n words and a position: the next output tempers the word at the position, and at the
// position n the n words are first replaced by the next n words of the recurrence (regenerate). Every function works on
// a caller array, so the words can live in registers, local, shared or global memory.
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define TENEX_MT19937_HD __host__ __device__ __forceinline__
#else
#define TENEX_MT19937_HD inline
#endif

namespace tenex_mt19937 {

constexpr int kDegree = 624;                    // n
constexpr int kMiddle = 397;                    // m
constexpr uint32_t kTwistRow = 0x9908B0DFu;     // a, the last row of A
constexpr uint32_t kUpperMask = 0x80000000u;    // the upper w - r bits
constexpr uint32_t kLowerMask = 0x7FFFFFFFu;    // the lower r bits
constexpr uint32_t kSeedMultiplier = 1812433253u;

// The word (x_k upper bits | x_{k+1} lower bits) of the recurrence.
TENEX_MT19937_HD uint32_t join(uint32_t current, uint32_t next) {
    return (current & kUpperMask) | (next & kLowerMask);
}

// x_{k+n} = x_{k+m} xor (joined A): A shifts right by one and adds a when the lowest bit of the joined word is set.
TENEX_MT19937_HD uint32_t twist(uint32_t joined, uint32_t middle) {
    return middle ^ (joined >> 1) ^ ((joined & 1u) ? kTwistRow : 0u);
}

// The tempering transform of a word into an output.
TENEX_MT19937_HD uint32_t temper(uint32_t y) {
    y ^= y >> 11;
    y ^= (y << 7) & 0x9D2C5680u;
    y ^= (y << 15) & 0xEFC60000u;
    return y ^ (y >> 18);
}

// The n words of the integer seed: words[0] = seed, words[i] = f (words[i - 1] xor (words[i - 1] >> 30)) + i.
TENEX_MT19937_HD void seed_words(uint32_t seed, uint32_t* words) {
    words[0] = seed;
    for (int i = 1; i < kDegree; ++i) {
        words[i] = kSeedMultiplier * (words[i - 1] ^ (words[i - 1] >> 30)) + static_cast<uint32_t>(i);
    }
}

// Replaces the n words by the next n words of the recurrence, in index order (word k reads word k + m, which for
// k >= n - m is a word already replaced, and the last word reads the replaced word 0).
TENEX_MT19937_HD void regenerate(uint32_t* words) {
    int k = 0;
    for (; k < kDegree - kMiddle; ++k) words[k] = twist(join(words[k], words[k + 1]), words[k + kMiddle]);
    for (; k < kDegree - 1; ++k) words[k] = twist(join(words[k], words[k + 1]), words[k + kMiddle - kDegree]);
    words[kDegree - 1] = twist(join(words[kDegree - 1], words[0]), words[kMiddle - 1]);
}

// The next output of the state (words, position); a position of n or more regenerates the words first.
TENEX_MT19937_HD uint32_t next(uint32_t* words, int& position) {
    if (position >= kDegree) {
        regenerate(words);
        position = 0;
    }
    return temper(words[position++]);
}

}  // namespace tenex_mt19937

#undef TENEX_MT19937_HD
