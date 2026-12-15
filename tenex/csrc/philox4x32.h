// Philox4x32-10 counter-based random numbers for the host and the device: the generator of J. K. Salmon, M. A.
// Moraes, R. O. Dror and D. E. Shaw, "Parallel random numbers: as easy as 1, 2, 3", Proceedings of the International
// Conference for High Performance Computing, Networking, Storage and Analysis (SC11), 2011 (Philox-4x32 with
// R = 10 rounds, multipliers 0xD2511F53 and 0xCD9E8D57, key schedule constants 0x9E3779B9 and 0xBB67AE85).
//
// The streams of TENEX: a stream is given by a 64-bit seed and a 64-bit subsequence. Block b of the stream is the
// Philox4x32-10 bijection of the counter (b low word, b high word, subsequence low word, subsequence high word) under
// the key (seed low word, seed high word), and output j of the stream is word j % 4 of block j / 4. Every function is
// pure (no state), so a thread can start at any block of any stream.
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define TENEX_PHILOX_HD __host__ __device__ __forceinline__
#else
#define TENEX_PHILOX_HD inline
#endif

namespace tenex_philox {

constexpr uint32_t kMultiplier0 = 0xD2511F53u;
constexpr uint32_t kMultiplier1 = 0xCD9E8D57u;
constexpr uint32_t kKeyStep0 = 0x9E3779B9u;
constexpr uint32_t kKeyStep1 = 0xBB67AE85u;
constexpr int kRounds = 10;

// The four 32-bit words of a block, in output order.
struct Block {
    uint32_t x, y, z, w;
};

// The high and low 32 bits of the 64-bit product a b.
TENEX_PHILOX_HD void multiply_wide(uint32_t a, uint32_t b, uint32_t& high, uint32_t& low) {
#if defined(__CUDA_ARCH__)
    high = __umulhi(a, b);
    low = a * b;
#else
    const uint64_t product = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
    high = static_cast<uint32_t>(product >> 32);
    low = static_cast<uint32_t>(product);
#endif
}

// The bijection of the counter (c0, c1, c2, c3) under the key (k0, k1): ten rounds, each of which multiplies words 0
// and 2 by the two multipliers, permutes the words and mixes the high halves of the products with the other words and
// the round key, followed by the key update by the two schedule constants.
TENEX_PHILOX_HD Block philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t k0, uint32_t k1) {
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int round = 0; round < kRounds; ++round) {
        uint32_t high0, low0, high1, low1;
        multiply_wide(kMultiplier0, c0, high0, low0);
        multiply_wide(kMultiplier1, c2, high1, low1);
        c0 = high1 ^ c1 ^ k0;
        c1 = low1;
        c2 = high0 ^ c3 ^ k1;
        c3 = low0;
        k0 += kKeyStep0;
        k1 += kKeyStep1;
    }
    return Block{c0, c1, c2, c3};
}

// Block `block` of the stream of `seed` at `subsequence`.
TENEX_PHILOX_HD Block stream_block(uint64_t seed, uint64_t subsequence, uint64_t block) {
    return philox4x32_10(static_cast<uint32_t>(block), static_cast<uint32_t>(block >> 32),
                         static_cast<uint32_t>(subsequence), static_cast<uint32_t>(subsequence >> 32),
                         static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32));
}

// Word `lane` (0 to 3) of a block.
TENEX_PHILOX_HD uint32_t block_word(const Block& block, uint32_t lane) {
    return lane == 0 ? block.x : (lane == 1 ? block.y : (lane == 2 ? block.z : block.w));
}

// Output `output` (0, 1, ...) of the stream of `seed` at `subsequence`.
TENEX_PHILOX_HD uint32_t stream_output(uint64_t seed, uint64_t subsequence, uint64_t output) {
    return block_word(stream_block(seed, subsequence, output / 4), static_cast<uint32_t>(output % 4));
}

}  // namespace tenex_philox

#undef TENEX_PHILOX_HD
