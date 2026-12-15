// The position of a generator state of 626 int32 words (RngState::from_vector). The first uniform of a
// state at position p from 1 to 623 is the tempered Mersenne-Twister word p (words[2 + p]) times 2^-32. At
// 623 the second uniform is that of the first regenerated word. At 0, 624, 626 and 2^31 - 1 the first
// uniform is that of the first regenerated word. Negative positions and 625 are refused (unsupported).
// Prints "ok" or the first mismatch.
#include <cstdint>
#include <cstdio>
#include <vector>

#include "trajectory/reference_rng/reference_rng.h"

namespace {
uint32_t temper(uint32_t y) {
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= y >> 18;
    return y;
}

// The first word of the next block of MT19937 from the Mersenne-Twister words w[i] = words[2 + i].
uint32_t first_regenerated(const std::vector<int32_t>& words) {
    const uint32_t w0 = static_cast<uint32_t>(words[2]), w1 = static_cast<uint32_t>(words[3]);
    const uint32_t w397 = static_cast<uint32_t>(words[2 + 397]);
    const uint32_t joined = (w0 & 0x80000000u) | (w1 & 0x7fffffffu);
    return w397 ^ (joined >> 1) ^ ((joined & 1u) ? 0x9908b0dfu : 0u);
}
}  // namespace

int main() {
    using tnx_traj::reference_rng::RngState;
    std::vector<int32_t> words(626);
    uint32_t x = 20261129u;
    words[0] = 10403;
    for (int i = 2; i < 626; ++i) {
        x = x * 1664525u + 1013904223u;   // (any words, not all zero)
        words[i] = static_cast<int32_t>(x);
    }
    const double regenerated = static_cast<double>(temper(first_regenerated(words))) * 2.3283064365386963e-10;
    for (int32_t p = 1; p <= 623; ++p) {
        words[1] = p;
        RngState state;
        const tnx_traj::Status status = RngState::from_vector(words.data(), &state);
        if (status != tnx_traj::Status::ok) {
            std::printf("refused %d (status %d)\n", p, static_cast<int>(status));
            return 0;
        }
        const double expected = static_cast<double>(temper(static_cast<uint32_t>(words[2 + p]))) * 2.3283064365386963e-10;
        const double got = state.unif();
        if (got != expected) {
            std::printf("position %d: %.17g against %.17g\n", p, got, expected);
            return 0;
        }
        if (p == 623) {
            const double second = state.unif();
            if (second != regenerated) {
                std::printf("position 623: the second uniform %.17g against the regenerated %.17g\n", second,
                            regenerated);
                return 0;
            }
        }
    }
    for (const int32_t p : {624, 0, 626, 2147483647}) {
        words[1] = p;
        RngState state;
        const tnx_traj::Status status = RngState::from_vector(words.data(), &state);
        if (status != tnx_traj::Status::ok) {
            std::printf("refused %d (status %d)\n", p, static_cast<int>(status));
            return 0;
        }
        const double u = state.unif();
        if (u != regenerated) {
            std::printf("position %d: %.17g against the regenerated %.17g\n", p, u, regenerated);
            return 0;
        }
    }
    for (const int32_t p : {-1, -5, INT32_MIN, 625}) {
        words[1] = p;
        RngState state;
        const tnx_traj::Status status = RngState::from_vector(words.data(), &state);
        if (status != tnx_traj::Status::unsupported) {
            std::printf("not refused as unsupported: %d (status %d)\n", p, static_cast<int>(status));
            return 0;
        }
    }
    std::printf("ok\n");
    return 0;
}
