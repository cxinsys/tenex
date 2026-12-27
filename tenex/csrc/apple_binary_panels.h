#pragma once

// Shared read-only binary windows. The 32 lanes of a Metal SIMD group
// read adjacent source words. NEON processes four sources per vector.
// Only the final panel needs padding, to the next four-source boundary.
struct BinaryPanels {
    static constexpr int lanes = 32;
    const int n, length, words, shift, pitch;
    apple_te::SharedArray<uint32_t> bits;
    std::vector<int32_t> totals;

    int width(int first) const { return std::min(lanes, ((n - first + 3) / 4) * 4); }

    BinaryPanels(const uint8_t *x, int n, int time, int lag)
        : n(n), length(time - lag), words((length + 31) / 32),
          shift(lag < length && length <= 1024 ? lag : words * 32), pitch(words + (shift + 31) / 32),
          bits(size_t((n + 3) / 4) * 4 * pitch), totals(4 * n) {
        // Finish all writes before either consumer starts. A separate word-aligned
        // window avoids per-pair shifts on long scans and skips disjoint gaps.
        run_parallel((n + lanes - 1) / lanes, std::max(1, 16384 / length),
                     [&](int64_t lo, int64_t hi, int64_t) {
            for (int panel = lo; panel < hi; ++panel) {
                int first = panel * lanes, step = width(first);
                auto base = bits.data + size_t(first) * pitch;
                for (int i = 0; i < step; ++i) {
                    auto dst = base + i;
                    int s = first + i;
                    if (s >= n) {
                        for (int q = 0; q < pitch; ++q) dst[q * step] = 0;
                        continue;
                    }
                    auto src = x + size_t(s) * time;
                    auto pack = [&](const uint8_t *p, int count, int start) {
                        for (int k = 0; k < count; k += 64) {
                            int take = std::min(64, count - k);
                            auto value = apple_te::pack_binary_word(p + k, take);
                            int q = start + k / 32;
                            dst[q * step] = uint32_t(value);
                            if (take > 32) dst[(q + 1) * step] = uint32_t(value >> 32);
                        }
                    };
                    if (shift == words * 32) {
                        pack(src, length, 0);
                        pack(src + lag, length, words);
                    } else {
                        pack(src, time, 0);
                        if ((time + 31) / 32 < pitch) dst[(pitch - 1) * step] = 0;
                    }
                    auto counts = totals.data() + s * 4;
                    for (int q = 0; q < words; ++q) {
                        auto [past, future] = transition(dst, step, q);
                        counts[1] += __builtin_popcount(past & ~future);
                        counts[2] += __builtin_popcount(future & ~past);
                        counts[3] += __builtin_popcount(past & future);
                    }
                    counts[0] = length - counts[1] - counts[2] - counts[3];
                }
            }
        });
    }

    std::pair<uint32_t, uint32_t> transition(const uint32_t *p, int step, int q) const {
        int pos = (q + shift / 32) * step;
        int r = shift % 32;
        uint32_t future = p[pos] >> r;
        if (r) future |= p[pos + step] << (32 - r);
        uint32_t mask = q == words - 1 ? UINT32_MAX >> (words * 32 - length) : UINT32_MAX;
        return {p[q * step] & mask, future & mask};
    }

    template<class Emit>
    void scan_host(int begin, int end, int workers, Emit emit) const {
        std::atomic<int> next{begin};
        run_parallel(workers, 1, [&](int64_t, int64_t, int64_t) {
            // The 00 count comes from the source marginal, so an all-zero
            // target word contributes nothing to any intersection.
            struct ActiveWord { int index; uint32_t mask[3]; };
            std::vector<ActiveWord> active(words);
            for (int t = next.fetch_add(1); t < end; t = next.fetch_add(1)) {
                int first = t / lanes * lanes;
                auto row = bits.data + size_t(first) * pitch + t % lanes;
                int used = 0;
                for (int q = 0; q < words; ++q) {
                    auto [past, future] = transition(row, width(first), q);
                    if (past | future)
                        active[used++] = {q, {past & ~future, future & ~past, past & future}};
                }
                const auto target = totals.data() + 4 * t;
                for (int s = 0; s < n; s += lanes) {
                    int step = width(s);
                    auto src = bits.data + size_t(s) * pitch;
                    uint32x4_t hits[3][lanes / 4] = {};
                    // Keep three accumulators in registers for each source quartet.
                    for (int j = 0; j < step; j += 4) {
                        uint32x4_t acc[3] = {};
                        for (int q = 0; q < used; ++q) {
                            auto bits4 = vld1q_u32(src + active[q].index * step + j);
                            for (int k = 0; k < 3; ++k) {
                                auto m = vandq_u32(bits4, vdupq_n_u32(active[q].mask[k]));
                                auto bytes = vcntq_u8(vreinterpretq_u8_u32(m));
                                acc[k] = vpadalq_u16(acc[k], vpaddlq_u8(bytes));
                            }
                        }
                        for (int k = 0; k < 3; ++k) hits[k][j / 4] = acc[k];
                    }
                    for (int j = 0; j < step && s + j < n; ++j) {
                        if (t == s + j) continue;
                        int counts[8];
                        int left = totals[4 * (s + j) + 1] + totals[4 * (s + j) + 3];
                        for (int k = 1; k < 4; ++k) {
                            int ones = hits[k - 1][j / 4][j % 4];
                            counts[2*k] = target[k] - ones;
                            counts[2*k+1] = ones;
                            left -= ones;
                        }
                        counts[0] = target[0] - left;
                        counts[1] = left;
                        emit(t, s + j, counts, target);
                    }
                }
            }
        });
    }
};
