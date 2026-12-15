// Key arrays for the host-order tests and the reference: the std::sort call of the host
// (GCC 13 standard library), whose order, ties included, curve_host_order.h computes.
// Test code only.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "worst_case_keys.h"

namespace curve_sort_cases {

// The reference: the call made by project_onto_polyline_host (curve_projection.cpp).
inline std::vector<int64_t> host_sort_order(const std::vector<double>& key) {
    const int64_t n = static_cast<int64_t>(key.size());
    std::vector<int64_t> order(static_cast<size_t>(n));
    std::iota(order.begin(), order.end(), int64_t{0});
    std::sort(order.data(), order.data() + n, [&key](int64_t a, int64_t b) { return key[a] < key[b]; });
    return order;
}

inline double next_down(double v, int steps) {
    uint64_t b;
    std::memcpy(&b, &v, 8);
    b -= static_cast<uint64_t>(steps);
    std::memcpy(&v, &b, 8);
    return v;
}

// Projection keys (k + 0.1) + 0.9 * t on `segments` segments; t clamped to 0 or 1 often,
// and sometimes a few units in the last place below 1 (equal keys, distinct points).
inline std::vector<double> projection_keys(int64_t n, int64_t segments, std::mt19937_64& rng) {
    std::vector<double> key(static_cast<size_t>(n));
    std::uniform_real_distribution<double> u(0.0, 1.0);
    for (int64_t i = 0; i < n; ++i) {
        const double k = static_cast<double>(rng() % static_cast<uint64_t>(segments));
        double t;
        const int kind = static_cast<int>(rng() % 10);
        if (kind < 3) t = 0.0;
        else if (kind < 5) t = 1.0;
        else if (kind < 6) t = next_down(1.0, 1 + static_cast<int>(rng() % 64));
        else t = u(rng);
        key[i] = (k + 0.1) + 0.9 * t;
    }
    return key;
}

// pattern: 0 random distinct, 1 ties {0,1}, 2 ties {0..4}, 3 ties n/8, 4 projection keys,
// 5 sorted, 6 reversed, 7 organ pipe, 8 sawtooth, 9 adversarial (worst_case_keys.h),
// 10 all equal,
// 11 nearly sorted, 12 projection keys on few segments, 13 NaN sprinkled into ties
inline std::vector<double> make_keys(int64_t n, int pattern, std::mt19937_64& rng) {
    std::vector<double> key(static_cast<size_t>(n));
    std::uniform_real_distribution<double> u(0.0, 1.0);
    switch (pattern) {
    case 0: for (auto& k : key) k = u(rng); break;
    case 1: for (auto& k : key) k = static_cast<double>(rng() % 2); break;
    case 2: for (auto& k : key) k = static_cast<double>(rng() % 5); break;
    case 3: for (auto& k : key) k = static_cast<double>(rng() % static_cast<uint64_t>(n / 8 + 1)); break;
    case 4: key = projection_keys(n, 1 + static_cast<int64_t>(rng() % 500), rng); break;
    case 5: for (int64_t i = 0; i < n; ++i) key[i] = static_cast<double>(i); break;
    case 6: for (int64_t i = 0; i < n; ++i) key[i] = static_cast<double>(n - i); break;
    case 7: for (int64_t i = 0; i < n; ++i) key[i] = static_cast<double>(i < n / 2 ? i : n - i); break;
    case 8: { const int64_t m = 1 + static_cast<int64_t>(rng() % 33); for (int64_t i = 0; i < n; ++i) key[i] = static_cast<double>(i % m); } break;
    case 9: if (!tnx_sort_tests::worst_case_keys(n, &key)) key.assign(static_cast<size_t>(n), 0.0); break;
    case 10: for (auto& k : key) k = 0.5; break;
    case 11: { for (int64_t i = 0; i < n; ++i) key[i] = static_cast<double>(i); for (int64_t s = 0; s < n / 16 + 1; ++s) std::swap(key[rng() % n], key[rng() % n]); } break;
    case 12: key = projection_keys(n, 1 + static_cast<int64_t>(rng() % 4), rng); break;
    default: { for (auto& k : key) k = static_cast<double>(rng() % 7); for (int64_t s = 0; s < n / 50 + 1; ++s) key[rng() % n] = std::nan(""); } break;
    }
    return key;
}

constexpr int k_patterns = 14;

}  // namespace curve_sort_cases
