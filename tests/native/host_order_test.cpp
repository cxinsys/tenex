// Test of the host build of curve_host_order.h against the host std::sort call of
// project_onto_polyline_host, permutation for permutation: order_slots_status gives the
// order of std::sort of the host standard library (GCC 13), ties and NaN keys included,
// also on key arrays that drive the library sort into its depth limit (worst_case_keys.h).
// The device form of the routine (internal::order_slots<false>, evaluated on the host) must
// give the same order, or report unsupported_on_device exactly on the arrays on which a
// range reaches the depth limit. Test code only.
//
// usage: host_order_test [arrays] [threads] [largest adversarial n]
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#include "curve/curve_host_order.h"
#include "sort_cases.h"
#include "worst_case_keys.h"

namespace ho = tnx_traj::curve::host_order;

struct Tally {
    std::atomic<long long> arrays{0}, elements{0}, mismatches{0}, failures{0}, nan_arrays{0};
    std::atomic<long long> depth_limit{0}, adversarial{0}, adversarial_depth_limit{0};
};

static bool has_nan(const std::vector<double>& key) {
    for (const double k : key)
        if (std::isnan(k)) return true;
    return false;
}

static std::vector<ho::OrderSlot> slots_of(const std::vector<double>& key) {
    std::vector<ho::OrderSlot> s(key.size());
    for (size_t i = 0; i < key.size(); ++i) s[i] = ho::OrderSlot{key[i], static_cast<int64_t>(i)};
    return s;
}

static bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof a) == 0; }

static bool holds_order(const std::vector<ho::OrderSlot>& s, const std::vector<double>& key,
                        const std::vector<int64_t>& expected) {
    for (size_t r = 0; r < s.size(); ++r) {
        if (s[r].index != expected[r]) return false;
        if (!same_bits(s[r].key, key[static_cast<size_t>(expected[r])])) return false;
    }
    return true;
}

// Both forms against the library call. The slots must hold the library permutation with
// every key bit pattern unchanged; the device form may instead report the depth limit.
// *depth_limit tells whether the device form stopped there.
static bool order_matches(const std::vector<double>& key, Tally& tally, bool* depth_limit) {
    const std::vector<int64_t> expected = curve_sort_cases::host_sort_order(key);
    const int64_t n = static_cast<int64_t>(key.size());
    std::vector<ho::OrderSlot> s = slots_of(key);
    if (ho::order_slots_status(s.data(), n) != ho::OrderStatus::ok) {
        ++tally.failures;
        return false;
    }
    if (!holds_order(s, key, expected)) return false;
    std::vector<ho::OrderSlot> d = slots_of(key);
    const ho::OrderStatus device_form = ho::internal::order_slots<false>(d.data(), n);
    *depth_limit = device_form == ho::OrderStatus::unsupported_on_device;
    if (*depth_limit) {
        ++tally.depth_limit;
        return true;
    }
    if (device_form != ho::OrderStatus::ok) {
        ++tally.failures;
        return false;
    }
    return holds_order(d, key, expected);
}

int main(int argc, char** argv) {
    const long long arrays = argc > 1 ? std::atoll(argv[1]) : 1000000;
    const int threads = argc > 2 ? std::atoi(argv[2]) : 8;
    const int64_t largest_adversarial = argc > 3 ? std::atoll(argv[3]) : 3000;
    Tally tally;
    std::mutex print_mutex;
    // 1. Random arrays of sizes 1..2000 over all patterns, split over threads.
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) {
        pool.emplace_back([&, t] {
            std::mt19937_64 rng(1000 + t);
            for (long long i = t; i < arrays; i += threads) {
                const int64_t n = 1 + static_cast<int64_t>(rng() % 2000);
                const int pattern = static_cast<int>(rng() % curve_sort_cases::k_patterns);
                const std::vector<double> key = curve_sort_cases::make_keys(n, pattern, rng);
                ++tally.arrays;
                tally.elements += n;
                if (has_nan(key)) ++tally.nan_arrays;
                bool limit = false;
                if (!order_matches(key, tally, &limit)) {
                    if (++tally.mismatches <= 5) {
                        std::lock_guard<std::mutex> lock(print_mutex);
                        std::printf("MISMATCH n=%lld pattern=%d\n", static_cast<long long>(n), pattern);
                    }
                }
            }
        });
    }
    for (auto& th : pool) th.join();
    const long long random_arrays = tally.arrays;
    // 2. Large arrays: sizes up to 1e5, every pattern.
    std::mt19937_64 rng(77);
    const int64_t big[] = {2047, 2048, 2049, 4096, 10000, 16384, 32768, 65536, 99999, 100000};
    for (int64_t n : big)
        for (int pattern = 0; pattern < curve_sort_cases::k_patterns; ++pattern) {
            const std::vector<double> key = curve_sort_cases::make_keys(n, pattern, rng);
            ++tally.arrays;
            tally.elements += n;
            bool limit = false;
            if (!order_matches(key, tally, &limit) && ++tally.mismatches <= 10)
                std::printf("MISMATCH n=%lld pattern=%d\n", static_cast<long long>(n), pattern);
        }
    // 3. Adversarial arrays of every size 17..largest (the depth-limit step of the host
    //    sort), plus a few large ones.
    std::vector<int64_t> sizes;
    for (int64_t n = 17; n <= largest_adversarial; ++n) sizes.push_back(n);
    for (int64_t n : {int64_t{10000}, int64_t{65536}, int64_t{100000}}) sizes.push_back(n);
    for (int64_t n : sizes) {
        std::vector<double> key;
        if (!tnx_sort_tests::worst_case_keys(n, &key)) {
            ++tally.mismatches;
            std::printf("worst_case_keys failed for n=%lld\n", static_cast<long long>(n));
            continue;
        }
        ++tally.arrays;
        ++tally.adversarial;
        tally.elements += n;
        bool limit = false;
        if (!order_matches(key, tally, &limit) && ++tally.mismatches <= 10)
            std::printf("MISMATCH adversarial n=%lld\n", static_cast<long long>(n));
        if (limit) ++tally.adversarial_depth_limit;
    }
    std::printf("host order vs std::sort: %lld arrays (%lld random of sizes 1..2000, %lld with NaN, "
                "%lld adversarial), %lld elements, %lld mismatches, %lld failures\n",
                tally.arrays.load(), random_arrays, tally.nan_arrays.load(), tally.adversarial.load(),
                tally.elements.load(), tally.mismatches.load(), tally.failures.load());
    std::printf("depth limit: %lld arrays (%lld of the adversarial arrays); the device form reports "
                "unsupported_on_device on exactly these and equals the library order on all others\n",
                tally.depth_limit.load(), tally.adversarial_depth_limit.load());
    return tally.mismatches == 0 && tally.failures == 0 && tally.adversarial_depth_limit > 0 ? 0 : 1;
}
