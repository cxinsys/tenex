// Comparison of the end-cluster constraint of tenex/csrc/slingshot_geometry/cluster_graph.h
// with searches over all assignments, status and constrained matrix bit for bit:
//   without end pairs: the depth first search that visits the assignments one by one and keeps
//     the first assignment of the smallest binary64 total (end-cluster order, partner index
//     order);
//   with end pairs: the enumeration of all pairings of the end clusters, which keeps the pairing
//     of the smallest exact total (each end cluster that is not paired counted at its
//     smallest distance to a cluster that is not an end cluster), the first one among equal
//     totals, followed by the enumeration of all partners of the end clusters that are not
//     paired, which keeps the first assignment of the smallest binary64 total.
// The program also counts, with end pairs, the cases in which the depth first search over all
// assignments (smallest binary64 total) keeps another assignment.
//
// The cases have 2 to 8 clusters and up to 6 end clusters, some with an asymmetric matrix.
// The distances come in styles that make equal totals frequent: a small integer grid, small
// terms beside terms that absorb them in a binary64 sum, values one unit in the last place
// apart, zeros, values whose total exceeds the largest binary64 number, powers of two over a
// wide exponent range, and continuous values.
//
// usage: end_cluster_partners_test <cases> <seed>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "slingshot_geometry/cluster_graph.h"

namespace sg = tnx_pt::slingshot_geometry;

static double distance(int style, std::mt19937_64& rng) {
    switch (style) {
        case 0: return static_cast<double>(1 + rng() % 3);
        case 1: return (rng() % 3 == 0) ? std::ldexp(static_cast<double>(1 + rng() % 2), 53)
                                        : static_cast<double>(1 + rng() % 3);
        case 2: return 1.0 + std::ldexp(static_cast<double>(rng() % 4), -52);
        case 3: return (rng() % 4 == 0) ? 0.0 : 0.1 * static_cast<double>(1 + rng() % 3);
        case 4: return DBL_MAX * (0.25 + 0.25 * static_cast<double>(rng() % 3));
        case 5: return (rng() % 2) ? 1.0 : std::ldexp(static_cast<double>(1 + rng() % 3), -53);
        case 6: return std::ldexp(static_cast<double>(1 + rng() % 7),
                                  static_cast<int>(rng() % 2000) - 1000);
        case 7: return std::uniform_real_distribution<double>(0.0, 10.0)(rng);
        default: return std::sqrt(static_cast<double>(rng() % 97 + 1));
    }
}

// Exact sum of non-negative binary64 values: a fixed-point integer in units of 2^-1074.
struct ExactSum {
    uint64_t word[40] = {};
    void add(double value) {
        if (!(value > 0.0)) return;
        int exponent = 0;
        const double fraction = std::frexp(value, &exponent);
        uint64_t mantissa = static_cast<uint64_t>(std::ldexp(fraction, 53));
        int64_t shift = static_cast<int64_t>(exponent) - 53 + 1074;
        while (shift < 0) {   // subnormal values: the dropped bits are zero
            mantissa >>= 1;
            ++shift;
        }
        const int64_t at = shift / 64, bit = shift % 64;
        const uint64_t low = mantissa << bit;
        const uint64_t high = bit == 0 ? 0 : mantissa >> (64 - bit);
        uint64_t carry = 0;
        for (int64_t i = at; i < 40; ++i) {
            const uint64_t part = (i == at ? low : 0) + (i == at + 1 ? high : 0);
            const uint64_t sum = word[i] + part;
            const uint64_t out = sum + carry;
            carry = (sum < word[i] ? 1 : 0) | (out < sum ? 1 : 0);
            word[i] = out;
            if (carry == 0 && i > at) break;
        }
    }
    int compare(const ExactSum& other) const {
        for (int i = 39; i >= 0; --i)
            if (word[i] != other.word[i]) return word[i] < other.word[i] ? -1 : 1;
        return 0;
    }
};

struct Case {
    const std::vector<double>& d;
    int64_t k;
    std::vector<int64_t> ends;       // deduplicated, first occurrence kept
    std::vector<int64_t> position;   // cluster -> end position or -1

    double at(int64_t a, int64_t b) const { return d[a * k + b]; }

    std::vector<double> constrained(const std::vector<int64_t>& partner) const {
        std::vector<double> out = d;
        for (size_t i = 0; i < ends.size(); ++i)
            for (int64_t c = 0; c < k; ++c) {
                if (c == partner[i]) continue;
                out[ends[i] * k + c] = 0.0;
                out[c * k + ends[i]] = 0.0;
            }
        return out;
    }
};

// Depth first search over all assignments without end pairs (first smallest binary64 total).
struct OneByOne {
    const Case& c;
    std::vector<int64_t> partner, best;
    bool have = false;
    double best_total = 0.0;
    void search(size_t i, double total) {
        if (have && !(total < best_total)) return;
        if (i == c.ends.size()) {
            have = true;
            best_total = total;
            best = partner;
            return;
        }
        for (int64_t cand = 0; cand < c.k; ++cand) {
            if (c.position[cand] >= 0) continue;
            partner[i] = cand;
            search(i + 1, total + c.at(c.ends[i], cand));
        }
    }
};

// Depth first search over all assignments with end pairs (first smallest binary64 total).
struct OneByOneEndPairs {
    const Case& c;
    std::vector<int64_t> partner, chosen_by, best;
    bool have = false;
    double best_total = 0.0;
    void search(size_t i, double total) {
        if (have && !(total < best_total)) return;
        if (i == c.ends.size()) {
            have = true;
            best_total = total;
            best = partner;
            return;
        }
        const int64_t e = c.ends[i];
        if (chosen_by[e] >= 0) {
            const int64_t back = c.ends[chosen_by[e]];
            if (chosen_by[back] >= 0) return;
            partner[i] = back;
            chosen_by[back] = static_cast<int64_t>(i);
            search(i + 1, total + 0.0);
            chosen_by[back] = -1;
            return;
        }
        for (int64_t cand = 0; cand < c.k; ++cand) {
            if (cand == e) continue;
            const int64_t p = c.position[cand];
            if (p >= 0 && (p < static_cast<int64_t>(i) || chosen_by[cand] >= 0)) continue;
            partner[i] = cand;
            if (p >= 0) chosen_by[cand] = static_cast<int64_t>(i);
            search(i + 1, total + c.at(e, cand));
            if (p >= 0) chosen_by[cand] = -1;
        }
    }
};

// The documented rule with end pairs, by enumeration.
struct Pairings {
    const Case& c;
    std::vector<int64_t> nearest;
    std::vector<double> nearest_distance;
    bool all_ends = true;
    std::vector<int64_t> pair_of, best_pair, best_digits, partner, best_partner;
    ExactSum best_total;
    bool have = false, have_partners = false;
    double best_binary64 = 0.0;

    void pairings(size_t i) {
        const size_t n = c.ends.size();
        if (i == n) {
            ExactSum total;
            std::vector<int64_t> digits(n, 0);
            for (size_t a = 0; a < n; ++a) {
                if (pair_of[a] < 0) {
                    if (all_ends) return;
                    total.add(nearest_distance[a]);
                    digits[a] = nearest[a] + 1;
                } else if (pair_of[a] > static_cast<int64_t>(a)) {
                    total.add(c.at(c.ends[a], c.ends[pair_of[a]]));
                    digits[a] = c.ends[pair_of[a]] + 1;
                }
            }
            int order = have ? total.compare(best_total) : -1;
            if (order == 0) order = digits < best_digits ? -1 : 1;
            if (order < 0) {
                have = true;
                best_total = total;
                best_digits = digits;
                best_pair = pair_of;
            }
            return;
        }
        if (pair_of[i] >= 0) {
            pairings(i + 1);
            return;
        }
        pairings(i + 1);
        for (size_t l = i + 1; l < n; ++l) {
            if (pair_of[l] >= 0) continue;
            pair_of[i] = static_cast<int64_t>(l);
            pair_of[l] = static_cast<int64_t>(i);
            pairings(i + 1);
            pair_of[i] = pair_of[l] = -1;
        }
    }

    void partners(size_t i, double total) {
        if (i == c.ends.size()) {
            if (!have_partners || total < best_binary64) {
                have_partners = true;
                best_binary64 = total;
                best_partner = partner;
            }
            return;
        }
        if (best_pair[i] >= 0) {
            partner[i] = c.ends[best_pair[i]];
            const int64_t other = best_pair[i];
            partners(i + 1, other > static_cast<int64_t>(i)
                                ? total + c.at(c.ends[i], c.ends[other])
                                : total + 0.0);
            return;
        }
        for (int64_t cand = 0; cand < c.k; ++cand) {
            if (c.position[cand] >= 0) continue;
            partner[i] = cand;
            partners(i + 1, total + c.at(c.ends[i], cand));
        }
    }
};

int main(int argc, char** argv) {
    const int cases = argc > 1 ? std::atoi(argv[1]) : 20000;
    std::mt19937_64 rng(argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1);
    long mismatches = 0, without_end_pairs = 0, no_assignment = 0, end_pair_cases = 0;
    long other_than_search[9] = {}, style_cases[9] = {};
    for (int t = 0; t < cases; ++t) {
        const int64_t k = 2 + static_cast<int64_t>(rng() % 7);
        const int style = static_cast<int>(rng() % 9);
        const bool asymmetric = rng() % 5 == 0;
        std::vector<double> d(k * k, 0.0);
        for (int64_t i = 0; i < k; ++i)
            for (int64_t j = 0; j < i; ++j) {
                d[i * k + j] = distance(style, rng);
                d[j * k + i] = asymmetric ? distance(style, rng) : d[i * k + j];
            }
        // End clusters in a random order; a repeat now and then.
        std::vector<int64_t> requested;
        const int64_t wanted = 1 + static_cast<int64_t>(rng() % 6);
        for (int64_t i = 0; i < wanted; ++i) requested.push_back(static_cast<int64_t>(rng() % k));
        const bool allow_end_pairs = rng() % 4 == 0;

        Case c{d, k, {}, std::vector<int64_t>(k, -1)};
        for (int64_t e : requested)
            if (c.position[e] < 0) {
                c.position[e] = static_cast<int64_t>(c.ends.size());
                c.ends.push_back(e);
            }
        const size_t n = c.ends.size();

        bool expected_found = false;
        std::vector<double> expected;
        std::vector<double> search_result;
        bool search_found = false;
        if (!allow_end_pairs) {
            ++without_end_pairs;
            OneByOne s{c, std::vector<int64_t>(n, -1), {}};
            s.search(0, 0.0);
            expected_found = s.have;
            if (s.have) expected = c.constrained(s.best);
        } else {
            ++end_pair_cases;
            ++style_cases[style];
            Pairings p{c, std::vector<int64_t>(n, -1), std::vector<double>(n, 0.0)};
            for (int64_t cand = 0; cand < k; ++cand)
                if (c.position[cand] < 0) p.all_ends = false;
            for (size_t i = 0; i < n; ++i) {
                double smallest = INFINITY;
                for (int64_t cand = 0; cand < k; ++cand)
                    if (c.position[cand] < 0 && c.at(c.ends[i], cand) < smallest) {
                        smallest = c.at(c.ends[i], cand);
                        p.nearest[i] = cand;
                    }
                p.nearest_distance[i] = smallest;
            }
            p.pair_of.assign(n, -1);
            p.pairings(0);
            expected_found = p.have;
            if (p.have) {
                p.partner.assign(n, -1);
                p.partners(0, 0.0);
                expected = c.constrained(p.best_partner);
            }
            OneByOneEndPairs s{c, std::vector<int64_t>(n, -1), std::vector<int64_t>(k, -1), {}};
            s.search(0, 0.0);
            search_found = s.have;
            if (s.have) search_result = c.constrained(s.best);
        }

        const int64_t end_pairs = allow_end_pairs ? std::min<int64_t>(static_cast<int64_t>(requested.size()), k) : 0;
        const sg::GraphLayout layout = sg::graph_layout(k, end_pairs);
        std::vector<unsigned char> storage(static_cast<size_t>(layout.bytes) + 64, 0);
        unsigned char* base = storage.data();
        while (reinterpret_cast<std::uintptr_t>(base) % 64 != 0) ++base;
        sg::GraphWork work = sg::bind_graph_work(base, k, end_pairs);
        sg::GraphControl control{};
        std::vector<double> constrained(k * k, 0.0);
        const bool done = sg::endpoint_constraint(
            d.data(), k, requested.data(), static_cast<int64_t>(requested.size()), allow_end_pairs,
            constrained.data(), work, control, sg::kGraphStageEndpoints);

        bool same;
        if (!expected_found) {
            ++no_assignment;
            same = !done && control.status == 4 && control.message == sg::kGraphMessageNoSolvableTree;
        } else {
            same = done && control.status == 0 &&
                   std::memcmp(constrained.data(), expected.data(), sizeof(double) * k * k) == 0;
        }
        if (!same) {
            ++mismatches;
            if (mismatches < 10)
                std::printf("mismatch case %d k=%lld ends=%zu style=%d end_pairs=%d\n", t,
                            static_cast<long long>(k), n, style, allow_end_pairs ? 1 : 0);
        }
        if (allow_end_pairs && (search_found != expected_found ||
                            (search_found && search_result != expected)))
            ++other_than_search[style];
    }
    std::printf("end clusters: %d cases, %ld without end pairs, %ld without an assignment, "
                "%ld mismatches\n", cases, without_end_pairs, no_assignment, mismatches);
    std::printf("with end pairs: %ld cases; another assignment than the search over all assignments "
                "by style:", end_pair_cases);
    for (int s = 0; s < 9; ++s) std::printf(" %ld/%ld", other_than_search[s], style_cases[s]);
    std::printf("\n");
    return mismatches == 0 ? 0 : 1;
}
