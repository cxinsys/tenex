// Slingshot curve fitting stage: groups of lineages that share clusters, which define the
// shrinkage toward average curves. Host only, no tensors, no shared state.
#include "slingshot_curves.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

namespace tnx_pt::curves {
namespace {

// A set of lineages as a membership bitmap over 0..L-1.
using LineageSet = std::vector<char>;

bool is_subset(const LineageSet& a, const LineageSet& b) {
    for (std::size_t l = 0; l < a.size(); ++l)
        if (a[l] && !b[l]) return false;
    return true;
}

bool intersects(const LineageSet& a, const LineageSet& b) {
    for (std::size_t l = 0; l < a.size(); ++l)
        if (a[l] && b[l]) return true;
    return false;
}

std::size_t cardinality(const LineageSet& a) {
    return static_cast<std::size_t>(std::count(a.begin(), a.end(), char(1)));
}

[[noreturn]] void not_nested() {
    throw CurveError(ErrorKind::unsupported,
                     "Slingshot curves: the lineages do not form a nested family");
}

}  // namespace

std::vector<Group> lineage_groups(const std::vector<std::vector<int64_t>>& lineages,
                                  int64_t n_clusters) {
    const std::size_t n_lineages = lineages.size();
    if (n_clusters < 0)
        throw CurveError(ErrorKind::invalid_argument,
                         "Slingshot curves: the number of clusters must not be negative");
    for (const auto& path : lineages)
        for (int64_t c : path)
            if (c < 0 || c >= n_clusters)
                throw CurveError(ErrorKind::invalid_argument,
                                 "Slingshot curves: a lineage refers to a cluster outside [0, K)");

    // Lineage set of every cluster, in increasing cluster index. Keep the sets with at
    // least two lineages, each distinct set once (at its first cluster).
    std::vector<LineageSet> sets;
    for (int64_t k = 0; k < n_clusters; ++k) {
        LineageSet s(n_lineages, 0);
        for (std::size_t l = 0; l < n_lineages; ++l)
            if (std::find(lineages[l].begin(), lineages[l].end(), k) != lineages[l].end()) s[l] = 1;
        if (cardinality(s) < 2) continue;
        if (std::find(sets.begin(), sets.end(), s) != sets.end()) continue;
        sets.push_back(std::move(s));
    }
    // Smaller sets first; among equal sizes the earlier first cluster first (stable).
    std::stable_sort(sets.begin(), sets.end(), [](const LineageSet& a, const LineageSet& b) {
        return cardinality(a) < cardinality(b);
    });

    // Scope: the family must be nested (any two sets disjoint or one inside the other).
    for (std::size_t a = 0; a < sets.size(); ++a)
        for (std::size_t b = a + 1; b < sets.size(); ++b)
            if (intersects(sets[a], sets[b]) && !is_subset(sets[a], sets[b]) &&
                !is_subset(sets[b], sets[a]))
                not_nested();

    // Members: free lineages of the set in increasing index, then the averages of earlier
    // groups inside the set that no group has taken yet, in increasing group index.
    std::vector<char> lineage_taken(n_lineages, 0);
    std::vector<char> average_taken(sets.size(), 0);
    std::vector<Group> groups;
    groups.reserve(sets.size());
    for (std::size_t h = 0; h < sets.size(); ++h) {
        Group g;
        for (std::size_t l = 0; l < n_lineages; ++l)
            if (sets[h][l]) g.lineage_set.push_back(static_cast<int64_t>(l));
        LineageSet covered(n_lineages, 0);
        for (std::size_t l = 0; l < n_lineages; ++l) {
            if (!sets[h][l] || lineage_taken[l]) continue;
            lineage_taken[l] = 1;
            covered[l] = 1;
            g.members.push_back(GroupMember{false, static_cast<int64_t>(l)});
        }
        for (std::size_t e = 0; e < h; ++e) {
            if (average_taken[e] || !is_subset(sets[e], sets[h])) continue;
            average_taken[e] = 1;
            if (intersects(covered, sets[e])) not_nested();
            for (std::size_t l = 0; l < n_lineages; ++l)
                if (sets[e][l]) covered[l] = 1;
            g.members.push_back(GroupMember{true, static_cast<int64_t>(e)});
        }
        // The members must cover the set exactly and there must be at least two of them.
        if (covered != sets[h] || g.members.size() < 2) not_nested();
        groups.push_back(std::move(g));
    }
    return groups;
}

}  // namespace tnx_pt::curves
