// Adversarial key arrays for the sort tests (test code, host only).
//
// worst_case_keys(n, keys): n binary64 keys on which the host library sort, std::sort on the
// index sequence 0..n-1 with the comparison key[a] < key[b], does close to the most work it
// can, including the passes that a median-of-three introsort makes before its depth-limit
// fallback (D. R. Musser, "Introspective Sorting and Selection Algorithms", Softw. Pract.
// Exper. 27(8), 1997).
//
// Idea: M. D. McIlroy, "A killer adversary for quicksort", Software: Practice and
// Experience 29(4), 341-344, 1999: run the sort with a comparison that keeps the element
// values undecided as long as possible and fixes them only when a comparison forces it,
// then return the fixed values as the input. The decision rule here:
//
//   * Every element starts "open". Open elements rank above every settled element and are
//     never ordered among themselves.
//   * Each element carries the time (a running call counter) of the last comparison it took
//     part in, settled or open.
//   * A comparison of two open elements settles exactly one of them: the one that has been
//     idle longer, that is, whose last comparison is older (on equal times, the second
//     operand). It receives the next rank of an increasing counter, so it lies below every
//     open element. The element the sort is busy with (its current partition element) thus
//     stays open and ends up above everything it has been compared with, so the pass that
//     uses it separates almost nothing.
//   * All other comparisons are answered from the ranks (settled < open; two settled elements
//     by rank; an element is never less than itself).
//   * After the sort has finished, the elements still open receive the ranks above all
//     settled ones, in index order. They were never compared with each other, so the sort
//     makes the same comparisons with the same answers again on the returned keys.
//
// The answers are always consistent with one total order, so the comparison is a strict weak
// ordering at every point of the run. The result depends only on n and on the library sort,
// which is called through its public interface.
//
// Keys are the ranks 0..n-1 as binary64 values (distinct integers, exact).
#pragma once
#include <algorithm>
#include <cstdint>
#include <exception>
#include <numeric>
#include <vector>

namespace tnx_sort_tests {

namespace worst_case_detail {

// Largest n accepted by worst_case_keys.
constexpr std::int64_t max_elements = std::int64_t{1} << 24;

constexpr std::int64_t open_rank = -1;

struct ElementState {
    std::int64_t rank = open_rank;   // settled rank, or open_rank while undecided
    std::uint64_t touched = 0;       // 1 + index of the last comparison involving it, 0 if none
};

class LazyOrder {
public:
    explicit LazyOrder(std::int64_t n) : state_(static_cast<std::size_t>(n)) {}

    // Answers "value(a) < value(b)", settling an element first when both are open.
    bool less(std::int64_t a, std::int64_t b) {
        ++clock_;
        ElementState& sa = state_[static_cast<std::size_t>(a)];
        ElementState& sb = state_[static_cast<std::size_t>(b)];
        if (a != b && sa.rank == open_rank && sb.rank == open_rank) {
            ElementState& idle = (sa.touched < sb.touched) ? sa : sb;
            idle.rank = next_rank_++;
        }
        sa.touched = clock_;
        sb.touched = clock_;
        if (a == b) return false;
        if (sa.rank == open_rank) return false;   // open is above everything settled
        if (sb.rank == open_rank) return true;
        return sa.rank < sb.rank;
    }

    // Gives the remaining open elements the ranks above all settled ones, in index order,
    // and writes every rank as a binary64 key.
    void finish(std::vector<double>* out) {
        out->resize(state_.size());
        for (std::size_t i = 0; i < state_.size(); ++i) {
            if (state_[i].rank == open_rank) state_[i].rank = next_rank_++;
            (*out)[i] = static_cast<double>(state_[i].rank);
        }
    }

private:
    std::vector<ElementState> state_;
    std::int64_t next_rank_ = 0;
    std::uint64_t clock_ = 0;
};

inline void build(std::int64_t n, std::vector<double>* out) {
    LazyOrder order(n);
    std::vector<std::int64_t> index(static_cast<std::size_t>(n));
    std::iota(index.begin(), index.end(), std::int64_t{0});
    // The target call: the library sort of the index sequence with key[a] < key[b].
    std::sort(index.begin(), index.end(),
              [&order](std::int64_t a, std::int64_t b) { return order.less(a, b); });
    order.finish(out);
}

}  // namespace worst_case_detail

// Fills *keys with n binary64 keys (finite, integer-valued, magnitude <= 2^53) that drive
// the host library sort std::sort (comparison key[a] < key[b] on the index sequence
// 0..n-1) into its depth-limit fallback with close to the largest number of
// comparisons. Deterministic and seed-free.
// Returns false, leaving *keys unchanged, when n < 0, keys == nullptr or n exceeds the
// supported maximum (at least 100000).
inline bool worst_case_keys(int64_t n, std::vector<double>* keys) {
    if (keys == nullptr || n < 0 || n > worst_case_detail::max_elements) return false;
    try {
        std::vector<double> result;
        worst_case_detail::build(n, &result);
        keys->swap(result);
        return true;
    } catch (const std::exception&) {
        return false;
    } catch (...) {
        return false;
    }
}

}  // namespace tnx_sort_tests
