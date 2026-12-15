// The PCA of mHTE on the host: the exact sums of products of 63-bit integers (ExactSum) and the covariance of the
// sampled rows block by block, centered, with the host copy of the eigensolver of mGTE (histogram_te_eigen_host.h). The
// CPU path takes it for its PCA, and the CUDA path when the device has no room for the covariance of all genes: the
// same operations in the same order give the same bits as the covariance and the eigensolver on the device.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "histogram_te_canonical.h"
#include "histogram_te_eigen_host.h"
#include "histogram_te_host_fpu.h"
#include "histogram_te_multivariate_common.h"

namespace histogram_te {

// ---------------------------------------------------------------- exact sums of products of 63-bit integers
// x += y (192-bit two's complement)
inline void wide_add(Wide& x, const Wide& y) {
    uint64_t carry = 0;
    for (int i = 0; i < 3; ++i) x.w[i] = canonical::add_carry(x.w[i], y.w[i], carry);
}
// sum of m_a m_b over rows, exact
#if TENEX_HAS_INT128
// the signed high halves and the unsigned low halves of the 128-bit products
struct ExactSum {
    __int128 high = 0;
    unsigned __int128 low = 0;
    void add(int64_t a, int64_t b) {
        const __int128 p = (__int128)a * b;
        high += (__int128)(int64_t)(p >> 64);
        low += (unsigned __int128)(uint64_t)p;
    }
    void add(const ExactSum& other) {
        high += other.high;
        low += other.low;
    }
    Wide wide() const {
        Wide x;
        x.w[0] = uint64_t(low);
        x.w[1] = uint64_t(low >> 64);
        x.w[2] = 0;
        const unsigned __int128 h = (unsigned __int128)high;
        Wide y;
        y.w[0] = 0;
        y.w[1] = uint64_t(h);
        y.w[2] = uint64_t(h >> 64);
        wide_add(x, y);
        return x;
    }
#else
struct ExactSum {
    Wide sum;
    void add(int64_t a, int64_t b) {
        uint64_t hi = 0, lo = 0;
        const uint64_t ua = a < 0 ? 0ull - uint64_t(a) : uint64_t(a), ub = b < 0 ? 0ull - uint64_t(b) : uint64_t(b);
        canonical::mul64(ua, ub, hi, lo);
        Wide y;
        y.w[0] = lo;
        y.w[1] = hi;
        y.w[2] = 0;
        if ((a < 0) != (b < 0)) {        // negate
            uint64_t carry = 1;
            for (int i = 0; i < 3; ++i) y.w[i] = canonical::add_carry(~y.w[i], 0, carry);
        }
        wide_add(sum, y);
    }
    void add(const ExactSum& other) { wide_add(sum, other.sum); }
    Wide wide() const { return sum; }
#endif
    // the rounded double of the sum times 2^exponent
    double value(int exponent) const { return wide_to_double(wide(), exponent); }
};
// the 63-bit integer of a value of a column with scale exponent e (rint(x 2^(63 - e)), as the int8 digits on the device)
inline int64_t scaled(double x, int e) { return int64_t(std::llrint(std::ldexp(x, 63 - e))); }

// The covariance of the sampled rows (genes x genes, float64) from blocks of `block_rows` rows: each block adds the
// rounded exact sums of the products of the 63-bit integers of its rows (scale exponent e) and the float sums of its
// values; finish() centers it, takes its n_pc largest axes and their offsets (the mean of the projection).
class HostPca {
  public:
    HostPca(int genes, int64_t block_rows, int e)
        : genes_(genes), block_rows_(block_rows), e_(e), covariance_(size_t(genes) * genes, 0.0), sum_(genes, 0.0),
          block_(size_t(block_rows) * genes), integers_(size_t(block_rows) * genes) {}
    // the host bytes of the PCA of `genes` genes in blocks of `block_rows` rows
    static size_t bytes(int genes, int64_t block_rows, int n_pc) {
        return (size_t(genes) * genes + 2 * size_t(genes) + size_t(block_rows) * genes + size_t(n_pc) * (genes + 2)) *
                   sizeof(double) + size_t(block_rows) * genes * sizeof(int64_t);
    }
    // one sampled row (genes values), in the order of the sample
    void add_row(const double* y) {
        for (int g = 0; g < genes_; ++g) block_[int64_t(g) * block_rows_ + filled_] = y[g];
        if (++filled_ == block_rows_) add_block();
    }
    // the n_pc axes (n_pc x genes) and offsets of the sampled rows (count rows in all); zero for a zero covariance
    void finish(int64_t count, int n_pc, double* axes, double* offset) {
        if (filled_) add_block();
        for (int64_t i = 0; i < int64_t(genes_) * genes_; ++i)
            covariance_[size_t(i)] -= sum_[size_t(i / genes_)] * sum_[size_t(i % genes_)] / double(count);
        std::fill(axes, axes + int64_t(n_pc) * genes_, 0.0);
        std::fill(offset, offset + n_pc, 0.0);
        if (!std::any_of(covariance_.begin(), covariance_.end(), [](double v) { return v != 0.0; })) return;
        std::vector<double> values(n_pc);
        eigen_host::symmetric_eigen(covariance_.data(), genes_, n_pc, values.data(), axes);
        for (int t = 0; t < n_pc; ++t)
            offset[t] = eigen_host::block_reduce(0, genes_, [&](int64_t g) {
                return axes[int64_t(t) * genes_ + g] * sum_[size_t(g)]; }) / double(count);
    }

  private:
    void add_block() {
        const int64_t filled = filled_;
        histogram_te::parallel_for(0, genes_, 1, [&](int64_t a0, int64_t a1) {
            for (int64_t a = a0; a < a1; ++a) {
                const double* x = block_.data() + a * block_rows_;
                int64_t* ia = integers_.data() + a * block_rows_;
                double s = 0.0;
                for (int64_t r = 0; r < filled; ++r) {
                    s += x[r];
                    ia[r] = scaled(x[r], e_);
                }
                sum_[size_t(a)] = sum_[size_t(a)] + s;
            }
        });
        histogram_te::parallel_for(0, genes_, 1, [&](int64_t a0, int64_t a1) {
            for (int64_t a = a0; a < a1; ++a) {
                const int64_t* ia = integers_.data() + a * block_rows_;
                for (int64_t b = 0; b <= a; ++b) {
                    const int64_t* ib = integers_.data() + b * block_rows_;
                    ExactSum x;
                    for (int64_t r = 0; r < filled; ++r) x.add(ia[r], ib[r]);
                    const double value = x.value(2 * e_ - 126);
                    covariance_[size_t(b * genes_ + a)] += value;
                    if (b != a) covariance_[size_t(a * genes_ + b)] += value;
                }
            }
        });
        filled_ = 0;
    }
    int genes_;
    int64_t block_rows_;
    int e_;
    int64_t filled_ = 0;
    std::vector<double> covariance_, sum_, block_;
    std::vector<int64_t> integers_;
};

}  // namespace histogram_te
