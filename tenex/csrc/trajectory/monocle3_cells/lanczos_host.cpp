// The host operations of the thick-restart Lanczos method (lanczos.h), with the arithmetic of the device operations of
// monocle3_cells_cuda.cu. Build with -ffp-contract=off.
#include "lanczos.h"

#include <new>

#include "../common/parallel_ranges.h"

namespace tnx_traj::mcells::lanczos {
namespace {

class HostOps {
public:
    HostOps(const int64_t* row_ptr, const int32_t* col, const double* val, int64_t n, int m, int64_t threads)
        : row_ptr_(row_ptr), col_(col), val_(val), n_(n), m_(m), threads_(threads),
          blocks_((n + kBlockRows - 1) / kBlockRows), basis_(static_cast<size_t>(m + 1) * n),
          scratch_(static_cast<size_t>(m) * n), w_(static_cast<size_t>(n)) {}

    void start(const std::vector<double>& x) { w_ = x; }

    void spmv(int j) {
        const double* x = column(j);
        parallel_ranges(n_, threads_, 4096, [&](int64_t begin, int64_t end) {
            for (int64_t i = begin; i < end; ++i) {
                double s = 0.0;
                for (int64_t e = row_ptr_[i]; e < row_ptr_[i + 1]; ++e) s = s + val_[e] * x[col_[e]];
                w_[static_cast<size_t>(i)] = s;
            }
        });
    }

    void dots(int count, std::vector<double>* h) { block_dots(basis_.data(), count, w_.data(), h); }

    double norm_w() {
        std::vector<double> h;
        block_dots(w_.data(), 1, w_.data(), &h);
        return std::sqrt(h[0]);
    }

    void subtract(const std::vector<double>& h, int count) {
        parallel_ranges(n_, threads_, 4096, [&](int64_t begin, int64_t end) {
            for (int64_t i = begin; i < end; ++i) {
                double s = 0.0;
                for (int c = 0; c < count; ++c) s = s + basis_[static_cast<size_t>(c) * n_ + i] * h[static_cast<size_t>(c)];
                w_[static_cast<size_t>(i)] = w_[static_cast<size_t>(i)] - s;
            }
        });
    }

    void scale_w_into(int target, double factor) {
        double* out = column(target);
        for (int64_t i = 0; i < n_; ++i) out[i] = w_[static_cast<size_t>(i)] * factor;
    }

    void combine(const std::vector<double>& S, int m, int l) {
        parallel_ranges(n_, threads_, 4096, [&](int64_t begin, int64_t end) {
            for (int64_t i = begin; i < end; ++i)
                for (int c = 0; c < l; ++c) {
                    double s = 0.0;
                    for (int r = 0; r < m; ++r)
                        s = s + basis_[static_cast<size_t>(r) * n_ + i] * S[static_cast<size_t>(c) * m + r];
                    scratch_[static_cast<size_t>(c) * n_ + i] = s;
                }
        });
    }

    void keep(int kept, int from) {
        std::copy(scratch_.begin(), scratch_.begin() + static_cast<int64_t>(kept) * n_, basis_.begin());
        std::copy(column(from), column(from) + n_, column(kept));
    }

    void result(int count, std::vector<double>* out) {
        out->assign(scratch_.begin(), scratch_.begin() + static_cast<int64_t>(count) * n_);
    }

private:
    double* column(int c) { return basis_.data() + static_cast<int64_t>(c) * n_; }

    // h[c] = the sum over the blocks in order of the block sums of columns c of V (count columns, n apart) times x:
    // in a block, lane t sums the rows t, t + 256, ... in order, then the lanes are added pairwise by halving.
    void block_dots(const double* V, int count, const double* x, std::vector<double>* h) {
        std::vector<double> partial(static_cast<size_t>(blocks_) * count);
        parallel_ranges(blocks_, threads_, 1, [&](int64_t b0, int64_t b1) {
            double lanes[kBlockLanes];
            for (int64_t b = b0; b < b1; ++b) {
                const int64_t r0 = b * kBlockRows, r1 = std::min(n_, r0 + kBlockRows);
                for (int c = 0; c < count; ++c) {
                    const double* v = V + static_cast<int64_t>(c) * n_;
                    for (int t = 0; t < kBlockLanes; ++t) {
                        double s = 0.0;
                        for (int64_t i = r0 + t; i < r1; i += kBlockLanes) s = s + v[i] * x[i];
                        lanes[t] = s;
                    }
                    for (int stride = kBlockLanes / 2; stride > 0; stride /= 2)
                        for (int t = 0; t < stride; ++t) lanes[t] = lanes[t] + lanes[t + stride];
                    partial[static_cast<size_t>(b) * count + c] = lanes[0];
                }
            }
        });
        h->assign(static_cast<size_t>(count), 0.0);
        for (int c = 0; c < count; ++c) {
            double s = 0.0;
            for (int64_t b = 0; b < blocks_; ++b) s = s + partial[static_cast<size_t>(b) * count + c];
            (*h)[static_cast<size_t>(c)] = s;
        }
    }

    const int64_t* row_ptr_;
    const int32_t* col_;
    const double* val_;
    int64_t n_;
    int m_;
    int64_t threads_;
    int64_t blocks_;
    std::vector<double> basis_, scratch_, w_;
};

}  // namespace

bool largest_eigenpairs_host(const int64_t* row_ptr, const int32_t* col, const double* val, int64_t n, int m,
                             int wanted, double tolerance, int max_restarts, int64_t threads,
                             std::vector<double>* vectors, std::vector<double>* values) {
    try {
        HostOps ops(row_ptr, col, val, n, std::min<int64_t>(m, n) , std::max<int64_t>(1, threads));
        return largest_eigenpairs(ops, n, static_cast<int>(std::min<int64_t>(m, n)), wanted, tolerance, max_restarts,
                                  vectors, values);
    } catch (const std::bad_alloc&) {
        return false;
    }
}

}  // namespace tnx_traj::mcells::lanczos
