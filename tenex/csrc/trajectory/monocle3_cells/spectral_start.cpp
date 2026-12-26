// The spectral initial coordinates of the UMAP layout (spectral_start.h).
//
// Uses Spectra 0.9.0 (Copyright (C) 2016-2019 Yixuan Qiu) and Eigen 3.4.0 (MPL-2.0; see
// tenex/csrc/third_party/spectra and tenex/csrc/third_party/eigen). The Eigen headers are unmodified; of the Spectra
// headers only MatOp/internal/ArnoldiOp.h differs, by one constructor declaration written with the plain class
// name as C++20 requires (THIRD_PARTY_NOTICES, entry 23); no computation changes. Build without
// contraction and without AVX (the SSE2 width of the x86-64 baseline): the vectorized dot products, norms and
// products of the headers then run with the operation order of the reference build. Eigen runs single-threaded here.
#define EIGEN_MPL2_ONLY 1
#define EIGEN_DONT_PARALLELIZE 1
#include "spectral_start.h"

#include <algorithm>
#include <cmath>
#include <exception>
#include <new>

// This translation unit reproduces the SSE2 reference. Eigen's explicit
// NEON multiply-add intrinsic bypasses -ffp-contract=off.
#if defined(__aarch64__)
#include <arm_neon.h>
#pragma push_macro("vfmaq_n_f64")
#pragma push_macro("vfmaq_laneq_f64")
#pragma push_macro("vfmaq_f64")
#undef vfmaq_n_f64
#undef vfmaq_laneq_f64
#define vfmaq_n_f64(c, a, b) vaddq_f64((c), vmulq_n_f64((a), (b)))
#define vfmaq_laneq_f64(c, a, b, l) vaddq_f64((c), vmulq_laneq_f64((a), (b), (l)))
#undef vfmaq_f64
#define vfmaq_f64(c, a, b) vaddq_f64((c), vmulq_f64((a), (b)))
#endif
#include <Eigen/Core>
#if defined(__aarch64__)
#pragma pop_macro("vfmaq_f64")
#pragma pop_macro("vfmaq_n_f64")
#pragma pop_macro("vfmaq_laneq_f64")
#endif
#include <Eigen/SparseCore>
#include <Eigen/SparseCholesky>
#include <Spectra/SymEigsSolver.h>
#include <Spectra/SymEigsShiftSolver.h>

#if defined(__AVX__) || defined(__FMA__) || defined(__AVX512F__)
#error "spectral_start.cpp must be compiled without AVX and FMA (the arithmetic of the reference)"
#endif

namespace tnx_traj::mcells {
namespace {

// The lower triangle of the Laplacian with its diagonal, by columns (rows ascending; the diagonal first).
struct LowerLaplacian {
    int64_t n = 0;
    std::vector<int64_t> col_ptr;
    std::vector<int32_t> row;
    std::vector<double> value;
};

LowerLaplacian laplacian(const Csc& v) {
    const int64_t n = v.n;
    std::vector<double> scale(static_cast<size_t>(n));
    for (int64_t c = 0; c < n; ++c) {
        double s = 0.0;
        for (int64_t e = v.col_ptr[static_cast<size_t>(c)]; e < v.col_ptr[static_cast<size_t>(c + 1)]; ++e)
            s = s + v.value[static_cast<size_t>(e)];
        scale[static_cast<size_t>(c)] = std::sqrt(s);
    }
    LowerLaplacian l;
    l.n = n;
    l.col_ptr.assign(static_cast<size_t>(n + 1), 0);
    for (int64_t j = 0; j < n; ++j) {
        l.row.push_back(static_cast<int32_t>(j));
        l.value.push_back(1.0);
        for (int64_t e = v.col_ptr[static_cast<size_t>(j)]; e < v.col_ptr[static_cast<size_t>(j + 1)]; ++e) {
            const int32_t i = v.row[static_cast<size_t>(e)];
            if (i <= j) continue;
            // the entry (i, j) of the lower triangle: -((V(j, i) / D(j)) / D(i)), V symmetric
            const double x = v.value[static_cast<size_t>(e)];
            l.row.push_back(i);
            l.value.push_back(-((x / scale[static_cast<size_t>(j)]) / scale[static_cast<size_t>(i)]));
        }
        l.col_ptr[static_cast<size_t>(j + 1)] = static_cast<int64_t>(l.row.size());
    }
    return l;
}

// y = A x for the symmetric A of which the lower triangle (with the diagonal) is stored: the columns in order; in a
// column the diagonal term, then the gathered sum of the entries below it, while each entry below it adds its
// scattered term to the row below.
class LowerProduct {
public:
    explicit LowerProduct(const LowerLaplacian& l) : l_(l) {}
    Eigen::Index rows() const { return l_.n; }
    Eigen::Index cols() const { return l_.n; }
    void perform_op(const double* x, double* y) const {
        const int64_t n = l_.n;
        std::fill(y, y + n, 0.0);
        for (int64_t j = 0; j < n; ++j) {
            int64_t e = l_.col_ptr[static_cast<size_t>(j)];
            const int64_t end = l_.col_ptr[static_cast<size_t>(j + 1)];
            while (e < end && l_.row[static_cast<size_t>(e)] < j) ++e;
            if (e < end && l_.row[static_cast<size_t>(e)] == j) {
                y[j] = y[j] + (1.0 * l_.value[static_cast<size_t>(e)]) * x[j];
                ++e;
            }
            double t = 0.0;
            const double xj = x[j];
            for (; e < end; ++e) {
                const int32_t i = l_.row[static_cast<size_t>(e)];
                const double a = l_.value[static_cast<size_t>(e)];
                t = t + a * x[i];
                y[i] = y[i] + a * xj;
            }
            y[j] = y[j] + 1.0 * t;
        }
    }

private:
    const LowerLaplacian& l_;
};

// (A - sigma I)^-1 x by a sparse LDL^T factorization of the lower triangle.
class LowerShiftSolve {
public:
    explicit LowerShiftSolve(const LowerLaplacian& l) : n_(l.n) {
        std::vector<Eigen::Triplet<double>> entries;
        entries.reserve(l.value.size());
        for (int64_t j = 0; j < l.n; ++j)
            for (int64_t e = l.col_ptr[static_cast<size_t>(j)]; e < l.col_ptr[static_cast<size_t>(j + 1)]; ++e)
                entries.emplace_back(static_cast<int>(l.row[static_cast<size_t>(e)]), static_cast<int>(j),
                                     l.value[static_cast<size_t>(e)]);
        matrix_.resize(static_cast<Eigen::Index>(l.n), static_cast<Eigen::Index>(l.n));
        matrix_.setFromTriplets(entries.begin(), entries.end());
    }
    Eigen::Index rows() const { return n_; }
    Eigen::Index cols() const { return n_; }
    void set_shift(double sigma) {
        Eigen::SparseMatrix<double> identity(n_, n_);
        identity.setIdentity();
        Eigen::SparseMatrix<double> shifted = matrix_ - sigma * identity;
        solver_.compute(shifted);
        ok_ = solver_.info() == Eigen::Success;
    }
    void perform_op(const double* x, double* y) const {
        Eigen::Map<const Eigen::VectorXd> in(x, n_);
        Eigen::Map<Eigen::VectorXd> out(y, n_);
        out.noalias() = solver_.solve(in);
    }
    bool ok() const { return ok_; }

private:
    Eigen::Index n_;
    Eigen::SparseMatrix<double> matrix_;
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>, Eigen::Lower> solver_;
    bool ok_ = false;
};

constexpr int kVectors = 3;           // the trivial vector and the two coordinates
constexpr int64_t kMaxRestarts = 1000;
constexpr double kTolerance = 1e-4;

// The two columns from the converged pairs: the positions of the two largest eigenvalues (decreasing, equal values
// in position order), reversed.
void take_columns(const Eigen::VectorXd& values, const Eigen::MatrixXd& vectors, SpectralStart* out) {
    const int64_t count = values.size();
    std::vector<int64_t> order(static_cast<size_t>(count));
    for (int64_t i = 0; i < count; ++i) order[static_cast<size_t>(i)] = i;
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return values[a] > values[b]; });
    const int64_t first = order[1], second = order[0];
    const int64_t n = vectors.rows();
    out->vectors.assign(static_cast<size_t>(n * 2), 0.0);
    for (int64_t i = 0; i < n; ++i) {
        out->vectors[static_cast<size_t>(2 * i)] = vectors(i, first);
        out->vectors[static_cast<size_t>(2 * i + 1)] = vectors(i, second);
    }
    out->values.assign(values.data(), values.data() + count);
    out->solved = true;
}

}  // namespace

Status spectral_start(const Csc& v, SpectralStart* out, Diagnostics* diagnostics) {
    if (out == nullptr) return Status::invalid_argument;
    *out = SpectralStart{};
    const int64_t n = v.n;
    if (n < 3) return Status::ok;
    try {
        const LowerLaplacian l = laplacian(v);
        const Eigen::Index ncv = static_cast<Eigen::Index>(std::min<int64_t>(n, std::max<int64_t>(2 * kVectors + 1, 20)));
        bool done = false;
        try {
            LowerProduct op(l);
            Spectra::SymEigsSolver<double, Spectra::SMALLEST_MAGN, LowerProduct> solver(&op, kVectors, ncv);
            solver.init();
            const Eigen::Index converged = solver.compute(kMaxRestarts, kTolerance);
            if (converged >= 2) {
                take_columns(solver.eigenvalues(), solver.eigenvectors(), out);
                done = true;
            }
        } catch (const std::bad_alloc&) {
            throw;
        } catch (const std::exception&) {
            done = false;
        }
        if (!done) {
            try {
                LowerShiftSolve op(l);
                Spectra::SymEigsShiftSolver<double, Spectra::LARGEST_MAGN, LowerShiftSolve> solver(&op, kVectors, ncv,
                                                                                                   1e-9);
                if (op.ok()) {
                    solver.init();
                    const Eigen::Index converged = solver.compute(kMaxRestarts, kTolerance);
                    if (converged >= 2) {
                        take_columns(solver.eigenvalues(), solver.eigenvectors(), out);
                        out->shift_invert = true;
                    }
                }
            } catch (const std::bad_alloc&) {
                throw;
            } catch (const std::exception&) {
            }
        }
        if (!out->solved && diagnostics)
            diagnostics->warnings.push_back("the spectral initialization did not converge; the layout starts from "
                                            "uniform random coordinates");
        return Status::ok;
    } catch (const std::bad_alloc&) {
        return Status::out_of_memory;
    }
}

}  // namespace tnx_traj::mcells
