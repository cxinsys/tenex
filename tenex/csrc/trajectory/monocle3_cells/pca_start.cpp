// The principal-component start of the UMAP layout (pca_start.h). Build with -ffp-contract=off: the fused
// multiply-adds of the kernels are explicit std::fma, every other operation is rounded on its own.
//
// Method (Baglama and Reichel 2005). With A_c the column-centered input, the partial Lanczos bidiagonalisation
//     A_c P = Q B,    A_c^T Q = P B^T + r e_m^T
// builds orthonormal right vectors P (p x m), orthonormal left vectors Q (n x m) and an upper bidiagonal B
// (m x m); every new vector is reorthogonalised against all earlier ones. The singular triplets of B give Ritz
// approximations of the largest singular triplets of A_c. A Ritz value is accepted when its residual
// ||r|| |e_m^T u_i| is small next to the largest Ritz value and the value no longer moves between sweeps. The
// next sweep is augmented with the leading Ritz vectors: P <- [P V_k, r / ||r||], Q <- Q U_k, and B starts as
// diag(sigma_1..sigma_k) with the column ||r|| e_m^T U_k next to it.
#include "pca_start.h"

#include <algorithm>
#include "../../reference_float80.h"
#include <cmath>
#include <new>

#include "../../openblas_native/include/openblas033_native.h"
#include "../../openblas_native/include/openblas034_native.h"

namespace tnx_traj::mcells {
namespace {

using Wide = tnx_cpu::ReferenceFloat;   // the x87 extended format

constexpr int kComponents = 2;              // principal components returned
constexpr int kBasisMargin = 7;             // Lanczos vectors kept beyond the components
constexpr int64_t kSweepLimit = 1000;       // sweeps before the search is reported as not converged
constexpr double kAcceptance = 1e-5;        // relative residual and relative movement of an accepted Ritz value
constexpr double kBreakdown = 0x1.51cb453b95363p-42;   // (2^-52)^(4/5): a norm below it ends a Krylov space

// ---- vector kernels (the operation order of the OpenBLAS kernels at one thread) --------------------------------

// Euclidean norm: four x87 partial sums over the leading multiple of 8 (element i on sum i mod 4), the tail on the
// first sum, the partial sums combined as s3 + ((s0 + s2) + s1), the root taken in x87.
double euclidean_norm(const double* v, int64_t len) {
    if (len < 1) return 0.0;
    if (len == 1) return std::fabs(v[0]);
#if LDBL_MANT_DIG != 64 || defined(TNX_FORCE_PORTABLE_FLOAT80)
    return tnx_dpt::f80_nrm2_sequential(len, v);
#else
    Wide part[4] = {0.0L, 0.0L, 0.0L, 0.0L};
    const int64_t body = len - len % 8;
    int64_t i = 0;
    for (; i < body; ++i) {
        const Wide e = static_cast<Wide>(v[i]);
        part[i % 4] = part[i % 4] + e * e;
    }
    for (; i < len; ++i) {
        const Wide e = static_cast<Wide>(v[i]);
        part[0] = part[0] + e * e;
    }
    const Wide total = part[3] + ((part[0] + part[2]) + part[1]);
    return static_cast<double>(sqrtl(total));
#endif
}

// Inner product of unit-stride vectors: blocks of 32 on four 8-lane fused sums, then blocks of 16 on four 4-lane
// fused sums (seeded by folding each 8-lane sum in half), the lanes reduced, then the tail: plain products and
// sums over its leading multiple of 4, fused for the last len mod 4.
double inner_product(const double* x, const double* y, int64_t len) {
    double acc = 0.0;
    const int64_t blocked16 = len - len % 16;
    if (blocked16 > 0) {
        const int64_t blocked32 = blocked16 - blocked16 % 32;
        double wide_lane[4][8] = {};
        for (int64_t base = 0; base < blocked32; base += 32)
            for (int g = 0; g < 4; ++g)
                for (int l = 0; l < 8; ++l) {
                    const int64_t at = base + 8 * g + l;
                    wide_lane[g][l] = std::fma(x[at], y[at], wide_lane[g][l]);
                }
        double lane[4][4];
        for (int g = 0; g < 4; ++g)
            for (int l = 0; l < 4; ++l) lane[g][l] = wide_lane[g][l] + wide_lane[g][l + 4];
        for (int64_t base = blocked32; base < blocked16; base += 16)
            for (int g = 0; g < 4; ++g)
                for (int l = 0; l < 4; ++l) {
                    const int64_t at = base + 4 * g + l;
                    lane[g][l] = std::fma(x[at], y[at], lane[g][l]);
                }
        double folded[4];
        for (int l = 0; l < 4; ++l) folded[l] = ((lane[0][l] + lane[1][l]) + lane[2][l]) + lane[3][l];
        acc = (folded[0] + folded[2]) + (folded[1] + folded[3]);
    }
    const int64_t tail = len - blocked16;
    const int64_t unfused_end = blocked16 + (tail - tail % 4);
    int64_t i = blocked16;
    while (i < unfused_end) {
        acc = acc + x[i] * y[i];
        ++i;
    }
    while (i < len) {
        acc = std::fma(x[i], y[i], acc);
        ++i;
    }
    return acc;
}

// y <- y + s x, one fused operation per element.
void add_scaled(double s, const double* x, double* y, int64_t len) {
    for (int64_t i = 0; i < len; ++i) y[i] = std::fma(s, x[i], y[i]);
}

// v <- v s.
void scale_in_place(double s, double* v, int64_t len) {
    for (int64_t i = 0; i < len; ++i) v[i] = v[i] * s;
}

// out <- v s.
void scaled_copy(const double* v, double s, double* out, int64_t len) {
    for (int64_t i = 0; i < len; ++i) out[i] = v[i] * s;
}

// y <- s op(M) x + keep y with op(M) = M or M^T and M rows x cols column-major (keep is 0 or 1).
void matvec(bool transpose, int64_t rows, int64_t cols, double s, const double* m, const double* x, double keep,
            double* y) {
    const char op = transpose ? 'T' : 'N';
    const int r = static_cast<int>(rows), c = static_cast<int>(cols), unit = 1;
    tnx_ob033::dgemv(&op, &r, &c, &s, m, &r, x, &unit, &keep, y, &unit, 1);
}

// out (rows x cols) <- M (rows x depth, column-major) times the leading cols columns of R, each entry one fused
// chain over the depth index. R is depth x depth' column-major; with `rows_of_r` the columns of the product are
// the rows of R instead (R^T).
void times_small(int64_t rows, int64_t cols, int64_t depth, const double* m, const double* r, bool rows_of_r,
                 double* out) {
    for (int64_t j = 0; j < cols; ++j) {
        double* column = out + j * rows;
        for (int64_t i = 0; i < rows; ++i) {
            double chain = 0.0;
            for (int64_t l = 0; l < depth; ++l) {
                const double coefficient = rows_of_r ? r[j + l * depth] : r[l + j * depth];
                chain = std::fma(m[i + l * rows], coefficient, chain);
            }
            column[i] = chain;
        }
    }
}

// Makes v orthogonal to the first `count` columns of the orthonormal block (len x count): c = Y^T v, v <- v - Y c.
// `coefficients` is scratch storage.
void deflate(const double* block, int64_t count, int64_t len, double* v, std::vector<double>* coefficients) {
    if (count < 1) return;
    coefficients->resize(static_cast<size_t>(count));
    matvec(true, len, count, 1.0, block, v, 0.0, coefficients->data());
    matvec(false, len, count, -1.0, block, coefficients->data(), 1.0, v);
}

// ---- the centered input as an operator --------------------------------------------------------------------------

// A - 1 m^T for A (cells x dims, column-major) and the column means m, never formed.
struct CenteredInput {
    const double* matrix;
    const double* means;
    int64_t cells;
    int64_t dims;

    // out (cells) = A x - (m . x) 1
    void apply(const double* x, double* out) const {
        matvec(false, cells, dims, 1.0, matrix, x, 0.0, out);
        const double offset = inner_product(x, means, dims);
        for (int64_t i = 0; i < cells; ++i) out[i] = out[i] - offset;
    }
    // out (dims) = A^T y - (1 . y) m
    void apply_transposed(const double* y, double* out) const {
        matvec(true, cells, dims, 1.0, matrix, y, 0.0, out);
        double weight = 0.0;
        for (int64_t i = 0; i < cells; ++i) weight = weight + y[i];
        for (int64_t j = 0; j < dims; ++j) out[j] = out[j] - (weight * means[j]);
    }
};

// ---- singular value decomposition of the projected matrix ----------------------------------------------------

// The SVD of the m x m projected matrix B (column-major): singular values, the left singular vectors U as
// columns and the right singular vectors as the rows of V^T.
class ProjectedSvd {
public:
    std::vector<double> values, left, right_rows;

    explicit ProjectedSvd(int64_t order)
        : values(static_cast<size_t>(order)), left(static_cast<size_t>(order * order)),
          right_rows(static_cast<size_t>(order * order)), order_(order),
          input_(static_cast<size_t>(order * order), 0.0), pivots_(static_cast<size_t>(8 * order)) {
        // the workspace size depends on the order only: ask once and take the size the routine asks for
        double proposed = 0.0;
        run(&proposed, -1);
        workspace_.resize(static_cast<size_t>(std::max(1, static_cast<int>(proposed))));
    }

    void factor(const std::vector<double>& b) {
        input_ = b;   // the routine overwrites its input
        run(workspace_.data(), static_cast<int>(workspace_.size()));
    }

    // U(row, col)
    double left_entry(int64_t row, int64_t col) const { return left[static_cast<size_t>(row + col * order_)]; }

private:
    void run(double* work, int work_size) {
        const char thin = 'S';
        const int dim = static_cast<int>(order_);
        int info = 0;
        tnx_ob034::dgesdd(&thin, &dim, &dim, input_.data(), &dim, values.data(), left.data(), &dim,
                          right_rows.data(), &dim, work, &work_size, pivots_.data(), &info, 1);
    }

    int64_t order_;
    std::vector<double> input_, workspace_;
    std::vector<int> pivots_;
};

// ---- the augmented Lanczos bidiagonalisation ------------------------------------------------------------------

class AugmentedBidiagonalization {
public:
    AugmentedBidiagonalization(const CenteredInput& op, int64_t m, reference_rng::RngState* rng)
        : op_(op), m_(m), rng_(rng), p_(static_cast<size_t>(op.dims * m), 0.0),
          q_(static_cast<size_t>(op.cells * m), 0.0), r_(static_cast<size_t>(op.dims), 0.0),
          b_(static_cast<size_t>(m * m), 0.0) {}

    double* p_col(int64_t j) { return p_.data() + j * op_.dims; }
    double* q_col(int64_t j) { return q_.data() + j * op_.cells; }
    const std::vector<double>& projected() const { return b_; }

    // p_1: a random unit vector. False when the draw is too short to normalize.
    bool seed() {
        normal_fill(p_col(0), op_.dims);
        const double length = euclidean_norm(p_col(0), op_.dims);
        if (length < kBreakdown) return false;
        scale_in_place(1.0 / length, p_col(0), op_.dims);
        return true;
    }

    // q_j = A_c p_j made orthogonal to q_1..q_{j-1}, then normalized; returns its length before the scaling.
    double open(int64_t j) {
        double* q = q_col(j);
        op_.apply(p_col(j), q);
        deflate(q_.data(), j, op_.cells, q, &coefficients_);
        return euclidean_norm(q, op_.cells);
    }
    void normalize_left(int64_t j, double length) { scale_in_place(1.0 / length, q_col(j), op_.cells); }

    // Lanczos steps from column j (whose left vector is in place with diagonal entry alpha) to the last column;
    // fills B and leaves the residual r of the last step. Returns the last diagonal entry.
    double extend(int64_t j, double alpha) {
        for (;;) {
            residual_after(j, alpha);
            entry(j, j) = alpha;
            if (j + 1 == m_) return alpha;
            const double beta = next_right(j);
            entry(j, j + 1) = beta;
            alpha = next_left(j, beta);
            ++j;
        }
    }

    // ||r||, with r left divided by it; a length below the breakdown level counts as zero.
    double residual_length() {
        const double length = euclidean_norm(r_.data(), op_.dims);
        scale_in_place(1.0 / length, r_.data(), op_.dims);
        return length < kBreakdown ? 0.0 : length;
    }

    // Augments the next sweep with the leading k Ritz vectors: P_k <- P V_k, p_{k+1} <- r, Q_k <- Q U_k,
    // B <- diag(sigma_1..sigma_k) with the coupling column at column k. (The three updates touch separate storage.)
    void augment(int64_t k, const ProjectedSvd& svd, const std::vector<double>& coupling) {
        std::vector<double> rotated(static_cast<size_t>(op_.dims * k));
        times_small(op_.dims, k, m_, p_.data(), svd.right_rows.data(), true, rotated.data());
        std::copy(rotated.begin(), rotated.end(), p_.begin());
        std::copy(r_.begin(), r_.end(), p_col(k));

        std::vector<double> turned(static_cast<size_t>(op_.cells * k));
        times_small(op_.cells, k, m_, q_.data(), svd.left.data(), false, turned.data());
        std::copy(turned.begin(), turned.end(), q_.begin());

        std::fill(b_.begin(), b_.end(), 0.0);
        for (int64_t i = 0; i < k; ++i) {
            entry(i, i) = svd.values[static_cast<size_t>(i)];
            entry(i, k) = coupling[static_cast<size_t>(i)];
        }
    }

    // The leading `count` approximate left singular vectors Q U (cells x count, column-major).
    std::vector<double> left_vectors(const ProjectedSvd& svd, int64_t count) const {
        std::vector<double> out(static_cast<size_t>(op_.cells * count));
        times_small(op_.cells, count, m_, q_.data(), svd.left.data(), false, out.data());
        return out;
    }

private:
    double& entry(int64_t row, int64_t col) { return b_[static_cast<size_t>(row + col * m_)]; }

    void normal_fill(double* v, int64_t len) {
        for (int64_t i = 0; i < len; ++i) v[i] = 0.0 + 1.0 * rng_->norm();
    }

    // r = A_c^T q_j - alpha p_j, orthogonal to p_1..p_j.
    void residual_after(int64_t j, double alpha) {
        op_.apply_transposed(q_col(j), r_.data());
        add_scaled(-alpha, p_col(j), r_.data(), op_.dims);
        deflate(p_.data(), j + 1, op_.dims, r_.data(), &coefficients_);
    }

    // p_{j+1} = r / ||r||, returns beta_j = ||r||. When r has vanished the Krylov space is invariant: the step
    // continues with a random direction orthogonal to p_1..p_j and beta_j = 0.
    double next_right(int64_t j) {
        const double length = euclidean_norm(r_.data(), op_.dims);
        if (length < kBreakdown) {
            normal_fill(r_.data(), op_.dims);
            deflate(p_.data(), j + 1, op_.dims, r_.data(), &coefficients_);
            scaled_copy(r_.data(), 1.0 / euclidean_norm(r_.data(), op_.dims), p_col(j + 1), op_.dims);
            return 0.0;
        }
        scaled_copy(r_.data(), 1.0 / length, p_col(j + 1), op_.dims);
        return length;
    }

    // q_{j+1} = (A_c p_{j+1} - beta_j q_j) orthogonal to q_1..q_j and normalized, returns alpha_{j+1}; a vanished
    // vector is replaced by a random direction as in next_right.
    double next_left(int64_t j, double beta) {
        double* q = q_col(j + 1);
        op_.apply(p_col(j + 1), q);
        add_scaled(-beta, q_col(j), q, op_.cells);
        deflate(q_.data(), j + 1, op_.cells, q, &coefficients_);
        const double length = euclidean_norm(q, op_.cells);
        if (length < kBreakdown) {
            normal_fill(q, op_.cells);
            deflate(q_.data(), j + 1, op_.cells, q, &coefficients_);
            scale_in_place(1.0 / euclidean_norm(q, op_.cells), q, op_.cells);
            return 0.0;
        }
        scale_in_place(1.0 / length, q, op_.cells);
        return length;
    }

    const CenteredInput& op_;
    int64_t m_;
    reference_rng::RngState* rng_;
    std::vector<double> p_, q_, r_, b_, coefficients_;
};

// The coupling ||r|| e_m^T u_i of every Ritz vector, and how many Ritz values are accepted: coupling below
// kAcceptance times the largest Ritz value and movement since the last sweep below kAcceptance (relative).
int64_t accepted_values(const ProjectedSvd& svd, const std::vector<double>& last_values, double residual,
                        int64_t m, std::vector<double>* coupling) {
    double top = 0.0;
    for (const double sigma : svd.values) top = std::max(top, sigma);
    int64_t accepted = 0;
    for (int64_t i = 0; i < m; ++i) {
        const double sigma = svd.values[static_cast<size_t>(i)];
        const double rho = residual * svd.left_entry(m - 1, i);
        (*coupling)[static_cast<size_t>(i)] = rho;
        const double movement = std::fabs(last_values[static_cast<size_t>(i)] - sigma) / sigma;
        const bool small_coupling = std::fabs(rho) < kAcceptance * top;
        if (small_coupling && movement < kAcceptance) ++accepted;
    }
    return accepted;
}

// The number of Ritz vectors carried into the next sweep: no fewer than before, at least the components plus the
// accepted ones, and room for three Lanczos steps (m >= 6 on this path, so the interval is never empty).
int64_t carried_vectors(int64_t before, int64_t accepted, int64_t m) {
    const int64_t wanted = std::max(before, static_cast<int64_t>(kComponents) + accepted);
    return std::clamp(wanted, static_cast<int64_t>(1), m - 3);
}

// Column `col` of `out` (cells x 2, row-major) from the scores: centered by their mean and divided by their sample
// standard deviation. The deviation uses a mean refined by one correction pass and an x87 sum of squares.
void standardize_scores(const std::vector<double>& scores, int col, std::vector<double>* out) {
    const int64_t cells = static_cast<int64_t>(scores.size());
    const Wide count = static_cast<Wide>(cells);
    Wide total = 0.0L;
    for (const double s : scores) total = total + static_cast<Wide>(s);
    const Wide first_mean = total / count;
    Wide refined_mean = first_mean;
    if (std::isfinite(static_cast<double>(first_mean))) {
        Wide drift = 0.0L;
        for (const double s : scores) drift = drift + (static_cast<Wide>(s) - first_mean);
        refined_mean = first_mean + drift / count;
    }
    const double center = static_cast<double>(refined_mean);
    Wide squares = 0.0L;
    for (const double s : scores) {
        const double d = s - center;
        squares = squares + static_cast<Wide>(d) * static_cast<Wide>(d);
    }
    const double spread = std::sqrt(static_cast<double>(squares / static_cast<Wide>(cells - 1)));
    const double shift = static_cast<double>(first_mean);
    for (int64_t i = 0; i < cells; ++i)
        (*out)[static_cast<size_t>(2 * i + col)] = (scores[static_cast<size_t>(i)] - shift) / spread;
}

}  // namespace

Status pca_start(const double* X, int64_t n, int64_t p, reference_rng::RngState* rng, PcaStart* out,
                 Diagnostics* diagnostics) {
    if (X == nullptr || rng == nullptr || out == nullptr || n < 1 || p < 1) return Status::invalid_argument;
    if (p < 6 || n < p || n > 2147483647LL) {
        if (diagnostics)
            diagnostics->message = "the principal-component start of a disconnected graph needs at least 6 input "
                                   "dimensions and at least as many cells as dimensions";
        return Status::unsupported;
    }
    auto fail = [&](const char* why) {
        if (diagnostics) diagnostics->message = why;
        return Status::reference_error;
    };
    try {
        // column-major copy of X and its column means (x87 sums and division)
        std::vector<double> columns(static_cast<size_t>(n * p));
        std::vector<double> means(static_cast<size_t>(p));
        for (int64_t j = 0; j < p; ++j) {
            Wide total = 0.0L;
            double* column = columns.data() + j * n;
            for (int64_t i = 0; i < n; ++i) {
                column[i] = X[i * p + j];
                total = total + static_cast<Wide>(column[i]);
            }
            means[static_cast<size_t>(j)] = static_cast<double>(total / static_cast<Wide>(n));
        }
        const CenteredInput op{columns.data(), means.data(), n, p};
        const int64_t m = std::min<int64_t>(kComponents + kBasisMargin, std::min(n, p));

        AugmentedBidiagonalization lanczos(op, m, rng);
        ProjectedSvd svd(m);
        std::vector<double> last_values(static_cast<size_t>(m), 0.0), coupling(static_cast<size_t>(m));
        if (!lanczos.seed())
            return fail("the principal-component start cannot begin: the input maps its random start vector to "
                        "numerically zero");

        int64_t carried = 0, sweeps = 0;
        bool converged = false;
        for (;;) {
            // the first sweep starts from p_1, later ones after the carried Ritz vectors
            const int64_t from = sweeps == 0 ? 0 : carried;
            const double alpha = lanczos.open(from);
            if (from == 0 && alpha < kBreakdown)
                return fail("the principal-component start cannot continue: the centered input maps its start "
                            "vector to numerically zero (constant data)");
            lanczos.normalize_left(from, alpha);
            const double closing_alpha = lanczos.extend(from, alpha);
            svd.factor(lanczos.projected());
            const double residual = lanczos.residual_length();
            const int64_t accepted = accepted_values(svd, last_values, residual, m, &coupling);
            ++sweeps;
            if (accepted >= kComponents || closing_alpha == 0.0) {
                converged = true;
                break;
            }
            carried = carried_vectors(carried, accepted, m);
            last_values = svd.values;
            lanczos.augment(carried, svd, coupling);
            if (sweeps >= kSweepLimit) break;
        }

        const std::vector<double> left = lanczos.left_vectors(svd, kComponents);
        out->singular_values.assign(svd.values.begin(), svd.values.begin() + kComponents);
        out->restarts = sweeps;
        out->converged = converged;
        if (!converged && diagnostics)
            diagnostics->warnings.push_back("the truncated SVD of the principal-component start did not converge");
        out->coords.assign(static_cast<size_t>(n * 2), 0.0);
        std::vector<double> scores(static_cast<size_t>(n));
        for (int col = 0; col < kComponents; ++col) {
            const double sigma = svd.values[static_cast<size_t>(col)];
            const double* u = left.data() + col * n;
            for (int64_t i = 0; i < n; ++i) scores[static_cast<size_t>(i)] = u[i] * sigma;
            standardize_scores(scores, col, &out->coords);
        }
        if (std::any_of(out->coords.begin(), out->coords.end(), [](double v) { return std::isnan(v); }))
            return fail("the principal-component start is not defined (a score column without spread)");
        return Status::ok;
    } catch (const std::bad_alloc&) {
        return Status::out_of_memory;
    }
}

}  // namespace tnx_traj::mcells
