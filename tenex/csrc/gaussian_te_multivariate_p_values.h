// The p-values of the partial correlations of TNX-mGTE (multivariate_gaussian_te(p_values=True)): one driver for the
// CPU (histogram_te_multivariate_cpu.cpp) and the CUDA extension (gaussian_te_cuda.cu). Every value is computed by an
// element function of this header (host and device; the CPU module is compiled without contraction and the CUDA
// module with --fmad=false), each element by one thread in a fixed order of IEEE operations, so the CPU and every GPU
// give the same bits. The cells of a call are taken in launches of whole cells; a sum over the rows of the cells is
// the sum over the cells in their order of the sum over the rows of each cell in their order, and a sum over the cells
// adds the value of each cell in their order. So no value depends on the cells of a launch, the free memory, the
// threads or the GPU model.
//
// Model (that of the scores): for target g the least-squares fit without an intercept of its standardized log1p value
// at t + tau on [y_now = its own value at t, the sources except g, the PCs] at t over the valid rows of all cells.
// The columns are taken in this order and a column whose pivot (its residual given the kept columns before it) is at
// or below kVarianceFloor of its variance is dropped (the rule of the scores). Z = [sources, PCs] is shared by the
// targets: its cross products A = Z'Z are factorized once (kept columns K0, inverse Ai). A target fits through the
// Frisch-Waugh-Lovell form from Ai (O(m^2)): b = Ai c (c = Z'y_now), rn2 = y_now'y_now - c'b, P_00 = 1 / rn2,
// P_z0 = -b / rn2, P_zz = Ai + b b' / rn2; a target that is a source s of K0 takes the inverse without s,
// Ai - Ai e_s e_s' Ai / Ai_ss. The full-set pivot 1 / P_jj of a column is at most its pivot in the order of the
// columns, so when every full-set pivot is above the floor the target keeps y_now and the columns of its design. A
// target where that check fails (a column that y_now makes dependent, a dependent column of Z after the source of the
// target) takes the factorization of its own (p x p) matrix in the order of the columns (the fallback).
//
// Tests. A target g with p_g kept columns and C cells takes the cell-cluster sandwich when C >= max(20, p_g + 2): with
// q the influence column of source j (the residual of source j given the other kept columns, X P e_j, up to the
// scale P_jj) and e the residual of the target, u_c = sum_t q_t e_t and w_c = (sum_t q_t^2)(sum_t e_t^2) over the
// rows of cell c, V_j = C / (C - p_g) sum_c u_c^2 and the t law at nu = max(1, (C_eff - 1)(C - p_g) / C),
// C_eff = (sum_c w_c)^2 / sum_c w_c^2. Fewer cells take the Bartlett adjustment of TNX-GTE: F = C sum_c X_c /
// (sum_c e_c^2 sum_c q_c^2), X_c = sum_k w_k |Q_k|^2 |E_k|^2 / L over the zero-padded spectra of length L of the cell,
// F = max(F, the largest F of a cell), nu the smallest nu of a cell (2 F^2 / V of the one cell when C = 1), divided
// by tau for tau >= 2, df_r = max(1, N / max(1, F) - p_g), and the t law at min(df_r, nu) for
// t^2 = df_r (RSS_reduced - RSS_full) / RSS_full. q of source j for a target of the shared design is
// Z Ai e_j - (b_j / rn2) r with r = y_now - Z b; for a target that is source s, Z Ai e_j - (Ai_sj / Ai_ss) Z Ai e_s
// - (b_j / rn2) r; for a target of the fallback, Z_K Ai_K e_j - (b_j / rn2) r with the inverse of its own kept
// columns K (shared by the targets with the same K). The two-sided t tail is bartlett::f_tail (m = 1).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include "gaussian_te_bartlett.h"
#include "gaussian_te_common.h"
#include "gaussian_te_fixed_math.h"

namespace gaussian_te {
namespace mgte_p {

constexpr double kRelationFloor = 1e-6;   // a dependent column with a larger coefficient makes a source not identifiable
constexpr int kMinClusterCells = 20;      // the cell-cluster test from max(20, p_g + 2) cells

// The mode of a target (Fits::mode): the shared design of Z, the shared design without the source of the target, or
// the factorization of its own matrix.
constexpr int kShared = 0;
constexpr int kWithoutSource = 1;
constexpr int kOwn = 2;

GTE_HOST_DEVICE double infinity() { return std::numeric_limits<double>::infinity(); }
// v is neither infinite nor NaN (v - v is 0 only for a finite v)
GTE_HOST_DEVICE bool finite(double v) { return v - v == 0.0; }

// ------------------------------------------------------------------------------------------------ series
// The standardized log1p series of one gene of one cell: x_t = log1p(a_t), a_t = decay a_(t-1) + v_t when filtered
// (a_-1 = 0) else v_t; out_t = (x_t - mean) / sd with the mean and the root mean square deviation over the steps in
// order. A series whose values are all the same is 0 (as in the scores: its rounded mean can differ from its value,
// which must not turn a constant into unit deviations), and so is a series without spread.
template <typename T>
GTE_HOST_DEVICE void standardize(const T* in, int64_t in_stride, double* out, int64_t out_stride, int steps,
                                 double decay, bool filtered) {
    double sum = 0.0, activity = 0.0, first = 0.0;
    bool varies = false;
    for (int t = 0; t < steps; ++t) {
        const double v = double(in[int64_t(t) * in_stride]);
        activity = filtered ? decay * activity + v : v;
        const double x = fixed_math::log1p(activity);
        out[int64_t(t) * out_stride] = x;
        sum = sum + x;
        if (t == 0) first = x;
        else varies = varies || x != first;
    }
    if (!varies) {
        for (int t = 0; t < steps; ++t) out[int64_t(t) * out_stride] = 0.0;
        return;
    }
    const double mean = sum / double(steps);
    double square = 0.0;
    for (int t = 0; t < steps; ++t) {
        const double d = out[int64_t(t) * out_stride] - mean;
        square = square + d * d;
    }
    const double sd = sqrt(square / double(steps));
    for (int t = 0; t < steps; ++t) {
        double& x = out[int64_t(t) * out_stride];
        x = sd > 0.0 ? (x - mean) / sd : 0.0;
    }
}

// u (cells, steps, genes) and s (cells, steps, k) of a launch from its counts (cells, steps, genes) in their type (a
// count becomes a double as it is read).
template <typename T>
struct SeriesOp {
    const T* counts;
    double* u;
    double* s;
    const int64_t* sources;
    int64_t cells, steps, genes, k;
    double decay;
    bool filtered;
    GTE_HOST_DEVICE void operator()(int64_t i) const {
        if (i < cells * genes) {
            const int64_t c = i / genes, g = i - c * genes;
            standardize(counts + c * steps * genes + g, genes, u + c * steps * genes + g, genes, int(steps), 0.0,
                        false);
        } else {
            const int64_t e = i - cells * genes, c = e / k, j = e - c * k;
            standardize(counts + c * steps * genes + sources[j], genes, s + c * steps * k + j, k, int(steps), decay,
                        filtered);
        }
    }
};

// ------------------------------------------------------------------------------------------------ PCA
// The sum of the sampled rows of each gene: per cell of the launch the sum over its sampled rows in order (rows
// [row_start[c], row_start[c + 1]) of `steps_of`), added to the total in the order of the cells.
struct PcaSumOp {
    const double* u;
    const int64_t* row_start;
    const int64_t* step_of;
    double* sums;
    int64_t cells, steps, genes;
    GTE_HOST_DEVICE void operator()(int64_t g) const {
        double total = sums[g];
        for (int64_t c = 0; c < cells; ++c) {
            double part = 0.0;
            for (int64_t r = row_start[c]; r < row_start[c + 1]; ++r)
                part = part + u[(c * steps + step_of[r]) * genes + g];
            total = total + part;
        }
        sums[g] = total;
    }
};

// (i, j), j <= i, of index e of the lower triangle in row order.
GTE_HOST_DEVICE void lower_pair(int64_t e, int64_t& i, int64_t& j) {
    int64_t r = int64_t((sqrt(8.0 * double(e) + 1.0) - 1.0) / 2.0);
    while ((r + 1) * (r + 2) / 2 <= e) ++r;
    while (r * (r + 1) / 2 > e) --r;
    i = r;
    j = e - r * (r + 1) / 2;
}

// The scatter of the sampled rows about their mean, element (i, j) of the lower triangle and its mirror.
struct PcaScatterOp {
    const double* u;
    const int64_t* row_start;
    const int64_t* step_of;
    const double* mean;
    double* scatter;
    int64_t cells, steps, genes;
    GTE_HOST_DEVICE void operator()(int64_t e) const {
        int64_t i, j;
        lower_pair(e, i, j);
        double total = scatter[i * genes + j];
        const double mi = mean[i], mj = mean[j];
        for (int64_t c = 0; c < cells; ++c) {
            double part = 0.0;
            for (int64_t r = row_start[c]; r < row_start[c + 1]; ++r) {
                const double* row = u + (c * steps + step_of[r]) * genes;
                part = part + (row[i] - mi) * (row[j] - mj);
            }
            total = total + part;
        }
        scatter[i * genes + j] = total;
        scatter[j * genes + i] = total;
    }
};

struct DivideOp {
    double* values;
    double divisor;
    GTE_HOST_DEVICE void operator()(int64_t i) const { values[i] = values[i] / divisor; }
};

struct FillOp {
    double* values;
    double value;
    GTE_HOST_DEVICE void operator()(int64_t i) const { values[i] = value; }
};

// The largest magnitude of each row of an n x n matrix (row i into out[i], the columns in order).
struct RowMaxAbsOp {
    const double* a;
    double* out;
    int64_t n;
    GTE_HOST_DEVICE void operator()(int64_t i) const {
        double v = 0.0;
        for (int64_t j = 0; j < n; ++j) {
            const double x = fabs(a[i * n + j]);
            if (x > v || x != x) v = x;
        }
        out[i] = v;
    }
};

// The diagonal of an n x n matrix.
struct DiagonalOp {
    const double* a;
    double* d;
    int64_t n;
    GTE_HOST_DEVICE void operator()(int64_t i) const { d[i] = a[i * n + i]; }
};

// The PCA axes (genes x pcs, column c the eigenvector of the c-th largest eigenvalue; 0 for an eigenvalue at or
// below 0) from the `pcs` largest eigenvalues in ascending order and their eigenvectors (vector t at vectors + t n).
struct AxesOp {
    const double* values;
    const double* vectors;
    double* axes;
    int64_t genes, pcs;
    GTE_HOST_DEVICE void operator()(int64_t i) const {
        const int64_t g = i / pcs, c = i - g * pcs, t = pcs - 1 - c;
        axes[i] = values[t] > 0.0 ? vectors[t * genes + g] : 0.0;
    }
};

// ------------------------------------------------------------------------------------------------ design
// Z (cells, t_eff, m) of a launch: the sources at t, then the PCs at t (sum over the genes in order of the centered
// value times the axis).
struct DesignOp {
    const double* u;
    const double* s;
    const double* mean;
    const double* axes;
    double* z;
    int64_t steps, genes, k, pcs, t_eff, first_now;
    GTE_HOST_DEVICE void operator()(int64_t i) const {
        const int64_t m = k + pcs;
        const int64_t row = i / m, a = i - row * m, c = row / t_eff, t = first_now + (row - c * t_eff);
        if (a < k) {
            z[i] = s[(c * steps + t) * k + a];
            return;
        }
        const int64_t pc = a - k;
        const double* x = u + (c * steps + t) * genes;
        double v = 0.0;
        for (int64_t g = 0; g < genes; ++g) v = v + (x[g] - mean[g]) * axes[g * pcs + pc];
        z[i] = v;
    }
};

// The sums of the cells are taken in two steps that keep the order of every sum: a part op computes the value of each
// cell of a chunk of cells (part[c outputs + o], each cell by its own threads), then an add op adds the values of the
// cells of the chunk to the total of each output in the order of the cells. The chunk changes no value.

// The cross products of pass 1 of a chunk of cells: part[c, a, col] for the m x (m + 2 genes) columns
// [Z, y_future, y_now], the sum over the lagged rows of cell c in order.
struct CrossPartOp {
    const double* z;
    const double* u;
    double* part;
    int64_t steps, genes, m, t_eff, first_now, first_future, first_cell;
    GTE_HOST_DEVICE void operator()(int64_t i) const {
        const int64_t width = m + 2 * genes, outputs = m * width, c = i / outputs, o = i - c * outputs;
        const int64_t a = o / width, col = o - a * width, cell = first_cell + c;
        const double* za = z + cell * t_eff * m + a;
        const double* b;
        int64_t stride;
        if (col < m) {
            b = z + cell * t_eff * m + col;
            stride = m;
        } else {
            const bool future = col < m + genes;
            const int64_t g = future ? col - m : col - m - genes;
            b = u + (cell * steps + (future ? first_future : first_now)) * genes + g;
            stride = genes;
        }
        double v = 0.0;
        for (int64_t t = 0; t < t_eff; ++t) v = v + za[t * m] * b[t * stride];
        part[i] = v;
    }
};

struct CrossAddOp {
    const double* part;
    double* zz;      // m x m
    double* zy;      // m x genes (future)
    double* zn;      // m x genes (present)
    int64_t cells, genes, m;
    GTE_HOST_DEVICE void operator()(int64_t o) const {
        const int64_t width = m + 2 * genes, outputs = m * width, a = o / width, col = o - a * width;
        double* out = col < m ? zz + a * m + col : (col < m + genes ? zy + a * genes + (col - m)
                                                                       : zn + a * genes + (col - m - genes));
        double total = *out;
        for (int64_t c = 0; c < cells; ++c) total = total + part[c * outputs + o];
        *out = total;
    }
};

// The moments of each target in each cell of a chunk: part[c, v, g] for sum y_now^2, sum y_future y_now and
// sum y_future^2 over the lagged rows of the cell.
struct MomentsPartOp {
    const double* u;
    double* part;
    int64_t steps, genes, t_eff, first_now, first_future, first_cell;
    GTE_HOST_DEVICE void operator()(int64_t i) const {
        const int64_t c = i / genes, g = i - c * genes, cell = first_cell + c;
        const double* now = u + (cell * steps + first_now) * genes + g;
        const double* fut = u + (cell * steps + first_future) * genes + g;
        double pnn = 0.0, pfn = 0.0, pff = 0.0;
        for (int64_t t = 0; t < t_eff; ++t) {
            const double x = now[t * genes], y = fut[t * genes];
            pnn = pnn + x * x;
            pfn = pfn + y * x;
            pff = pff + y * y;
        }
        part[(c * 3) * genes + g] = pnn;
        part[(c * 3 + 1) * genes + g] = pfn;
        part[(c * 3 + 2) * genes + g] = pff;
    }
};

struct AddCellsOp {
    const double* part;
    double* total;
    int64_t cells, outputs;
    GTE_HOST_DEVICE void operator()(int64_t o) const {
        double v = total[o];
        for (int64_t c = 0; c < cells; ++c) v = v + part[c * outputs + o];
        total[o] = v;
    }
};

// The cells of a chunk whose part values (per_cell of each) fill about kPartValues values (at least one cell): enough
// threads for a device, and a buffer bounded by the shape.
constexpr int64_t kPartValues = int64_t(1) << 22;
inline int64_t part_cells(int64_t cells, int64_t per_cell) {
    return std::max<int64_t>(1, std::min<int64_t>(cells, (kPartValues + per_cell - 1) / std::max<int64_t>(1, per_cell)));
}

// ------------------------------------------------------------------------------------------------ factorization
// A batch of symmetric p x p matrices (row-major, a + b p p; the lower triangle is read) factorized in the order of the
// columns with the drop rule of the scores, then inverted: step j takes the pivot of column j (PivotOp), scales its
// column (ColumnOp) and updates the trailing lower triangle (UpdateOp); each element receives its subtractions in the
// order of the steps, so the factor is that of the sequential right-looking loop. InverseLowerOp makes X = L^-1 column
// by column, InverseOp P = X' X (each element a sum over the rows in order); the dropped rows and columns are 0.
struct PivotOp {
    double* a;
    const double* variance;
    int* keep;
    int64_t p, j;
    GTE_HOST_DEVICE void operator()(int64_t b) const {
        double* m = a + b * p * p;
        const double d = m[j * p + j];
        const bool kept = d > kVarianceFloor * variance[b * p + j];
        keep[b * p + j] = kept ? 1 : 0;
        m[j * p + j] = kept ? sqrt(d) : 0.0;
    }
};

struct ColumnOp {
    double* a;
    const int* keep;
    int64_t p, j;
    GTE_HOST_DEVICE void operator()(int64_t e) const {
        const int64_t rest = p - j - 1, b = e / rest, i = j + 1 + (e - b * rest);
        double* m = a + b * p * p;
        m[i * p + j] = keep[b * p + j] ? m[i * p + j] / m[j * p + j] : 0.0;
    }
};

struct UpdateOp {
    double* a;
    int64_t p, j;
    GTE_HOST_DEVICE void operator()(int64_t e) const {
        const int64_t rest = p - j - 1, pairs = rest * (rest + 1) / 2, b = e / pairs;
        int64_t i, c;
        lower_pair(e - b * pairs, i, c);
        i += j + 1;
        c += j + 1;
        double* m = a + b * p * p;
        m[i * p + c] = m[i * p + c] - m[i * p + j] * m[c * p + j];
    }
};

struct InverseLowerOp {
    const double* a;
    const int* keep;
    double* x;
    int64_t p;
    GTE_HOST_DEVICE void operator()(int64_t e) const {
        const int64_t b = e / p, j = e - b * p;
        const double* l = a + b * p * p;
        double* xb = x + b * p * p;
        const int* kb = keep + b * p;
        for (int64_t i = 0; i < p; ++i) {
            double v = 0.0;
            if (kb[i] && kb[j] && i >= j) {
                if (i == j) {
                    v = 1.0 / l[j * p + j];
                } else {
                    double acc = 0.0;
                    for (int64_t h = j; h < i; ++h) acc = acc - l[i * p + h] * xb[h * p + j];
                    v = acc / l[i * p + i];
                }
            }
            xb[i * p + j] = v;
        }
    }
};

struct InverseOp {
    const double* x;
    double* inverse;
    int64_t p;
    GTE_HOST_DEVICE void operator()(int64_t e) const {
        const int64_t pairs = p * (p + 1) / 2, b = e / pairs;
        int64_t i, j;
        lower_pair(e - b * pairs, i, j);
        const double* xb = x + b * p * p;
        double v = 0.0;
        for (int64_t h = i; h < p; ++h) v = v + xb[h * p + i] * xb[h * p + j];
        inverse[b * p * p + i * p + j] = v;
        inverse[b * p * p + j * p + i] = v;
    }
};

// ------------------------------------------------------------------------------------------------ fits
// The fit of each target. Outputs over the genes (column g of each array): beta (m + 1, row 0 y_now), bn (m, the
// regression of y_now on the kept columns of Z), coef (k, b_j / rn2 of each source), pdiag (k, P_jj), tested (k),
// p_act (kept columns), mode (kShared, kWithoutSource or kOwn; a target whose check fails is marked kOwn and fitted
// by OwnFitOp).
struct Fits {
    double* beta;
    double* bn;
    double* coef;
    double* pdiag;
    unsigned char* tested;
    int* p_act;
    int* mode;
};

struct Cross {
    const double* zz;        // A, m x m
    const double* zy;        // m x genes
    const double* zn;        // m x genes
    const double* moments;   // 3 x genes
    const int64_t* source_of_gene;
    int64_t genes, k, m;
    double n_obs;
};

// The FWL fit of target g (one thread). shared_inverse: Ai (m x m, 0 outside K0), keep0: K0, dependent_after:
// the largest column of Z dropped by K0 with variance above zero (-1 for none). work: 4 m doubles of this target at
// stride `targets` (work[(v m + a) targets + local]).
struct FwlFitOp {
    Cross x;
    const double* ai;
    const int* keep0;
    int64_t dependent_after;
    Fits out;
    double* work;
    int64_t first, targets;
    GTE_HOST_DEVICE void operator()(int64_t local) const {
        const int64_t g = first + local, G = x.genes, m = x.m, k = x.k;
        const int64_t self = x.source_of_gene[g];
        const bool without = self >= 0 && keep0[self];
        auto in_design = [&](int64_t a) { return keep0[a] && a != self; };
        auto w = [&](int64_t v, int64_t a) -> double& { return work[(v * m + a) * targets + local]; };
        if (without && dependent_after > self) {
            out.mode[g] = kOwn;
            return;
        }
        const double a_ss = without ? ai[self * m + self] : 1.0;
        // b = Ai_D c and h = Ai_D f (w(0) and w(1)), Ai_D the inverse of the design columns D
        auto apply = [&](const double* vec, int64_t vec_stride, int64_t slot) {
            double side = 0.0;
            if (without)
                for (int64_t a = 0; a < m; ++a)
                    if (in_design(a)) side = side + ai[self * m + a] * vec[a * vec_stride];
            for (int64_t r = 0; r < m; ++r) {
                double v = 0.0;
                if (in_design(r)) {
                    for (int64_t a = 0; a < m; ++a)
                        if (in_design(a)) v = v + ai[r * m + a] * vec[a * vec_stride];
                    if (without) v = v - ai[r * m + self] * (side / a_ss);
                }
                w(slot, r) = v;
            }
        };
        auto ai_diag = [&](int64_t a) {
            double d = ai[a * m + a];
            if (without) d = d - ai[self * m + a] * ai[self * m + a] / a_ss;
            return d;
        };
        apply(x.zn + g, G, 0);
        apply(x.zy + g, G, 1);
        const double n = x.moments[g], fn = x.moments[G + g], ff = x.moments[2 * G + g];
        const bool y_kept = n > kVarianceFloor * n;
        double rn2 = 0.0;
        int kept = 0;
        if (y_kept) {
            double cb = 0.0;
            for (int64_t a = 0; a < m; ++a)
                if (in_design(a)) cb = cb + x.zn[a * G + g] * w(0, a);
            rn2 = n - cb;
            if (!(rn2 > 0.0)) {
                out.mode[g] = kOwn;
                return;
            }
        }
        for (int64_t a = 0; a < m; ++a) {
            if (!in_design(a)) continue;
            ++kept;
            const double b = w(0, a);
            const double pv = y_kept ? ai_diag(a) + b * b / rn2 : ai_diag(a);
            if (!(pv > 0.0) || !(1.0 / pv > kVarianceFloor * x.zz[a * m + a])) {
                out.mode[g] = kOwn;
                return;
            }
            w(2, a) = pv;
        }
        double beta0 = 0.0;
        if (y_kept) {
            double fb = 0.0;
            for (int64_t a = 0; a < m; ++a)
                if (in_design(a)) fb = fb + x.zy[a * G + g] * w(0, a);
            beta0 = (fn - fb) / rn2;
        }
        out.beta[g] = beta0;
        for (int64_t a = 0; a < m; ++a) {
            const bool d = in_design(a);
            const double b = d && y_kept ? w(0, a) : 0.0;
            out.beta[(1 + a) * G + g] = d ? w(1, a) - b * beta0 : 0.0;
            out.bn[a * G + g] = b;
            if (a < k) {
                out.coef[a * G + g] = y_kept ? b / rn2 : 0.0;
                out.pdiag[a * G + g] = d ? w(2, a) : 0.0;
                out.tested[a * G + g] = d ? 1 : 0;
            }
        }
        // A dependent column (dropped, with variance) that a kept source enters with a coefficient above
        // kRelationFloor in its regression on the kept columns makes that source not identifiable.
        for (int64_t dep = 0; dep < m; ++dep) {
            if (in_design(dep) || dep == self || !(x.zz[dep * m + dep] / x.n_obs > kVarianceFloor)) continue;
            apply(x.zz + dep, m, 3);     // Ai_D v_z (v_z: column dep of A; its entries outside D are not read)
            double bv = 0.0;
            if (y_kept)
                for (int64_t a = 0; a < m; ++a)
                    if (in_design(a)) bv = bv + w(0, a) * x.zz[a * m + dep];
            const double scale = y_kept ? (bv - x.zn[dep * G + g]) / rn2 : 0.0;
            for (int64_t j = 0; j < k; ++j) {
                if (!in_design(j)) continue;
                const double rel = w(3, j) + (y_kept ? w(0, j) * scale : 0.0);
                if (fabs(rel) > kRelationFloor) out.tested[j * G + g] = 0;
            }
        }
        if (!(ff / x.n_obs > kVarianceFloor))
            for (int64_t j = 0; j < k; ++j) out.tested[j * G + g] = 0;
        out.p_act[g] = kept + (y_kept ? 1 : 0);
        out.mode[g] = without ? kWithoutSource : kShared;
    }
};

// The (p x p) matrices of the targets of the fallback (target own[b]): [[y_now'y_now, c'], [c, A]] with the row and
// the column of the source of the target set to 0, and their diagonals (the variances of the drop rule).
struct OwnMatrixOp {
    Cross x;
    const int64_t* own;
    double* a;
    double* variance;
    int64_t p;
    GTE_HOST_DEVICE void operator()(int64_t e) const {
        const int64_t b = e / (p * p), r = (e / p) % p, c = e % p, g = own[b], G = x.genes, m = x.m;
        const int64_t self = x.source_of_gene[g] >= 0 ? x.source_of_gene[g] + 1 : -1;
        double v;
        if (r == 0 && c == 0) v = x.moments[g];
        else if (r == 0) v = x.zn[(c - 1) * G + g];
        else if (c == 0) v = x.zn[(r - 1) * G + g];
        else v = x.zz[(r - 1) * m + c - 1];
        if (r == self || c == self) v = 0.0;
        a[e] = v;
        if (r == c) variance[b * p + r] = v;
    }
};

// The outputs of a target of the fallback from the inverse P of its matrix (one thread; after the factorization of
// OwnMatrixOp): beta = P rhs, coef = -P[1:, 0], bn = coef / P_00, P_jj, tested (the relation check on P), p_act, and
// its kept columns (keep_out, p values at keep_out + b p).
struct OwnFitOp {
    Cross x;
    const int64_t* own;
    const double* inverse;
    const int* keep;
    Fits out;
    unsigned char* keep_out;
    int64_t p;
    GTE_HOST_DEVICE void operator()(int64_t b) const {
        const int64_t g = own[b], G = x.genes, m = x.m, k = x.k;
        const int64_t self = x.source_of_gene[g] >= 0 ? x.source_of_gene[g] + 1 : -1;
        const double* P = inverse + b * p * p;
        const int* kb = keep + b * p;
        auto rhs = [&](int64_t i) { return i == 0 ? x.moments[G + g] : (i == self ? 0.0 : x.zy[(i - 1) * G + g]); };
        // (the original entry (i, j) of the matrix, as OwnMatrixOp)
        auto original = [&](int64_t r, int64_t c) {
            if (r == self || c == self) return 0.0;
            if (r == 0 && c == 0) return x.moments[g];
            if (r == 0) return x.zn[(c - 1) * G + g];
            if (c == 0) return x.zn[(r - 1) * G + g];
            return x.zz[(r - 1) * m + c - 1];
        };
        int kept = 0;
        for (int64_t i = 0; i < p; ++i) {
            double v = 0.0;
            for (int64_t j = 0; j < p; ++j) v = v + P[i * p + j] * rhs(j);
            out.beta[i * G + g] = v;
            kept += kb[i];
            keep_out[b * p + i] = (unsigned char)kb[i];
        }
        const double pyy = P[0];
        for (int64_t a = 0; a < m; ++a) {
            const double cf = -P[(1 + a) * p];
            out.bn[a * G + g] = pyy > 0.0 ? cf / pyy : 0.0;
            if (a < k) {
                out.coef[a * G + g] = cf;
                out.pdiag[a * G + g] = P[(1 + a) * p + 1 + a];
                out.tested[a * G + g] = (unsigned char)kb[1 + a];
            }
        }
        for (int64_t dep = 1; dep < p; ++dep) {
            if (kb[dep] || !(original(dep, dep) / x.n_obs > kVarianceFloor)) continue;
            for (int64_t j = 0; j < k; ++j) {
                double rel = 0.0;
                for (int64_t i = 0; i < p; ++i) rel = rel + P[(1 + j) * p + i] * original(i, dep);
                if (fabs(rel) > kRelationFloor) out.tested[j * G + g] = 0;
            }
        }
        if (!(x.moments[2 * G + g] / x.n_obs > kVarianceFloor))
            for (int64_t j = 0; j < k; ++j) out.tested[j * G + g] = 0;
        out.p_act[g] = kept;
    }
};

// ------------------------------------------------------------------------------------------------ pass 2
// The residuals of the targets of a block of genes [first_gene, first_gene + block_genes) on the rows of a launch:
// e = (y_future - y_now beta_0) - sum_a Z_a beta_a and r = y_now - sum_a Z_a bn_a (sums over the columns in order),
// at e[row block_genes + g - first_gene].
struct ResidualOp {
    const double* z;
    const double* u;
    const double* beta;
    const double* bn;
    double* e;
    double* r;
    int64_t steps, genes, m, t_eff, first_now, first_future, first_gene, block_genes;
    GTE_HOST_DEVICE void operator()(int64_t i) const {
        const int64_t row = i / block_genes, local = i - row * block_genes, g = first_gene + local;
        const int64_t c = row / t_eff, t = row - c * t_eff;
        const double* zr = z + row * m;
        const double now = u[(c * steps + first_now + t) * genes + g];
        const double fut = u[(c * steps + first_future + t) * genes + g];
        double fit = 0.0, fit_n = 0.0;
        for (int64_t a = 0; a < m; ++a) {
            fit = fit + zr[a] * beta[(1 + a) * genes + g];
            fit_n = fit_n + zr[a] * bn[a * genes + g];
        }
        e[i] = (fut - now * beta[g]) - fit;
        r[i] = now - fit_n;
    }
};

// The sum of squares of the residual of each target in each cell (e_ss, cells x genes).
struct CellSquaresOp {
    const double* e;
    double* e_ss;
    int64_t genes, t_eff;
    GTE_HOST_DEVICE void operator()(int64_t i) const {
        const int64_t c = i / genes, g = i - c * genes;
        const double* ec = e + c * t_eff * genes + g;
        double v = 0.0;
        for (int64_t t = 0; t < t_eff; ++t) v = v + ec[t * genes] * ec[t * genes];
        e_ss[i] = v;
    }
};

// rss of each target of a block of genes: the sum over the cells in order (e_ss of the block, cells x block_genes).
struct RssOp {
    const double* e_ss;
    double* rss;
    int64_t cells, block_genes, first_gene;
    GTE_HOST_DEVICE void operator()(int64_t local) const {
        double v = rss[first_gene + local];
        for (int64_t c = 0; c < cells; ++c) v = v + e_ss[c * block_genes + local];
        rss[first_gene + local] = v;
    }
};

// Q (rows, k) = Z W[:, 0:k], W the inverse of a design (m x m, row stride w_stride; its first k columns are those of
// the sources), sums over the columns in order.
struct InfluenceOp {
    const double* z;
    const double* w;
    double* q;
    int64_t m, k, w_stride;
    GTE_HOST_DEVICE void operator()(int64_t i) const {
        const int64_t row = i / k, col = i - row * k;
        const double* zr = z + row * m;
        double v = 0.0;
        for (int64_t a = 0; a < m; ++a) v = v + zr[a] * w[a * w_stride + col];
        q[i] = v;
    }
};

// The matrices of the kept columns of the design groups (batch b: A with the rows and columns outside pattern b set
// to 0; pattern b at patterns + b m) and their diagonals (the variances of the drop rule).
struct GroupMatrixOp {
    const double* zz;
    const unsigned char* patterns;
    double* a;
    double* variance;
    int64_t m;
    GTE_HOST_DEVICE void operator()(int64_t e) const {
        const int64_t b = e / (m * m), r = (e / m) % m, c = e % m;
        const unsigned char* pattern = patterns + b * m;
        const double v = pattern[r] && pattern[c] ? zz[r * m + c] : 0.0;
        a[e] = v;
        if (r == c) variance[b * m + r] = v;
    }
};

// The pairs of one test over a set of targets (targets[t], source j of pair t k + j). The influence column of a pair
// is q[:, j], for a target of kWithoutSource q[:, j] - (Ai_sj / Ai_ss) q[:, s] (s its source), minus coef r[:, g]; it is
// tested against the residual e[:, g]. q holds the k columns of the design of the targets (Z W).
struct Pair {
    int64_t col2, g, acc;
    double alpha, coef;
};

struct PairSet {
    const int64_t* targets;
    const int* mode;
    const int64_t* source_of_gene;
    const double* ai;
    const double* coef;
    int64_t k, m, genes;
    int64_t first_gene, block_genes;   // the block of genes whose residuals (and spectra) the launch holds
    GTE_HOST_DEVICE int64_t local(int64_t g) const { return g - first_gene; }
    GTE_HOST_DEVICE Pair at(int64_t t, int64_t j) const {
        const int64_t g = targets[t];
        Pair pr{-1, g, j * genes + g, 0.0, coef[j * genes + g]};
        if (mode[g] == kWithoutSource) {
            const int64_t s = source_of_gene[g];
            pr.col2 = s;
            pr.alpha = ai[s * m + j] / ai[s * m + s];
        }
        return pr;
    }
};

// The cell-cluster values of the pairs in each cell of a chunk: part[(c pairs + i) 2 + 0] = u_c = sum_t q_t e_t and
// part[... + 1] = sum_t q_t^2 over the lagged rows of the cell (q the influence column of the pair).
struct ClusterPartOp {
    PairSet pairs;
    const double* q;
    const double* r;
    const double* e;
    double* part;
    int64_t n_pairs, t_eff, first_cell;
    GTE_HOST_DEVICE void operator()(int64_t index) const {
        const int64_t k = pairs.k, width = pairs.block_genes, c = index / n_pairs, i = index - c * n_pairs, j = i % k;
        const Pair pr = pairs.at(i / k, j);
        const int64_t g = pairs.local(pr.g);
        double a = 0.0, qq = 0.0;
        for (int64_t t = 0; t < t_eff; ++t) {
            const int64_t row = (first_cell + c) * t_eff + t;
            double v = q[row * k + j];
            if (pr.col2 >= 0) v = v - pr.alpha * q[row * k + pr.col2];
            const double res = v - pr.coef * r[row * width + g];
            a = a + res * e[row * width + g];
            qq = qq + res * res;
        }
        part[2 * index] = a;
        part[2 * index + 1] = qq;
    }
};

// The cell-cluster sums of the pairs over the cells of a chunk in their order: u2 += u_c^2, w1 += w_c, w2 += w_c^2,
// w_c = (sum_t q_t^2)(sum_t e_t^2).
struct ClusterAddOp {
    PairSet pairs;
    const double* part;
    const double* e_ss;
    double* u2;
    double* w1;
    double* w2;
    int64_t n_pairs, cells, first_cell;
    GTE_HOST_DEVICE void operator()(int64_t i) const {
        const int64_t k = pairs.k, width = pairs.block_genes;
        const Pair pr = pairs.at(i / k, i % k);
        const int64_t g = pairs.local(pr.g);
        double s_u2 = u2[pr.acc], s_w1 = w1[pr.acc], s_w2 = w2[pr.acc];
        for (int64_t c = 0; c < cells; ++c) {
            const double a = part[2 * (c * n_pairs + i)], qq = part[2 * (c * n_pairs + i) + 1];
            const double w = qq * e_ss[(first_cell + c) * width + g];
            s_u2 = s_u2 + a * a;
            s_w1 = s_w1 + w;
            s_w2 = s_w2 + w * w;
        }
        u2[pr.acc] = s_u2;
        w1[pr.acc] = s_w1;
        w2[pr.acc] = s_w2;
    }
};

// ------------------------------------------------------------------------------------------------ Bartlett
// The radix-2 FFT of length L = 2^bits of one series of a cell (zero-padded), in place in re/im (cells, L, cols) at
// column `col` (stride cols): the bit-reversed copy, then the butterflies stage by stage with the twiddles W_L^j of
// the table (twiddle of gaussian_te_bartlett.h). The series of column col: column col of x (rows x cols) for
// col < first_cols, else column col - first_cols of y (rows x y_cols).
struct SpectrumOp {
    const double* x;
    const double* y;
    const double* twiddle;   // L / 2 pairs (re, im)
    double* re;
    double* im;
    int64_t t_eff, first_cols, y_cols, length;
    int bits;
    GTE_HOST_DEVICE void operator()(int64_t i) const {
        const int64_t cols = first_cols + y_cols, c = i / cols, col = i - c * cols;
        const double* src = col < first_cols ? x + c * t_eff * first_cols + col
                                             : y + c * t_eff * y_cols + (col - first_cols);
        const int64_t stride = col < first_cols ? first_cols : y_cols;
        double* xr = re + c * length * cols + col;
        double* xi = im + c * length * cols + col;
        for (int64_t t = 0; t < length; ++t) {
            const int64_t to = bartlett::bit_reverse(t, bits);
            xr[to * cols] = t < t_eff ? src[t * stride] : 0.0;
            xi[to * cols] = 0.0;
        }
        for (int64_t half = 1; half < length; half <<= 1)
            for (int64_t b = 0; b < length / 2; ++b) {
                int64_t top, bottom, j;
                bartlett::butterfly_of(b, half, length, top, bottom, j);
                const double wr = twiddle[2 * j], wi = twiddle[2 * j + 1];
                const double ar = xr[bottom * cols], ai = xi[bottom * cols];
                const double br = ar * wr - ai * wi;
                const double bi = ar * wi + ai * wr;
                const double tr = xr[top * cols], ti = xi[top * cols];
                xr[top * cols] = tr + br;
                xi[top * cols] = ti + bi;
                xr[bottom * cols] = tr - br;
                xi[bottom * cols] = ti - bi;
            }
    }
};

// The Bartlett values of the pairs in each cell of a chunk: part[(c pairs + i) 3 + 0..2] = sum_t q_t^2,
// X_c = sum_k w_k |Q_k|^2 |E_k|^2 / L and Y_c = sum_k w_k (|Q_k|^2 |E_k|^2)^2 / L. The spectra: those of q
// (cells, L, k) and those of r and e of every gene (cells, L, 2 genes), of the cells of the launch.
struct BartlettPartOp {
    PairSet pairs;
    const double* q;
    const double* r;
    const double* q_re;
    const double* q_im;
    const double* g_re;
    const double* g_im;
    double* part;
    int64_t n_pairs, t_eff, length, first_cell;
    GTE_HOST_DEVICE void operator()(int64_t index) const {
        const int64_t k = pairs.k, width = pairs.block_genes, c = index / n_pairs, i = index - c * n_pairs, j = i % k;
        const Pair pr = pairs.at(i / k, j);
        const int64_t g = pairs.local(pr.g);
        const int64_t half = length / 2, cr = g, ce = width + g, cell = first_cell + c;
        double qq = 0.0;
        for (int64_t t = 0; t < t_eff; ++t) {
            const int64_t row = cell * t_eff + t;
            double v = q[row * k + j];
            if (pr.col2 >= 0) v = v - pr.alpha * q[row * k + pr.col2];
            const double res = v - pr.coef * r[row * width + g];
            qq = qq + res * res;
        }
        double x_sum = 0.0, y_sum = 0.0;
        for (int64_t f = 0; f <= half; ++f) {
            const double* qr = q_re + (cell * length + f) * k;
            const double* qi = q_im + (cell * length + f) * k;
            const double* gr = g_re + (cell * length + f) * 2 * width;
            const double* gi = g_im + (cell * length + f) * 2 * width;
            double sr = qr[j], si = qi[j];
            if (pr.col2 >= 0) {
                sr = sr - pr.alpha * qr[pr.col2];
                si = si - pr.alpha * qi[pr.col2];
            }
            sr = sr - pr.coef * gr[cr];
            si = si - pr.coef * gi[cr];
            const double ps = sr * sr + si * si;
            const double pe = gr[ce] * gr[ce] + gi[ce] * gi[ce];
            const double product = ps * pe;
            const double weight = bartlett::frequency_weight(f, half);
            x_sum = x_sum + product * weight;
            y_sum = y_sum + (product * product) * weight;
        }
        part[3 * index] = qq;
        part[3 * index + 1] = x_sum / double(length);
        part[3 * index + 2] = y_sum / double(length);
    }
};

// The Bartlett sums of the pairs over the cells of a chunk in their order: cross += X_c, source_ss += sum q^2, the
// largest F of a cell, the smallest nu of a cell, and for a single cell the variance of its F.
struct BartlettAddOp {
    PairSet pairs;
    const double* part;
    const double* e_ss;
    double* cross;
    double* source_ss;
    double* cell_f;
    double* cell_nu;
    double* single_v;
    int64_t n_pairs, cells, first_cell, t_eff, total_cells;
    GTE_HOST_DEVICE void operator()(int64_t i) const {
        const int64_t k = pairs.k, width = pairs.block_genes;
        const Pair pr = pairs.at(i / k, i % k);
        const int64_t g = pairs.local(pr.g);
        double s_cross = cross[pr.acc], s_source = source_ss[pr.acc], s_f = cell_f[pr.acc], s_nu = cell_nu[pr.acc];
        double s_single = single_v[pr.acc];
        for (int64_t c = 0; c < cells; ++c) {
            const double* v = part + 3 * (c * n_pairs + i);
            const double qq = v[0], x_c = v[1], y_c = v[2];
            const double e_c = e_ss[(first_cell + c) * width + g];
            s_cross = s_cross + x_c;
            s_source = s_source + qq;
            if (t_eff > 1) {
                const bool informative = e_c > 0.0 && qq > 0.0 && y_c > 0.0;
                const double f_c = informative ? x_c / (e_c * qq) : -infinity();
                const double nu_c = informative ? ((2.0 * x_c) * x_c) * double(t_eff) / y_c : infinity();
                if (f_c > s_f) s_f = f_c;
                if (nu_c < s_nu) s_nu = nu_c;
                if (total_cells == 1)
                    s_single = informative ? y_c / (e_c * e_c * qq * qq * double(t_eff)) : 0.0;
            }
        }
        cross[pr.acc] = s_cross;
        source_ss[pr.acc] = s_source;
        cell_f[pr.acc] = s_f;
        cell_nu[pr.acc] = s_nu;
        single_v[pr.acc] = s_single;
    }
};

// ------------------------------------------------------------------------------------------------ p-values
struct Accumulators {
    const double* rss;
    const double* u2;
    const double* w1;
    const double* w2;
    const double* cross;
    const double* source_ss;
    const double* cell_f;
    const double* cell_nu;
    const double* single_v;
};

struct PValueOp {
    Accumulators acc;
    const double* beta;
    const double* pdiag;
    const unsigned char* tested;
    const int* p_act;
    const void* correlation;   // float32 or float64 (correlation_float32)
    bool correlation_float32;
    const int64_t* sources;
    double* p;
    int64_t genes, cells, tau;
    double n_obs;
    GTE_HOST_DEVICE void operator()(int64_t i) const {
        const int64_t j = i / genes, g = i - j * genes;
        if (sources[j] == g) {
            p[i] = 1.0;
            return;
        }
        const double r = correlation_float32 ? double(static_cast<const float*>(correlation)[i])
                                             : static_cast<const double*>(correlation)[i];
        const double rss = acc.rss[g], beta = beta_of(j, g), diag = pdiag[i];
        const double pact = double(p_act[g]), C = double(cells);
        const double drop_ss = beta * beta / (diag > 0.0 ? diag : 1.0);
        const double reduced = rss + drop_ss;
        const bool valid = tested[i] && diag > 0.0 && finite(reduced) && reduced > kVarianceFloor * n_obs &&
                           finite(r) && r != 0.0;
        const bool exact_fit = rss <= (kVarianceFloor * kVarianceFloor) * reduced;
        double value;
        if (cells >= kMinClusterCells && pact + 2.0 <= C) {
            const double share = (C - pact) / C;
            const double var = acc.u2[i] / (share > 1e-300 ? share : 1e-300);
            const double independent = rss * diag / n_obs;
            const bool informative = finite(var) && var > kVarianceFloor * independent && var > 0.0;
            const double w2 = acc.w2[i];
            const double c_eff = (acc.w1[i] * acc.w1[i]) / (w2 > 0.0 ? w2 : 1.0);
            double nu = (c_eff - 1.0) * share;
            if (!(nu >= 1.0)) nu = 1.0;
            const double t = fabs(beta) / sqrt(informative ? var : 1.0);
            value = informative ? bartlett::f_tail(t * t, nu, 1) : 1.0;
        } else {
            const double both = rss * acc.source_ss[i];
            const double f_pool = both > 0.0 ? C * acc.cross[i] / both : 0.0;
            double f_value, nu;
            if (cells == 1) {
                const double v = acc.single_v[i];
                f_value = f_pool;
                nu = v > 0.0 ? 2.0 * f_value * f_value / v : infinity();
            } else {
                f_value = f_pool > acc.cell_f[i] ? f_pool : acc.cell_f[i];
                nu = acc.cell_nu[i];
            }
            if (tau >= 2) nu = nu / double(tau);
            const double f_eff = f_value > 1.0 ? f_value : 1.0;
            double df_r = n_obs / f_eff - pact;
            if (!(df_r >= 1.0)) df_r = 1.0;
            double df = df_r < nu ? df_r : nu;
            if (!(df >= 1.0)) df = 1.0;
            value = bartlett::f_tail(df_r * drop_ss / (rss > 0.0 ? rss : 1.0), df, 1);
        }
        if (!finite(value)) value = 1.0;
        if (value < kSmallestPValue) value = kSmallestPValue;
        if (value > 1.0) value = 1.0;
        if (exact_fit) value = kSmallestPValue;
        p[i] = valid ? value : 1.0;
    }
    GTE_HOST_DEVICE double beta_of(int64_t j, int64_t g) const { return beta[(1 + j) * genes + g]; }
};

// ------------------------------------------------------------------------------------------------ driver
// The plan of a call (from Python, tenex.multivariate._p_value_plan): the cells of a launch and the targets of a block
// of the FWL fits and of the fallback. The report: cells_per_launch, launches, cluster_targets, bartlett_targets,
// own_targets, design_groups.
struct Plan {
    int64_t launch_cells;
    int64_t target_block;
    int64_t own_block;
    bool resident;     // one launch of all cells whose series and design stay in memory from the PCA to the tests
    int64_t gene_block;   // the targets whose residuals, spectra and part sums of the tests a launch holds at once
};

// The series (u, s) and the design (z) of the cells of a launch.
struct Launch {
    at::Tensor u, s, z;
};

// Backend: device (at::Device), foreach(n, op), zero(data, bytes), copy(target, source, bytes) (within the memory of
// the backend), pca_scatter(op) (PcaScatterOp over the lower triangle: each element in the order of the op), eigen(a,
// n, count, values, vectors), checkpoint(), release() (the unused cached memory back to the device between the parts
// of the call; nothing on the host). The driver allocates through PyTorch and copies between
// the host and the device, but runs no kernel of PyTorch: every value comes from the element functions above.
// The host score path shares the design, drop rules and residuals with the tests.
// Score-only calls skip all influence columns, Fourier transforms and test accumulators.
struct ScoreRequest {
    at::Tensor te;
    bool tests;
    bool mixed;
};

template <class Backend>
std::tuple<at::Tensor, std::vector<int64_t>> run(Backend& be, const at::Tensor& counts_in,
                                                 const std::vector<int64_t>& source_list,
                                                 const at::Tensor& correlation_in, int64_t tau, int64_t burn_in,
                                                 double decay, bool filtered, int64_t pcs,
                                                 const std::vector<int64_t>& pca_rows, const Plan& plan,
                                                 at::Tensor* tested_out = nullptr, ScoreRequest* scores = nullptr) {
    const bool tests = !scores || scores->tests;
    const auto f64 = at::TensorOptions().dtype(at::kDouble).device(be.device);
    const auto i32 = at::TensorOptions().dtype(at::kInt).device(be.device);
    const auto u8 = at::TensorOptions().dtype(at::kByte).device(be.device);
    // the inputs, checked before any work (the public entry checks them too; these entries are reachable directly)
    TORCH_CHECK_VALUE(counts_in.dim() == 3 && counts_in.is_contiguous() && counts_in.numel() > 0,
                      "counts must be a non-empty contiguous (cells, time, genes) tensor");
    {
        const at::ScalarType type = counts_in.scalar_type();
        const bool floating = type == at::kFloat || type == at::kDouble;
        const bool integral = !counts_in.is_floating_point() && !c10::isComplexType(type) && type != at::kBool &&
                              !c10::isQIntType(type) && (c10::isSignedType(type) || counts_in.element_size() < 8);
        TORCH_CHECK_VALUE(floating || integral, "counts must have an integer, float32 or float64 dtype; got ", type);
    }
    const int64_t C = counts_in.size(0), S = counts_in.size(1), G = counts_in.size(2), k = int64_t(source_list.size());
    TORCH_CHECK_VALUE(k >= 1, "sources must not be empty");
    {
        std::vector<char> seen(size_t(G), 0);
        for (int64_t j : source_list) {
            TORCH_CHECK_VALUE(j >= 0 && j < G, "source index ", j, " outside the ", G, " genes");
            TORCH_CHECK_VALUE(!seen[size_t(j)], "source index ", j, " given twice");
            seen[size_t(j)] = 1;
        }
    }
    TORCH_CHECK_VALUE(tau >= 1 && burn_in >= 0 && tau + burn_in < S,
                      "tau and burn_in must leave at least one lagged row in each cell");
    TORCH_CHECK_VALUE(pcs >= 0 && pcs <= G, "n_components must be between 0 and the number of genes");
    TORCH_CHECK_VALUE(decay >= 0.0 && decay < 1.0 && (decay > 0.0) == filtered, "the decay of the half-life is invalid");
    for (size_t r = 0; r < pca_rows.size(); ++r) {
        TORCH_CHECK_VALUE(pca_rows[r] >= 0 && pca_rows[r] < C * S, "a PCA row lies outside the ", C * S, " rows");
        TORCH_CHECK_VALUE(r == 0 || pca_rows[r - 1] <= pca_rows[r], "the PCA rows must be sorted");
    }
    TORCH_CHECK_VALUE(correlation_in.is_contiguous() && correlation_in.dim() == 2 && correlation_in.size(0) == k &&
                          correlation_in.size(1) == G &&
                          (correlation_in.scalar_type() == at::kDouble || correlation_in.scalar_type() == at::kFloat),
                      "the correlation must be a contiguous float32 or float64 matrix of ", k, " sources x ", G,
                      " genes");
    const int64_t m = k + pcs, p = m + 1, T = S - tau - burn_in, f0 = burn_in, f1 = burn_in + tau;
    const double n_obs = double(C * T);
    const int64_t launch = std::max<int64_t>(1, std::min<int64_t>(plan.launch_cells, C));
    auto zeros_of = [&](std::initializer_list<int64_t> shape, const at::TensorOptions& options) {
        at::Tensor t = at::empty(shape, options);
        be.zero(t.data_ptr(), size_t(t.numel()) * t.element_size());
        return t;
    };
    auto zeros = [&](int64_t n) { return zeros_of({std::max<int64_t>(n, 1)}, f64); };
    auto filled = [&](int64_t n, double value) {
        at::Tensor t = at::empty({std::max<int64_t>(n, 1)}, f64);
        be.foreach(t.numel(), FillOp{t.data_ptr<double>(), value});
        return t;
    };
    auto upload = [&](const std::vector<int64_t>& v) {
        auto host = at::empty({int64_t(std::max<size_t>(v.size(), 1))}, at::TensorOptions().dtype(at::kLong));
        std::copy(v.begin(), v.end(), host.data_ptr<int64_t>());
        return host.to(be.device);
    };
    be.release();
    std::vector<int64_t> source_of(G, -1);
    for (int64_t j = 0; j < k; ++j) source_of[source_list[j]] = j;
    at::Tensor sources = upload(source_list), source_of_gene = upload(source_of);
    std::vector<int64_t> report_launches{0};

    // the float64 counts, the series and the design of the cells [c0, c1) (the counts reach the device in their own
    // type and become float64 there); a resident plan computes them once
    Launch cache;
    auto series = [&](int64_t c0, int64_t c1, bool design, const at::Tensor& mean, const at::Tensor& axes) {
        const int64_t n = c1 - c0;
        if (plan.resident && cache.u.defined()) {
            if (design && !cache.z.defined()) {
                cache.z = at::empty({n * T, m}, f64);
                be.foreach(n * T * m, DesignOp{cache.u.data_ptr<double>(), cache.s.data_ptr<double>(),
                                               pcs ? mean.data_ptr<double>() : nullptr,
                                               pcs ? axes.data_ptr<double>() : nullptr, cache.z.data_ptr<double>(),
                                               S, G, k, pcs, T, f0});
            }
            return cache;
        }
        Launch out;
        at::Tensor block = counts_in.narrow(0, c0, n);
        if (block.device() != be.device) block = block.to(be.device);   // (a copy in the type of the counts)
        out.u = at::empty({n, S, G}, f64);
        out.s = at::empty({n, S, std::max<int64_t>(k, 1)}, f64);
        auto standardize_as = [&](auto* typed) {
            using T = std::remove_const_t<std::remove_pointer_t<decltype(typed)>>;
            be.foreach(n * (G + k), SeriesOp<T>{static_cast<const T*>(block.data_ptr()), out.u.data_ptr<double>(),
                                                out.s.data_ptr<double>(), sources.data_ptr<int64_t>(), n, S, G, k,
                                                decay, filtered});
        };
        const bool is_signed = c10::isSignedType(block.scalar_type());
        if (block.is_floating_point()) {
            if (block.element_size() == 8) standardize_as(static_cast<const double*>(nullptr));
            else standardize_as(static_cast<const float*>(nullptr));
        } else if (block.element_size() == 1) {
            if (is_signed) standardize_as(static_cast<const int8_t*>(nullptr));
            else standardize_as(static_cast<const uint8_t*>(nullptr));
        } else if (block.element_size() == 2) {
            if (is_signed) standardize_as(static_cast<const int16_t*>(nullptr));
            else standardize_as(static_cast<const uint16_t*>(nullptr));
        } else if (block.element_size() == 4) {
            if (is_signed) standardize_as(static_cast<const int32_t*>(nullptr));
            else standardize_as(static_cast<const uint32_t*>(nullptr));
        } else {
            TORCH_CHECK(is_signed, "counts of an unsigned 64-bit type are not supported");
            standardize_as(static_cast<const int64_t*>(nullptr));
        }
        // the device copy of host counts goes back to the device as a whole before the design and the buffers of the
        // launch take segments of their own (no small buffer splits its segment and keeps it for the launch)
        const bool copied = block.data_ptr() != counts_in.data_ptr() && block.device() != counts_in.device();
        block = at::Tensor();
        if (copied) be.release();
        if (design) {
            out.z = at::empty({n * T, m}, f64);
            be.foreach(n * T * m, DesignOp{out.u.data_ptr<double>(), out.s.data_ptr<double>(),
                                           pcs ? mean.data_ptr<double>() : nullptr,
                                           pcs ? axes.data_ptr<double>() : nullptr, out.z.data_ptr<double>(), S, G,
                                           k, pcs, T, f0});
        }
        if (plan.resident) cache = out;
        return out;
    };

    // ---- PCA of the sampled rows
    at::Tensor mean = zeros(G), axes = zeros(G * std::max<int64_t>(pcs, 1));
    const int64_t n_sub = int64_t(pca_rows.size());
    if (pcs > 0 && n_sub > 0) {
        // the sampled rows of the cells of each launch (sorted rows: cell-major)
        auto rows_of = [&](int64_t c0, int64_t c1, std::vector<int64_t>& start, std::vector<int64_t>& step) {
            start.assign(size_t(c1 - c0 + 1), 0);
            step.clear();
            auto lo = std::lower_bound(pca_rows.begin(), pca_rows.end(), c0 * S);
            auto hi = std::lower_bound(pca_rows.begin(), pca_rows.end(), c1 * S);
            for (auto it = lo; it != hi; ++it) {
                ++start[size_t(*it / S - c0 + 1)];
                step.push_back(*it % S);
            }
            for (size_t c = 1; c < start.size(); ++c) start[c] += start[c - 1];
            return hi > lo;
        };
        at::Tensor sums = zeros(G);
        std::vector<int64_t> start, step;
        for (int pass = 0; pass < 2; ++pass) {
            at::Tensor scatter;
            if (pass == 1) scatter = zeros_of({G, G}, f64);
            for (int64_t c0 = 0; c0 < C; c0 += launch) {
                const int64_t c1 = std::min(C, c0 + launch);
                if (!rows_of(c0, c1, start, step)) continue;
                Launch l = series(c0, c1, false, mean, axes);
                at::Tensor start_d = upload(start), step_d = upload(step);
                if (pass == 0)
                    be.foreach(G, PcaSumOp{l.u.data_ptr<double>(), start_d.data_ptr<int64_t>(),
                                           step_d.data_ptr<int64_t>(), sums.data_ptr<double>(), c1 - c0, S, G});
                else
                    be.pca_scatter(PcaScatterOp{l.u.data_ptr<double>(), start_d.data_ptr<int64_t>(),
                                                step_d.data_ptr<int64_t>(), mean.data_ptr<double>(),
                                                scatter.data_ptr<double>(), c1 - c0, S, G});
                be.checkpoint();
                l = Launch();
                be.release();
            }
            if (pass == 0) {
                mean = at::empty({G}, f64);
                be.copy(mean.data_ptr(), sums.data_ptr(), size_t(G) * sizeof(double));
                be.foreach(G, DivideOp{mean.data_ptr<double>(), double(n_sub)});
                sums = at::Tensor();
            } else {
                be.foreach(G * G, DivideOp{scatter.data_ptr<double>(), double(n_sub)});
                at::Tensor row_max = at::empty({G}, f64);
                be.foreach(G, RowMaxAbsOp{scatter.data_ptr<double>(), row_max.data_ptr<double>(), G});
                const at::Tensor row_host = row_max.cpu();
                double largest = 0.0;
                for (int64_t i = 0; i < G; ++i) largest = std::max(largest, row_host.data_ptr<double>()[i]);
                row_max = at::Tensor();
                if (largest > 0.0) {
                    at::Tensor values = at::empty({pcs}, f64), vectors = at::empty({pcs, G}, f64);
                    be.eigen(scatter.data_ptr<double>(), int(G), int(pcs), values.data_ptr<double>(),
                             vectors.data_ptr<double>());
                    scatter = at::Tensor();
                    be.foreach(G * pcs, AxesOp{values.data_ptr<double>(), vectors.data_ptr<double>(),
                                               axes.data_ptr<double>(), G, pcs});
                }
            }
        }
        be.release();
    }

    // ---- pass 1: the cross products of all cells
    at::Tensor zz = zeros(m * m), zy = zeros(m * G), zn = zeros(m * G), moments = zeros(3 * G);
    for (int64_t c0 = 0; c0 < C; c0 += launch) {
        const int64_t c1 = std::min(C, c0 + launch), n = c1 - c0;
        Launch l = series(c0, c1, true, mean, axes);
        const int64_t outputs = m * (m + 2 * G), chunk = part_cells(n, outputs), chunk_m = part_cells(n, 3 * G);
        at::Tensor part = at::empty({chunk * outputs}, f64);
        for (int64_t c = 0; c < n; c += chunk) {
            const int64_t cn = std::min(chunk, n - c);
            be.cross(cn, CrossPartOp{l.z.data_ptr<double>(), l.u.data_ptr<double>(),
                                              part.data_ptr<double>(), S, G, m, T, f0, f1, c});
            be.foreach(outputs, CrossAddOp{part.data_ptr<double>(), zz.data_ptr<double>(), zy.data_ptr<double>(),
                                           zn.data_ptr<double>(), cn, G, m});
        }
        part = at::empty({chunk_m * 3 * G}, f64);
        for (int64_t c = 0; c < n; c += chunk_m) {
            const int64_t cn = std::min(chunk_m, n - c);
            be.foreach(cn * G, MomentsPartOp{l.u.data_ptr<double>(), part.data_ptr<double>(), S, G, T, f0, f1, c});
            be.foreach(3 * G, AddCellsOp{part.data_ptr<double>(), moments.data_ptr<double>(), cn, 3 * G});
        }
        be.checkpoint();
        ++report_launches[0];
        part = at::Tensor();
        l = Launch();
        be.release();
    }

    // ---- the factorization of A = Z'Z
    auto factorize = [&](at::Tensor& a, const at::Tensor& variance, at::Tensor& keep, int64_t batch, int64_t q) {
        // a (batch, q, q) -> the inverse, keep (batch, q)
        for (int64_t j = 0; j < q; ++j) {
            be.foreach(batch, PivotOp{a.data_ptr<double>(), variance.data_ptr<double>(), keep.data_ptr<int>(), q, j});
            const int64_t rest = q - j - 1;
            if (rest > 0) {
                be.foreach(batch * rest, ColumnOp{a.data_ptr<double>(), keep.data_ptr<int>(), q, j});
                be.foreach(batch * (rest * (rest + 1) / 2), UpdateOp{a.data_ptr<double>(), q, j});
            }
        }
        at::Tensor x = at::empty({batch * q * q}, f64), inverse = at::empty({batch * q * q}, f64);
        be.foreach(batch * q, InverseLowerOp{a.data_ptr<double>(), keep.data_ptr<int>(), x.data_ptr<double>(), q});
        be.foreach(batch * (q * (q + 1) / 2), InverseOp{x.data_ptr<double>(), inverse.data_ptr<double>(), q});
        return inverse;
    };
    at::Tensor keep0 = zeros_of({std::max<int64_t>(m, 1)}, i32), ai = zeros(m * m);
    int64_t dependent_after = -1;
    std::vector<int> keep0_host(size_t(m), 0);
    if (m > 0) {
        at::Tensor a = at::empty({m * m}, f64), variance = at::empty({m}, f64);
        be.copy(a.data_ptr(), zz.data_ptr(), size_t(m * m) * sizeof(double));
        be.foreach(m, DiagonalOp{zz.data_ptr<double>(), variance.data_ptr<double>(), m});
        ai = factorize(a, variance, keep0, 1, m);
        at::Tensor kh = keep0.narrow(0, 0, m).cpu(), vh = variance.cpu();
        for (int64_t j = 0; j < m; ++j) {
            keep0_host[size_t(j)] = kh.data_ptr<int>()[j];
            if (!keep0_host[size_t(j)] && vh.data_ptr<double>()[j] > 0.0) dependent_after = j;
        }
    }

    // ---- the fits of the targets
    at::Tensor beta = zeros(p * G), bn = zeros(m * G), coef = zeros(k * G), pdiag = zeros(k * G);
    at::Tensor tested = zeros_of({std::max<int64_t>(k * G, 1)}, u8), p_act = zeros_of({G}, i32),
               mode = zeros_of({G}, i32);
    Fits fits{beta.data_ptr<double>(), bn.data_ptr<double>(), coef.data_ptr<double>(), pdiag.data_ptr<double>(),
              tested.data_ptr<unsigned char>(), p_act.data_ptr<int>(), mode.data_ptr<int>()};
    Cross cross{zz.data_ptr<double>(), zy.data_ptr<double>(), zn.data_ptr<double>(), moments.data_ptr<double>(),
                source_of_gene.data_ptr<int64_t>(), G, k, m, n_obs};
    {
        const int64_t block = std::max<int64_t>(1, std::min<int64_t>(plan.target_block, G));
        at::Tensor work = zeros(4 * std::max<int64_t>(m, 1) * block);
        for (int64_t g0 = 0; g0 < G; g0 += block) {
            const int64_t n = std::min(G, g0 + block) - g0;
            be.foreach(n, FwlFitOp{cross, ai.data_ptr<double>(), keep0.data_ptr<int>(), dependent_after, fits,
                                   work.data_ptr<double>(), g0, block});
        }
    }
    be.release();
    at::Tensor mode_host = mode.cpu();
    std::vector<int64_t> own;
    for (int64_t g = 0; g < G; ++g)
        if (mode_host.data_ptr<int>()[g] == kOwn) own.push_back(g);
    std::vector<unsigned char> own_keep(own.size() * size_t(p), 0);
    // the fallback targets of a block (the plan sized it for the room; at most the fallback targets there are)
    const int64_t own_used = own.empty() ? 0 : std::max<int64_t>(1, std::min<int64_t>(plan.own_block,
                                                                                       int64_t(own.size())));
    if (!own.empty()) {
        const int64_t block = own_used;
        for (int64_t b0 = 0; b0 < int64_t(own.size()); b0 += block) {
            const int64_t n = std::min<int64_t>(int64_t(own.size()), b0 + block) - b0;
            at::Tensor own_d = upload(std::vector<int64_t>(own.begin() + b0, own.begin() + b0 + n));
            at::Tensor a = at::empty({n * p * p}, f64), variance = at::empty({n * p}, f64);
            at::Tensor keep = zeros_of({n * p}, i32), keep_out = zeros_of({n * p}, u8);
            be.foreach(n * p * p, OwnMatrixOp{cross, own_d.data_ptr<int64_t>(), a.data_ptr<double>(),
                                              variance.data_ptr<double>(), p});
            at::Tensor inverse = factorize(a, variance, keep, n, p);
            be.foreach(n, OwnFitOp{cross, own_d.data_ptr<int64_t>(), inverse.data_ptr<double>(), keep.data_ptr<int>(),
                                   fits, keep_out.data_ptr<unsigned char>(), p});
            at::Tensor kh = keep_out.cpu();
            std::copy(kh.data_ptr<unsigned char>(), kh.data_ptr<unsigned char>() + n * p, own_keep.begin() + b0 * p);
        }
        be.release();
    }

    // ---- the designs of the influence columns: Ai (the shared design and the designs without a source), and for each
    // kept pattern of the fallback targets the inverse of its kept columns (a group), factorized on the device when a
    // block of genes holds targets of the group (the host keeps only the patterns)
    std::map<std::vector<unsigned char>, int64_t> pattern_of;
    std::vector<unsigned char> patterns;     // groups x m
    std::vector<int64_t> group_of(own.size(), 0);
    for (size_t b = 0; tests && b < own.size(); ++b) {
        std::vector<unsigned char> pattern(own_keep.begin() + b * p + 1, own_keep.begin() + (b + 1) * p);
        auto it = pattern_of.find(pattern);
        if (it == pattern_of.end()) {
            it = pattern_of.emplace(pattern, int64_t(pattern_of.size())).first;
            patterns.insert(patterns.end(), pattern.begin(), pattern.end());
        }
        group_of[b] = it->second;
    }
    pattern_of.clear();
    const int64_t groups = int64_t(patterns.size()) / std::max<int64_t>(m, 1);
    auto group_inverse = [&](int64_t gi) {
        at::Tensor pattern = at::empty({m}, at::TensorOptions().dtype(at::kByte));
        std::copy(patterns.begin() + gi * m, patterns.begin() + (gi + 1) * m, pattern.data_ptr<unsigned char>());
        pattern = pattern.to(be.device);
        at::Tensor a = at::empty({m * m}, f64), variance = at::empty({m}, f64), keep = zeros_of({m}, i32);
        be.foreach(m * m, GroupMatrixOp{zz.data_ptr<double>(), pattern.data_ptr<unsigned char>(), a.data_ptr<double>(),
                                        variance.data_ptr<double>(), m});
        return factorize(a, variance, keep, 1, m);
    };
    // the targets of each design and test (in the order of the genes): cell-cluster or Bartlett by the kept columns
    at::Tensor p_act_host = p_act.cpu();
    std::vector<std::vector<int64_t>> cluster_of(size_t(1 + groups)), bartlett_of(size_t(1 + groups));
    if (tests) {
        std::vector<int64_t> own_index(size_t(G), -1);
        for (size_t b = 0; b < own.size(); ++b) own_index[size_t(own[b])] = int64_t(b);
        for (int64_t g = 0; g < G; ++g) {
            const bool cl = C >= kMinClusterCells && int64_t(p_act_host.data_ptr<int>()[g]) + 2 <= C;
            const int64_t d = mode_host.data_ptr<int>()[g] == kOwn ? 1 + group_of[size_t(own_index[size_t(g)])] : 0;
            (cl ? cluster_of : bartlett_of)[size_t(d)].push_back(g);
        }
    }
    int64_t cluster_targets = 0;
    bool any_bartlett = false;
    for (int64_t d = 0; d <= groups; ++d) {
        cluster_targets += int64_t(cluster_of[size_t(d)].size());
        any_bartlett = any_bartlett || !bartlett_of[size_t(d)].empty();
    }

    // ---- pass 2: the residuals, the cell-cluster sums and the Bartlett sums, for blocks of genes (the targets) of
    // each launch; the sums of a target run over the cells in their order whatever the blocks
    const int64_t pairs = tests ? k * G : 0;
    at::Tensor rss = zeros(G), u2 = zeros(pairs), w1 = zeros(pairs), w2 = zeros(pairs);
    at::Tensor bcross = zeros(pairs), bsource = zeros(pairs), single_v = zeros(pairs);
    at::Tensor cell_f = filled(pairs, -infinity());
    at::Tensor cell_nu = filled(pairs, infinity());
    int bits = 0;
    int64_t length = 1;
    at::Tensor twiddle;
    if (any_bartlett) {
        length = bartlett::padded_length(std::max<int64_t>(1, 2 * T - 1));
        bits = bartlett::log2_of(length);
        at::Tensor host = at::empty({std::max<int64_t>(length, 2)}, at::TensorOptions().dtype(at::kDouble));
        for (int64_t j = 0; j < length / 2; ++j)
            bartlett::twiddle(j, bits, host.data_ptr<double>()[2 * j], host.data_ptr<double>()[2 * j + 1]);
        twiddle = host.to(be.device);
    }
    // the target lists of every design and test in one upload: list 2 d (cell-cluster) and 2 d + 1 (Bartlett) of
    // design d start at list_start
    std::vector<int64_t> all_lists, list_start;
    for (int64_t d = 0; d <= groups; ++d)
        for (const auto* list : {&cluster_of[size_t(d)], &bartlett_of[size_t(d)]}) {
            list_start.push_back(int64_t(all_lists.size()));
            all_lists.insert(all_lists.end(), list->begin(), list->end());
        }
    const at::Tensor lists_d = upload(all_lists);
    // the targets of a list within the genes [g0, g1): a contiguous part of the list (it is in the order of the genes)
    auto within = [](const std::vector<int64_t>& list, int64_t g0, int64_t g1) {
        const auto lo = std::lower_bound(list.begin(), list.end(), g0);
        const auto hi = std::lower_bound(list.begin(), list.end(), g1);
        return std::make_pair(int64_t(lo - list.begin()), int64_t(hi - lo));
    };
    const int64_t gene_block = std::max<int64_t>(1, std::min<int64_t>(plan.gene_block, G));
    for (int64_t c0 = 0; c0 < C; c0 += launch) {
        const int64_t c1 = std::min(C, c0 + launch), n = c1 - c0, rows = n * T;
        Launch l = series(c0, c1, true, mean, axes);
        // the influence columns of the shared design (and their spectra) for every block of genes of the launch
        at::Tensor q0, q0_re, q0_im;
        auto influence = [&](const at::Tensor& w, at::Tensor& q, at::Tensor& q_re, at::Tensor& q_im, bool spectra) {
            q = at::empty({rows, k}, f64);
            be.foreach(rows * k, InfluenceOp{l.z.data_ptr<double>(), w.data_ptr<double>(), q.data_ptr<double>(), m, k,
                                             m});
            if (spectra) {
                q_re = at::empty({n * length * k}, f64);
                q_im = at::empty({n * length * k}, f64);
                be.foreach(n * k, SpectrumOp{q.data_ptr<double>(), q.data_ptr<double>(), twiddle.data_ptr<double>(),
                                             q_re.data_ptr<double>(), q_im.data_ptr<double>(), T, k, 0, length, bits});
            }
        };
        if (k > 0 && !(cluster_of[0].empty() && bartlett_of[0].empty()))
            influence(ai, q0, q0_re, q0_im, !bartlett_of[0].empty());
        for (int64_t g0 = 0; g0 < G; g0 += gene_block) {
            const int64_t gb = std::min(gene_block, G - g0), g1 = g0 + gb;
            at::Tensor e = at::empty({rows, gb}, f64), r = at::empty({rows, gb}, f64);
            be.foreach(rows * gb, ResidualOp{l.z.data_ptr<double>(), l.u.data_ptr<double>(), beta.data_ptr<double>(),
                                             bn.data_ptr<double>(), e.data_ptr<double>(), r.data_ptr<double>(), S, G,
                                             m, T, f0, f1, g0, gb});
            at::Tensor e_ss = at::empty({n * gb}, f64);
            be.foreach(n * gb, CellSquaresOp{e.data_ptr<double>(), e_ss.data_ptr<double>(), gb, T});
            be.foreach(gb, RssOp{e_ss.data_ptr<double>(), rss.data_ptr<double>(), n, gb, g0});
            if (!tests) continue;
            bool block_bartlett = false;
            for (int64_t d = 0; d <= groups; ++d)
                block_bartlett = block_bartlett || within(bartlett_of[size_t(d)], g0, g1).second > 0;
            at::Tensor g_re, g_im;
            if (block_bartlett) {
                g_re = at::empty({n * length * 2 * gb}, f64);
                g_im = at::empty({n * length * 2 * gb}, f64);
                be.foreach(n * 2 * gb, SpectrumOp{r.data_ptr<double>(), e.data_ptr<double>(),
                                                  twiddle.data_ptr<double>(), g_re.data_ptr<double>(),
                                                  g_im.data_ptr<double>(), T, gb, gb, length, bits});
            }
            for (int64_t d = 0; d <= groups; ++d) {
                const auto cl = within(cluster_of[size_t(d)], g0, g1), ba = within(bartlett_of[size_t(d)], g0, g1);
                if (cl.second + ba.second == 0) continue;
                at::Tensor q = q0, q_re = q0_re, q_im = q0_im;
                if (d > 0) influence(group_inverse(d - 1), q, q_re, q_im, ba.second > 0);
                auto pairs_of = [&](int64_t list, int64_t offset) {
                    return PairSet{lists_d.data_ptr<int64_t>() + list_start[size_t(list)] + offset, mode.data_ptr<int>(),
                                   source_of_gene.data_ptr<int64_t>(), ai.data_ptr<double>(),
                                   coef.data_ptr<double>(), k, m, G, g0, gb};
                };
                if (cl.second > 0) {
                    const int64_t n_pairs = cl.second * k, chunk = part_cells(n, 2 * n_pairs);
                    const PairSet pairs = pairs_of(2 * d, cl.first);
                    at::Tensor part = at::empty({chunk * 2 * n_pairs}, f64);
                    for (int64_t c = 0; c < n; c += chunk) {
                        const int64_t cn = std::min(chunk, n - c);
                        be.foreach(cn * n_pairs, ClusterPartOp{pairs, q.data_ptr<double>(), r.data_ptr<double>(),
                                                               e.data_ptr<double>(), part.data_ptr<double>(), n_pairs,
                                                               T, c});
                        be.foreach(n_pairs, ClusterAddOp{pairs, part.data_ptr<double>(), e_ss.data_ptr<double>(),
                                                         u2.data_ptr<double>(), w1.data_ptr<double>(),
                                                         w2.data_ptr<double>(), n_pairs, cn, c});
                    }
                }
                if (ba.second > 0) {
                    const int64_t n_pairs = ba.second * k, chunk = part_cells(n, 3 * n_pairs);
                    const PairSet pairs = pairs_of(2 * d + 1, ba.first);
                    at::Tensor part = at::empty({chunk * 3 * n_pairs}, f64);
                    for (int64_t c = 0; c < n; c += chunk) {
                        const int64_t cn = std::min(chunk, n - c);
                        be.foreach(cn * n_pairs, BartlettPartOp{pairs, q.data_ptr<double>(), r.data_ptr<double>(),
                                                                q_re.data_ptr<double>(), q_im.data_ptr<double>(),
                                                                g_re.data_ptr<double>(), g_im.data_ptr<double>(),
                                                                part.data_ptr<double>(), n_pairs, T, length, c});
                        be.foreach(n_pairs, BartlettAddOp{pairs, part.data_ptr<double>(), e_ss.data_ptr<double>(),
                                                          bcross.data_ptr<double>(), bsource.data_ptr<double>(),
                                                          cell_f.data_ptr<double>(), cell_nu.data_ptr<double>(),
                                                          single_v.data_ptr<double>(), n_pairs, cn, c, T, C});
                    }
                }
            }
            be.checkpoint();
            e = r = e_ss = g_re = g_im = at::Tensor();
            be.release();
        }
        l = Launch();
        q0 = q0_re = q0_im = at::Tensor();
        cache.u = at::Tensor();     // (the last use of the series of a resident plan)
        cache.s = at::Tensor();
        be.release();
    }

    cache = Launch();

    if (scores) {
        be.scores(cross, fits, rss, correlation_in, *scores);
        if (!tests) return {at::Tensor(), {launch, report_launches[0], 0, 0, int64_t(own.size()), 0,
                                          own_used, gene_block}};
    }

    // ---- the p-values
    at::Tensor correlation = correlation_in.device() == be.device ? correlation_in : correlation_in.to(be.device);
    at::Tensor out = at::empty({k, G}, f64);
    if (k * G > 0) {
        Accumulators acc{rss.data_ptr<double>(), u2.data_ptr<double>(), w1.data_ptr<double>(), w2.data_ptr<double>(),
                         bcross.data_ptr<double>(), bsource.data_ptr<double>(), cell_f.data_ptr<double>(),
                         cell_nu.data_ptr<double>(), single_v.data_ptr<double>()};
        be.foreach(k * G, PValueOp{acc, beta.data_ptr<double>(), pdiag.data_ptr<double>(),
                                   tested.data_ptr<unsigned char>(), p_act.data_ptr<int>(), correlation.data_ptr(),
                                   correlation.scalar_type() == at::kFloat, sources.data_ptr<int64_t>(),
                                   out.data_ptr<double>(), G, C, tau, n_obs});
    }
    be.checkpoint();
    if (tested_out != nullptr) *tested_out = tested.narrow(0, 0, k * G).view({k, G});
    std::vector<int64_t> report{launch, report_launches[0], cluster_targets, G - cluster_targets,
                                int64_t(own.size()), 1 + groups, own_used, gene_block};
    return {out, report};
}

}  // namespace mgte_p
}  // namespace gaussian_te
