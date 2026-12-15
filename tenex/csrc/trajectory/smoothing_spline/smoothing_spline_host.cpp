// Slingshot smoothing spline (df = 5), host implementation.
//
// smoothing_spline_host, including generalized cross-validation (GCV).
// Compile with -std=c++17 -ffp-contract=off and without fast-math.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include "smoothing_spline.h"

#include <algorithm>
#include <exception>
#include <numeric>
#include <string>

#include "spline_band.h"
#include "spline_bspline.h"
#include "spline_ext80.h"
#include "spline_internal.h"
#include "spline_pipeline.h"
#include "spline_parameter_search.h"

namespace tnx_traj::spline {
namespace detail {
namespace {

struct Failure {
    Status status = Status::ok;
    const char* message = "";
};

Failure fail(Status s, const char* msg) {
    Failure f;
    f.status = s;
    f.message = msg;
    return f;
}

// Input checks in the order in which the reference reports them (first failure wins).
Failure check_inputs(int64_t n, int64_t d, const double* x, const double* w, const double* y) {
    for (int64_t i = 0; i < n; ++i)
        if (!is_finite(x[i])) return fail(Status::reference_error, SPLINE_MSG_NONFINITE);
    for (int64_t k = 0; k < n * d; ++k)
        if (!is_finite(y[k])) return fail(Status::reference_error, SPLINE_MSG_NONFINITE);
    bool negative = false, has_nan = false, positive = false;
    for (int64_t i = 0; i < n; ++i) {
        if (w[i] < 0.0) negative = true;
        if (w[i] != w[i]) has_nan = true;
        if (w[i] > 0.0) positive = true;
    }
    if (negative) return fail(Status::reference_error, SPLINE_MSG_NEGATIVE_WEIGHT);
    if (has_nan) return fail(Status::reference_error, SPLINE_MSG_NAN_WEIGHT);
    if (!positive) return fail(Status::reference_error, SPLINE_MSG_NO_POSITIVE_WEIGHT);
    return Failure();
}

Failure fit_lineage(const double* x, const double* y, const double* w, int64_t n, int64_t d, const Options& opt,
                    const InternalOptions& internal, double* fitted, FitDetails* out, bool* used_gcv,
                    int64_t* nx_out, std::vector<ColumnSearch>* columns) {
    Failure chk = check_inputs(n, d, x, w, y);
    if (chk.status != Status::ok) return chk;

    // Weight normalization.
    int64_t positive = 0;
    ExtAccumulator wsum;
    for (int64_t i = 0; i < n; ++i) {
        if (w[i] > 0.0) ++positive;
        wsum.add(w[i]);
    }
    const double s_total = wsum.result_sum();
    const double p_count = static_cast<double>(positive);
    std::vector<double> wn(n);
    bool wn_finite = true;
    for (int64_t i = 0; i < n; ++i) {
        wn[i] = div_rn(mul_rn(w[i], p_count), s_total);
        if (!is_finite(wn[i])) wn_finite = false;
    }

    // Pooling of nearly equal x values.
    const double mean_x = ext_mean(n, [&](int64_t i) { return x[i]; });
    std::vector<double> code(n);
    for (int64_t i = 0; i < n; ++i) code[i] = round_ties_even(div_rn(sub_rn(x[i], mean_x), opt.pooling_tolerance));
    std::vector<int64_t> order(n);
    bool given = opt.sorted_order != nullptr;
    if (given) {
        // The order of the caller, if it is the stable ascending order of x.
        std::vector<char> seen(static_cast<size_t>(n), 0);
        for (int64_t k = 0; k < n && given; ++k) {
            const int64_t i = opt.sorted_order[k];
            if (i < 0 || i >= n || seen[static_cast<size_t>(i)]) {
                given = false;
                break;
            }
            seen[static_cast<size_t>(i)] = 1;
            if (k > 0) {
                const int64_t a = order[static_cast<size_t>(k - 1)];
                if (!(x[a] < x[i] || (x[a] == x[i] && a < i))) given = false;
            }
            order[static_cast<size_t>(k)] = i;
        }
    }
    if (!given) {
        std::iota(order.begin(), order.end(), int64_t(0));
        std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return x[a] < x[b]; });
    }
    std::vector<int64_t> group_start;
    group_start.reserve(n + 1);
    for (int64_t k = 0; k < n; ++k)
        if (k == 0 || code[order[k]] != code[order[k - 1]]) group_start.push_back(k);
    const int64_t nx = static_cast<int64_t>(group_start.size());
    group_start.push_back(n);
    *nx_out = nx;
    if (nx < 4) return fail(Status::reference_error, SPLINE_MSG_FEW_UNIQUE);
    if (!wn_finite) return fail(Status::reference_error, SPLINE_MSG_FOREIGN_NONFINITE);
    const bool gcv = opt.target_df > static_cast<double>(nx);
    if (gcv && !opt.allow_gcv) return fail(Status::unsupported, SPLINE_MSG_GCV_DISABLED);
    *used_gcv = gcv;
    const int64_t kinner = internal.all_knots ? nx : inner_knot_count(nx);
    if (kinner < 0) return fail(Status::unsupported, SPLINE_MSG_KNOT_COUNT);

    std::vector<double> ux(nx), uw(nx), uy(static_cast<size_t>(nx * d));
    std::vector<int64_t> members(order);  // members of group g in increasing original index
    for (int64_t g = 0; g < nx; ++g) {
        ux[g] = x[order[group_start[g]]];
        std::sort(members.begin() + group_start[g], members.begin() + group_start[g + 1]);
    }
    const bool no_ties = (nx == n);
    for (int64_t g = 0; g < nx; ++g) {
        const int64_t b0 = group_start[g], b1 = group_start[g + 1];
        double wg;
        if (no_ties) {
            wg = wn[members[b0]];
        } else {
            ExtAccumulator acc;
            for (int64_t k = b0; k < b1; ++k) acc.add(wn[members[k]]);
            wg = acc.result_sum();
        }
        uw[g] = wg;
        for (int64_t c = 0; c < d; ++c) {
            double zg;
            if (no_ties) {
                const int64_t i = members[b0];
                zg = mul_rn(wn[i], y[i * d + c]);
            } else {
                ExtAccumulator acc;
                for (int64_t k = b0; k < b1; ++k) {
                    const int64_t i = members[k];
                    acc.add(mul_rn(wn[i], y[i * d + c]));
                }
                zg = acc.result_sum();
            }
            uy[g * d + c] = (wg > 0.0) ? div_rn(zg, wg) : div_rn(zg, 1.0);
        }
    }
    const double u0 = ux[0];
    const double rho = sub_rn(ux[nx - 1], u0);
    std::vector<double> xbar(nx);
    for (int64_t g = 0; g < nx; ++g) xbar[g] = div_rn(sub_rn(ux[g], u0), rho);

    // Knots.
    const int64_t nk = kinner + 2;
    std::vector<double> t(nk + 4);
    t[0] = t[1] = t[2] = xbar[0];
    for (int64_t i = 0; i < kinner; ++i) t[3 + i] = xbar[knot_subscript(i, kinner, nx) - 1];
    t[nk + 1] = t[nk + 2] = t[nk + 3] = xbar[nx - 1];

    // Weighted Gram band and right-hand sides.
    std::vector<double> gram(4 * nk, 0.0), rhs(static_cast<size_t>(nk * d), 0.0), omega(nx);
    for (int64_t g = 0; g < nx; ++g) {
        const double sq = sqrt_rn(uw[g]);
        omega[g] = mul_rn(sq, sq);
        const int64_t l = span_index(t.data(), nk, xbar[g]);
        double b[4];
        bspline_values(t.data(), l, xbar[g], b);
        const int64_t beta = l - 3;
        for (int64_t c = 0; c < d; ++c) {
            const double wy = mul_rn(omega[g], uy[g * d + c]);
            for (int a = 0; a < 4; ++a) rhs[(beta + a) * d + c] = add_rn(rhs[(beta + a) * d + c], mul_rn(wy, b[a]));
        }
        for (int a = 0; a < 4; ++a) {
            gram[beta + a] = add_rn(gram[beta + a], mul_rn(omega[g], mul_rn(b[a], b[a])));
            for (int e = a + 1; e < 4; ++e) {
                double& slot = gram[(e - a) * nk + beta + a];
                slot = add_rn(slot, mul_rn(mul_rn(omega[g], b[a]), b[e]));
            }
        }
    }

    // Roughness penalty band.
    std::vector<double> pen(4 * nk, 0.0);
    for (int64_t sigma = 3; sigma <= nk - 1; ++sigma) {
        double left[4], right[4];
        const double h = penalty_interval_derivs(t.data(), sigma, left, right);
        if (!(h > 0.0)) continue;
        const int64_t beta = sigma - 3;
        for (int a = 0; a < 4; ++a)
            for (int e = a; e < 4; ++e) {
                double& slot = pen[(e - a) * nk + beta + a];
                slot = add_rn(slot, penalty_pair(h, left, right, a, e));
            }
    }

    // Trace ratio.
    double tg = 0.0, tp = 0.0;
    for (int64_t j = 2; j <= nk - 4; ++j) {
        tg = add_rn(tg, gram[j]);
        tp = add_rn(tp, pen[j]);
    }
    const double ratio = div_rn(tg, tp);
    if (!(ratio > 0.0) || !is_finite(ratio)) return fail(Status::unsupported, SPLINE_MSG_RATIO);

    // Leverage basis (fixed across trials).
    std::vector<double> lev_basis(4 * nx);
    std::vector<int64_t> lev_beta(nx);
    for (int64_t g = 0; g < nx; ++g) {
        double coord;
        int64_t l;
        leverage_point(t.data(), nk, xbar[g], &coord, &l);
        bspline_values(t.data(), l, coord, &lev_basis[4 * g]);
        lev_beta[g] = l - 3;
    }

    // One trial of the search, up to the binary64 df.
    std::vector<double> sys(4 * nk), fac(4 * nk), sel(4 * nk), lev(nx), coef(rhs);
    double last_lambda = 0.0;
    auto factor_and_df = [&](double spar, double* df_out) -> bool {
        const double lam = lambda_of_spar(ratio, spar);
        for (int64_t k = 0; k < 4 * nk; ++k) sys[k] = add_rn(gram[k], mul_rn(lam, pen[k]));
        last_lambda = lam;
        if (!band_cholesky(sys.data(), fac.data(), nk)) return false;
        band_selected_inverse(fac.data(), sel.data(), nk);
        double df = 0.0;
        for (int64_t g = 0; g < nx; ++g) {
            lev[g] = mul_rn(leverage_quadratic_form(sel.data(), nk, lev_beta[g], &lev_basis[4 * g]), omega[g]);
            df = add_rn(df, lev[g]);
        }
        *df_out = df;
        return true;
    };
    // The smoothing-parameter search with a given criterion of the trial. The factor of the
    // last trial (search.last_trial()) stays in fac, sel and lev. Returns nullptr on success,
    // otherwise the message of the failure.
    auto search_with = [&](ParameterSearch& search, auto&& criterion) -> const char* {
        double df_trial;
        if (!factor_and_df(search.begin(k_search_pass_limit), &df_trial)) return SPLINE_MSG_FACTORIZATION;
        search.first_value(criterion(df_trial));
        double next = 0.0;
        while (search.advance(&next)) {
            if (!factor_and_df(next, &df_trial)) return SPLINE_MSG_FACTORIZATION;
            search.trial_value(criterion(df_trial));
        }
        return search.failed() ? SPLINE_MSG_CRITERION : nullptr;
    };

    ParameterSearch result_search{};
    double result_lambda = 0.0;
    std::vector<double> result_lev;
    std::vector<ColumnSearch> col_search;
    auto lev_ext_sum = [](const std::vector<double>& v) {
        ExtAccumulator acc;
        for (double t : v) acc.add(t);
        return acc.result_sum();
    };
    auto record = [&](const ParameterSearch& sr, double lam, const std::vector<double>& lv) {
        ColumnSearch cs;
        cs.spar = sr.best_point();
        cs.criterion_value = sr.best_value();
        cs.lambda = lam;
        cs.iterations = sr.passes();
        cs.lev = lv;
        cs.df = lev_ext_sum(lv);
        col_search.push_back(std::move(cs));
    };
    if (!gcv) {
        const char* failure =
            search_with(result_search, [&](double df) { return criterion_of_df(opt.target_df, df); });
        if (failure != nullptr) return fail(Status::unsupported, failure);
        // Coefficients from the factor of the last trial.
        for (int64_t c = 0; c < d; ++c) band_solve(fac.data(), nk, coef.data() + c, d);
        result_lambda = last_lambda;
        result_lev = lev;
        if (columns != nullptr)
            for (int64_t c = 0; c < d; ++c) record(result_search, result_lambda, result_lev);
    } else {
        // GCV: one search per data column with the GCV criterion.
        if (d == 0) return fail(Status::unsupported, SPLINE_MSG_GCV_NO_COLUMN);
        double wsum_omega = 0.0;
        for (int64_t g = 0; g < nx; ++g) wsum_omega = add_rn(wsum_omega, omega[g]);
        std::vector<double> sqrt_w(nx), z(nk), fit_g(nx);
        for (int64_t g = 0; g < nx; ++g) sqrt_w[g] = sqrt_rn(uw[g]);
        for (int64_t c = 0; c < d; ++c) {
            ExtAccumulator ysum;
            for (int64_t g = 0; g < nx; ++g) {
                const int64_t b0 = group_start[g], b1 = group_start[g + 1];
                double qg;
                if (no_ties) {
                    const int64_t i = members[b0];
                    qg = mul_rn(wn[i], mul_rn(y[i * d + c], y[i * d + c]));
                } else {
                    ExtAccumulator acc;
                    for (int64_t k = b0; k < b1; ++k) {
                        const int64_t i = members[k];
                        acc.add(mul_rn(wn[i], mul_rn(y[i * d + c], y[i * d + c])));
                    }
                    qg = acc.result_sum();
                }
                const double yb = uy[g * d + c];
                ysum.add(sub_rn(qg, mul_rn(uw[g], mul_rn(yb, yb))));
            }
            const double y_rss = ysum.result_sum();
            auto gcv_criterion = [&](double df) {
                for (int64_t j = 0; j < nk; ++j) z[j] = rhs[j * d + c];
                band_solve(fac.data(), nk, z.data(), 1);
                double rss = y_rss;
                for (int64_t g = 0; g < nx; ++g) {
                    const int64_t iota = evaluation_interval(t.data(), nk, xbar[g]);
                    fit_g[g] = spline_evaluate(t.data(), z.data(), 1, iota, xbar[g], 0);
                    const double res = mul_rn(sub_rn(uy[g * d + c], fit_g[g]), sqrt_w[g]);
                    rss = add_rn(rss, mul_rn(res, res));
                }
                const double den = sub_rn(1.0, div_rn(df, wsum_omega));
                return div_rn(div_rn(rss, wsum_omega), mul_rn(den, den));
            };
            ParameterSearch search{};
            const char* failure = search_with(search, gcv_criterion);
            if (failure != nullptr) return fail(Status::unsupported, failure);
            for (int64_t j = 0; j < nk; ++j) coef[j * d + c] = z[j];  // last trial
            if (columns != nullptr) record(search, last_lambda, lev);
            if (c == 0) {
                result_search = search;
                result_lambda = last_lambda;
                result_lev = lev;
            }
        }
    }

    // Prediction at every input x.
    if (d > 0) {
        const int64_t iota_one = evaluation_interval(t.data(), nk, 1.0);
        if (iota_one < 0) return fail(Status::unsupported, SPLINE_MSG_INTERVAL);
        for (int64_t i = 0; i < n; ++i) {
            const double xi = div_rn(sub_rn(x[i], u0), rho);
            if (xi > 1.0) {
                for (int64_t c = 0; c < d; ++c) {
                    const double s1 = spline_evaluate(t.data(), coef.data() + c, d, iota_one, 1.0, 0);
                    const double d1 = spline_evaluate(t.data(), coef.data() + c, d, iota_one, 1.0, 1);
                    fitted[i * d + c] = extrapolate_right(s1, d1, rho, xi);
                }
                continue;
            }
            const int64_t iota = evaluation_interval(t.data(), nk, xi);
            if (iota < 0) return fail(Status::unsupported, SPLINE_MSG_INTERVAL);
            for (int64_t c = 0; c < d; ++c) fitted[i * d + c] = spline_evaluate(t.data(), coef.data() + c, d, iota, xi, 0);
        }
    }

    if (columns != nullptr) *columns = std::move(col_search);
    if (out != nullptr) {
        out->nx = nx;
        out->nk = nk;
        out->iterations = result_search.passes();
        out->spar = result_search.best_point();
        out->criterion_value = result_search.best_value();
        out->lambda = result_lambda;
        out->ratio = ratio;
        out->df = lev_ext_sum(result_lev);
        out->x_origin = u0;
        out->x_span = rho;
        out->criterion = gcv ? Criterion::gcv : Criterion::df_match;
        out->unique_x = std::move(ux);
        out->unique_w = std::move(uw);
        out->unique_mean_y = std::move(uy);
        out->knots = std::move(t);
        out->lev = std::move(result_lev);
        out->coef = std::move(coef);
    }
    return Failure();
}

}  // namespace

Status smoothing_spline_host_impl(const double* lambda, const double* y, const double* w, int64_t n, int64_t d,
                               const Options& options, const InternalOptions& internal, double* fitted,
                               FitDetails* details, Diagnostics* diagnostics,
                               std::vector<FitDetails>* column_details) {
    try {
        if (diagnostics != nullptr) {
            diagnostics->message.clear();
            diagnostics->warnings.clear();
        }
        if (details != nullptr) *details = FitDetails();
        if (column_details != nullptr) column_details->clear();
        if (!valid_arguments(lambda, y, w, n, d, fitted, options)) {
            if (diagnostics != nullptr) diagnostics->message = SPLINE_MSG_INVALID_ARGUMENT;
            return Status::invalid_argument;
        }
        FitDetails local;
        bool used_gcv = false;
        int64_t nx = 0;
        std::vector<ColumnSearch> columns;
        const bool want = details != nullptr || column_details != nullptr;
        Failure r = fit_lineage(lambda, y, w, n, d, options, internal, fitted, want ? &local : nullptr, &used_gcv, &nx,
                                column_details != nullptr ? &columns : nullptr);
        if (r.status != Status::ok) {
            if (diagnostics != nullptr) diagnostics->message = r.message;
            return r.status;
        }
        if (used_gcv && diagnostics != nullptr)
            for (int64_t c = 0; c < d; ++c) diagnostics->warnings.push_back(gcv_warning(nx));
        if (column_details != nullptr) make_column_details(local, d, columns, column_details);
        if (details != nullptr) *details = std::move(local);
        return Status::ok;
    } catch (const std::exception& ex) {
        if (diagnostics != nullptr) diagnostics->message = ex.what();
        return Status::internal_error;
    } catch (...) {
        if (diagnostics != nullptr) diagnostics->message = "internal error";
        return Status::internal_error;
    }
}

}  // namespace detail

Status smoothing_spline_host(const double* lambda, const double* y, const double* w, int64_t n, int64_t d,
                          const Options& options, double* fitted, FitDetails* details, Diagnostics* diagnostics,
                          std::vector<FitDetails>* column_details) {
    return detail::smoothing_spline_host_impl(lambda, y, w, n, d, options, detail::InternalOptions(), fitted, details,
                                           diagnostics, column_details);
}

}  // namespace tnx_traj::spline
