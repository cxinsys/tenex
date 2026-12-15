// Search for the smoothing parameter spar of the smoothing spline (host and CUDA device,
// one thread, header-only).
//
// Algorithm: procedure localmin of R. P. Brent (Algorithms for Minimization without
// Derivatives, Prentice-Hall, 1973, chapter 5), organized as the public-domain netlib
// routine fmin of Forsythe, Malcolm and Moler (Prentice-Hall, 1977),
// https://www.netlib.org/fmm/fmin.f. The search follows fmin's state, initialization,
// stopping test, parabola, acceptance tests, golden-section step, minimum-step rule and
// update rules, written as a caller-driven state object.
//
// Settings that give the results of the reference: the interval
// [-1.5, 1.5], the golden-section constant below, the tolerances 2e-8 |x| + 1e-4 / 3,
// the pass counting and the pass limit chosen by the caller (500 for Slingshot). A
// criterion value that is not finite or is at least 1e100 stops the search as failed;
// the caller reports such inputs as unsupported.
//
// Arithmetic: binary64, round to nearest even, one rounding per operation, no fused
// multiply-add. On the device every operation goes through the explicitly rounded
// intrinsics, so the bits do not depend on --fmad; host code must be compiled with
// -ffp-contract=off and without fast-math.
#pragma once

#include <cstdint>
#include <type_traits>

#include "../common/traj_common.h"

namespace tnx_traj::spline {

namespace search_detail {

// Interval of the smoothing parameter.
constexpr double k_lower = -1.5;
constexpr double k_upper = 1.5;
// Golden-section constant: binary64 nearest to (3 - sqrt(5)) / 2.
constexpr double k_golden = 0x1.8722191a02d61p-2;
// Relative tolerance eps = 2e-8 and the rounded quotient tol / 3 with tol = 1e-4.
constexpr double k_relative_tolerance = 2e-8;
constexpr double k_absolute_tolerance_third = 0x1.179ec9cbd821ep-15;
// Criterion values at or above this bound (or non-finite) stop the search as failed.
// The binary64 literal 1e100 is the smallest binary64 value >= 10^100.
constexpr double k_criterion_bound = 1e100;
constexpr double k_largest_finite = 0x1.fffffffffffffp+1023;

TNX_TRAJ_HD double add(double p, double q) {
#if defined(__CUDA_ARCH__)
    return __dadd_rn(p, q);
#else
    return p + q;
#endif
}
TNX_TRAJ_HD double sub(double p, double q) {
#if defined(__CUDA_ARCH__)
    return __dsub_rn(p, q);
#else
    return p - q;
#endif
}
TNX_TRAJ_HD double mul(double p, double q) {
#if defined(__CUDA_ARCH__)
    return __dmul_rn(p, q);
#else
    return p * q;
#endif
}
TNX_TRAJ_HD double quo(double p, double q) {
#if defined(__CUDA_ARCH__)
    return __ddiv_rn(p, q);
#else
    return p / q;
#endif
}
// Absolute value by comparison only (no library call): +0 for both zeros.
TNX_TRAJ_HD double magnitude(double p) { return (p < 0.0) ? -p : ((p == 0.0) ? 0.0 : p); }

// Fortran SIGN(size, source); a zero source (+0 or -0) gives the positive sign.
TNX_TRAJ_HD double with_sign_of(double size, double source) {
    const double m = magnitude(size);
    return (source >= 0.0) ? m : -m;
}

TNX_TRAJ_HD bool finite_value(double f) { return f >= -k_largest_finite && f <= k_largest_finite; }
TNX_TRAJ_HD bool supported_criterion(double f) { return finite_value(f) && f < k_criterion_bound; }

}  // namespace search_detail

// Trivially copyable aggregate without constructors, so that a CUDA kernel can hold it in
// __shared__ memory and one thread can drive it. No dynamic memory, no globals.
struct ParameterSearch {
    // Interval of uncertainty [lo, hi], best point x_best with value f_best, second-best
    // point x_second (fmin's w) and previous second point x_third (fmin's v) with their
    // values, the current step and the step memory (fmin's d and e), the trial value
    // handed out last, and the bookkeeping of passes and of the call protocol.
    double lo;
    double hi;
    double x_best;
    double x_second;
    double x_third;
    double f_best;
    double f_second;
    double f_third;
    double step;
    double step_memory;
    double trial;
    int32_t pass_count;
    int32_t pass_limit;
    int32_t phase;       // see Phase below
    int32_t failure;     // 1 after a failure (unsupported criterion value or protocol violation)

    enum Phase : int32_t {
        awaiting_first_value = 0,
        ready = 1,
        awaiting_trial_value = 2,
        stopped = 3,
    };

    // Starts a search on [-1.5, 1.5] with the given pass limit (Slingshot passes 500) and
    // returns the first trial value a + c (b - a).
    TNX_TRAJ_HD double begin(int32_t limit) {
        using namespace search_detail;
        lo = k_lower;
        hi = k_upper;
        const double first = add(lo, mul(k_golden, sub(hi, lo)));
        x_best = first;
        x_second = first;
        x_third = first;
        f_best = 0.0;
        f_second = 0.0;
        f_third = 0.0;
        step = 0.0;
        step_memory = 0.0;
        trial = first;
        pass_count = 0;
        pass_limit = limit;
        phase = awaiting_first_value;
        failure = 0;
        return first;
    }

    // Criterion value at the first trial value.
    TNX_TRAJ_HD void first_value(double f) {
        if (phase != awaiting_first_value) {
            fail();
            return;
        }
        if (!search_detail::supported_criterion(f)) {
            fail();
            return;
        }
        f_best = f;
        f_second = f;
        f_third = f;
        phase = ready;
    }

    // One pass. Returns false when the search stops (stopping test, pass limit or
    // failure); otherwise writes the next trial value to *next and returns true.
    TNX_TRAJ_HD bool advance(double* next) {
        using namespace search_detail;
        if (phase != ready) {
            if (phase != stopped) fail();   // advance() without the preceding criterion value
            return false;
        }
        pass_count += 1;
        const double middle = mul(0.5, add(lo, hi));
        const double tol1 = add(mul(k_relative_tolerance, magnitude(x_best)), k_absolute_tolerance_third);
        const double tol2 = mul(2.0, tol1);
        // Stopping test of fmin.
        if (magnitude(sub(x_best, middle)) <= sub(tol2, mul(0.5, sub(hi, lo)))) {
            phase = stopped;
            return false;
        }
        // Pass limit: a pass whose count exceeds the limit computes no trial.
        if (pass_count > pass_limit) {
            phase = stopped;
            return false;
        }
        bool golden_section = true;
        if (magnitude(step_memory) > tol1) {
            // Parabola through the best, second and third points.
            double r = mul(sub(x_best, x_second), sub(f_best, f_third));
            double q = mul(sub(x_best, x_third), sub(f_best, f_second));
            double p = sub(mul(sub(x_best, x_third), q), mul(sub(x_best, x_second), r));
            q = mul(2.0, sub(q, r));
            if (q > 0.0) p = -p;
            q = magnitude(q);
            r = step_memory;
            step_memory = step;
            // Acceptance tests of fmin; a rejected parabola falls back to golden section.
            const bool rejected = (magnitude(p) >= magnitude(mul(mul(0.5, q), r))) ||
                                  (p <= mul(q, sub(lo, x_best))) ||
                                  (p >= mul(q, sub(hi, x_best)));
            if (!rejected) {
                step = quo(p, q);
                const double candidate = add(x_best, step);
                // Keep the trial away from the ends of the interval.
                if (sub(candidate, lo) < tol2) step = with_sign_of(tol1, sub(middle, x_best));
                if (sub(hi, candidate) < tol2) step = with_sign_of(tol1, sub(middle, x_best));
                golden_section = false;
            }
        }
        if (golden_section) {
            step_memory = (x_best >= middle) ? sub(lo, x_best) : sub(hi, x_best);
            step = mul(k_golden, step_memory);
        }
        // Minimum step: never closer than tol1 to the best point.
        double u;
        if (magnitude(step) >= tol1) {
            u = add(x_best, step);
        } else if (magnitude(step) < tol1) {
            u = add(x_best, with_sign_of(tol1, step));
        } else {
            u = step;   // NaN step: only reachable through an overflow in the parabola
        }
        if (!finite_value(u)) {   // not reachable on Slingshot's path; fail closed
            fail();
            return false;
        }
        trial = u;
        phase = awaiting_trial_value;
        *next = u;
        return true;
    }

    // Criterion value at the trial value returned by the last advance().
    TNX_TRAJ_HD void trial_value(double f) {
        if (phase != awaiting_trial_value) {
            fail();
            return;
        }
        if (!search_detail::supported_criterion(f)) {
            fail();
            return;
        }
        const double u = trial;
        if (f <= f_best) {
            // The trial becomes the best point (equal values included).
            if (u >= x_best) {
                lo = x_best;
            } else {
                hi = x_best;
            }
            x_third = x_second;
            f_third = f_second;
            x_second = x_best;
            f_second = f_best;
            x_best = u;
            f_best = f;
        } else {
            if (u < x_best) {
                lo = u;
            } else {
                hi = u;
            }
            if (f <= f_second || x_second == x_best) {
                x_third = x_second;
                f_third = f_second;
                x_second = u;
                f_second = f;
            } else if (f <= f_third || x_third == x_best || x_third == x_second) {
                x_third = u;
                f_third = f;
            }
        }
        phase = ready;
    }

    TNX_TRAJ_HD double best_point() const { return x_best; }    // spar
    TNX_TRAJ_HD double best_value() const { return f_best; }    // criterion value
    TNX_TRAJ_HD int32_t passes() const { return pass_count; }   // reported iterations
    TNX_TRAJ_HD double last_trial() const { return trial; }     // trial whose criterion came last
    TNX_TRAJ_HD bool failed() const { return failure != 0; }

    // Marks the search as failed and stopped (unsupported criterion value, or a call out of
    // protocol order).
    TNX_TRAJ_HD void fail() {
        failure = 1;
        phase = stopped;
    }
};

static_assert(std::is_trivially_copyable<ParameterSearch>::value, "ParameterSearch is copied as plain bytes");
static_assert(std::is_trivially_default_constructible<ParameterSearch>::value,
              "ParameterSearch must be usable in __shared__ memory");
static_assert(std::is_aggregate<ParameterSearch>::value, "ParameterSearch must be an aggregate");

}  // namespace tnx_traj::spline
