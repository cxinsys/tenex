// Seeded random numbers (Mersenne-Twister, inversion normals, rejection sampling) and duplicate
// rows of a double matrix.
//
// The generator core is the MT19937 generator of tenex/csrc/mt19937.h; the AS 241
// coefficients come from CPython's statistics module (PSF-2.0), whose notice is reproduced
// in reference_rng.cpp.
//
// State words (626 int32): word 0 kind code 10403 (Mersenne-Twister, inversion normals,
// rejection sampling); word 1 the position (as R reads it: p in 1..623 the MT19937 word p, state
// word p + 2, for the next draw; 0, 624 and 626 or above the regeneration of the words at the
// next draw); words 2..625 the 624 MT19937 words.
//
// Thread safety: an RngState is a plain value; distinct objects may be used concurrently.
// Nothing here throws, prints or uses global state.
#pragma once

#include <cstdint>
#include <vector>

#include "../common/traj_common.h"

namespace tnx_traj::reference_rng {

constexpr int kStateWords = 626;   // state length in words

class RngState {
public:
    // Default: the state of the integer seed 0 (so that a default object is always valid).
    RngState();

    static Status from_seed(int32_t seed, RngState* out);              // INT32_MIN -> invalid_argument
    // Wrong kind code -> unsupported. Also unsupported: a negative position or 625, and all-zero
    // state words (R seeds such a state anew at random). nullptr -> invalid_argument.
    static Status from_vector(const int32_t* words626, RngState* out);
    void to_vector(int32_t* words626) const;

    double unif();   // one uniform strictly inside (0, 1)
    double norm();   // one standard normal (inversion), consumes two uniforms

    // Sample of `size` distinct values from 1..n, one-based results in out[0..size), with
    // the results of the reference for the same stream state.
    //   Small populations (n <= 10^7) or large samples (size above
    //   n / 2): a pool 1..n; each draw takes pool[j] for j = uniform_index(remaining) and
    //   moves the last remaining value into slot j.
    //   Large populations with small samples: j = uniform_index(n) over the whole
    //   population, drawn again while j was already taken.
    //   size > n >= 1      -> reference_error, sample larger than the population
    //                         (state unchanged)
    //   n = 0, size = 0    -> ok, no draws;  n = 0, size > 0 -> reference_error, empty
    //                         population
    //   n > 2^31 - 1 or n < 0 -> unsupported (state unchanged)
    Status sample_indices(int64_t n, int64_t size, int32_t* out, Diagnostics* diagnostics);

    // One rejection-sampled index in [0, n). Precondition 1 <= n <= 2^62; for n < 1
    // it returns 0 and draws nothing.
    int64_t uniform_index(int64_t n);

private:
    void regenerate();
    uint32_t words_[624];
    int32_t position_;
};

// Duplicate rows of a double matrix (rows x cols, column-major). dup[i] = 1 if row i
// equals an earlier row (+0 == -0, NA == NA, non-NA NaN == non-NA NaN, NA != other NaN,
// otherwise exact equality). Null pointers or negative sizes: no effect.
void duplicated_rows(const double* m, int64_t rows, int64_t cols, uint8_t* dup);

// ---- Helpers used by the k-means code and the tests ----

// Distinct rows of M: zero-based indices of first occurrences in row order.
Status unique_rows(const double* m, int64_t rows, int64_t cols,
                   std::vector<int64_t>* first_rows_zero_based);

// n normal draws: out[i] = mean + (sd * state->norm()), the values of the reference
// for n, mean and sd. Scope: mean finite, sd finite and > 0 (otherwise unsupported, no
// draws).
Status draw_normals(RngState* state, int64_t n, double mean, double sd, double* out);

// The AS 241 quantile used by norm(), for testing against the normal quantile of p.
// Scope 2^-60 <= p <= 1 - 2^-53 (every value a draw can produce), else unsupported.
Status normal_quantile(double p, double* z_out);

}  // namespace tnx_traj::reference_rng
