// Seeded random numbers (Mersenne-Twister, inversion normals, rejection sampling) and duplicate
// rows of a double matrix.
//
// ---------------------------------------------------------------------------------
// The block regeneration and tempering of the words are those of the MT19937 generator of
// tenex/csrc/mt19937.h.
//
// ---------------------------------------------------------------------------------
// The rational-approximation coefficients of the normal quantile (M. J. Wichura,
// "Algorithm AS 241", Applied Statistics 37(3), 477-484, 1988) are copied from the
// function _normal_dist_inv_cdf of CPython 3.13 Lib/statistics.py
// (https://github.com/python/cpython/blob/3.13/Lib/statistics.py, file SHA-256
// 80b677e786418c299ced99993f4a89804d4532e0b5e26971286713a6de538c18), which is
// Copyright (c) 2001-2024 Python Software Foundation; All Rights Reserved, and is
// licensed under the Python Software Foundation License Version 2 (PSF-2.0).
// ---------------------------------------------------------------------------------
//
// Build with -ffp-contract=off and without fast-math.

#include "reference_rng.h"

#include "../../mt19937.h"

#include <cmath>
#include <cstring>
#include <new>
#include <climits>
#include <unordered_map>
#include <unordered_set>

namespace tnx_traj::reference_rng {
namespace {

constexpr int kWords = tenex_mt19937::kDegree;     // MT19937 state words
constexpr int32_t kKindCode = 10403;
constexpr int64_t kHashThreshold = 10000000;  // up to this n, sample_indices always uses the pool

double from_bits(uint64_t b) {
    double v;
    std::memcpy(&v, &b, sizeof v);
    return v;
}
uint64_t bits_of(double v) {
    uint64_t b;
    std::memcpy(&b, &v, sizeof b);
    return b;
}

// Fills words[0..623] with the state for an integer seed (the state that the reference
// seeding gives); the caller sets the position to 624.
void seed_words(int32_t seed, uint32_t* words) {
    uint32_t t = static_cast<uint32_t>(seed);
    for (int j = 0; j < 50; ++j) t = 69069u * t + 1u;
    t = 69069u * t + 1u;  // first of the 625 values: the position slot, then overwritten
    for (int j = 0; j < kWords; ++j) {
        t = 69069u * t + 1u;
        words[j] = t;
    }
}

// AS 241 (PPND16) normal quantile for 0 < p < 1.
double quantile_as241(double p) {
    const double q = p - 0.5;
    if (std::fabs(q) <= 0.425) {
        const double r = 0.180625 - q * q;
        const double num =
            (((((((2.5090809287301226727e+3 * r + 3.3430575583588128105e+4) * r +
                  6.7265770927008700853e+4) * r + 4.5921953931549871457e+4) * r +
                1.3731693765509461125e+4) * r + 1.9715909503065514427e+3) * r +
              1.3314166789178437745e+2) * r + 3.3871328727963666080e+0);
        const double den =
            (((((((5.2264952788528545610e+3 * r + 2.8729085735721942674e+4) * r +
                  3.9307895800092710610e+4) * r + 2.1213794301586595867e+4) * r +
                5.3941960214247511077e+3) * r + 6.8718700749205790830e+2) * r +
              4.2313330701600911252e+1) * r + 1.0);
        return (q * num) / den;
    }
    double r = (q < 0.0) ? p : (1.0 - p);
    r = std::sqrt(-std::log(r));
    double value;
    if (r <= 5.0) {
        r = r - 1.6;
        const double num =
            (((((((7.7454501427834140764e-4 * r + 2.2723844989269184583e-2) * r +
                  2.4178072517745061177e-1) * r + 1.2704582524523683826e+0) * r +
                3.6478483247632045880e+0) * r + 5.7694972214606914055e+0) * r +
              4.6303378461565452959e+0) * r + 1.4234371107496835773e+0);
        const double den =
            (((((((1.0507500716444168432e-9 * r + 5.4759380849953449460e-4) * r +
                  1.5198666563616457197e-2) * r + 1.4810397642748007459e-1) * r +
                6.8976733498510000455e-1) * r + 1.6763848301838038494e+0) * r +
              2.0531916266377588219e+0) * r + 1.0);
        value = num / den;
    } else {
        r = r - 5.0;
        const double num =
            (((((((2.0103343992922881326e-7 * r + 2.7115555687434875782e-5) * r +
                  1.2426609473880784386e-3) * r + 2.6532189526576123093e-2) * r +
                2.9656057182850489123e-1) * r + 1.7848265399172913358e+0) * r +
              5.4637849111641143699e+0) * r + 6.6579046435011037772e+0);
        const double den =
            (((((((2.0442631033899397856e-15 * r + 1.4215117583164458887e-7) * r +
                  1.8463183175100546818e-5) * r + 7.8686913114561325910e-4) * r +
                1.4875361290850614852e-2) * r + 1.3692988092273580531e-1) * r +
              5.9983220655588793769e-1) * r + 1.0);
        value = num / den;
    }
    return (q < 0.0) ? -value : value;
}

// ---- Duplicate-row helpers
// Key of one coordinate under the duplicate-row rule: NA, other NaN, or a number with +0
// and -0 merged. Two coordinates are equal exactly when their keys are equal.
uint64_t coordinate_key(double v) {
    if (std::isnan(v)) {
        const uint32_t low = static_cast<uint32_t>(bits_of(v) & 0xffffffffu);
        return (low == 1954u) ? 0x7ff00000000007a2ull : 0x7ff8000000000000ull;
    }
    if (v == 0.0) return 0;
    return bits_of(v);
}

uint64_t mix64(uint64_t h) {
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ull;
    h ^= h >> 33;
    return h;
}

bool same_row(const double* m, int64_t rows, int64_t cols, int64_t r1, int64_t r2) {
    for (int64_t c = 0; c < cols; ++c)
        if (coordinate_key(m[r1 + rows * c]) != coordinate_key(m[r2 + rows * c])) return false;
    return true;
}

// Marks duplicates (dup may be nullptr) and collects first occurrences (may be nullptr).
void mark_rows(const double* m, int64_t rows, int64_t cols, uint8_t* dup,
               std::vector<int64_t>* firsts) {
    std::unordered_multimap<uint64_t, int64_t> seen;
    seen.reserve(static_cast<size_t>(rows) * 2 + 1);
    for (int64_t r = 0; r < rows; ++r) {
        uint64_t h = 0x9e3779b97f4a7c15ull;
        for (int64_t c = 0; c < cols; ++c)
            h = mix64(h ^ coordinate_key(m[r + rows * c])) + static_cast<uint64_t>(c);
        bool is_dup = false;
        auto range = seen.equal_range(h);
        for (auto it = range.first; it != range.second && !is_dup; ++it)
            is_dup = same_row(m, rows, cols, it->second, r);
        if (dup) dup[r] = is_dup ? 1 : 0;
        if (!is_dup) {
            seen.emplace(h, r);
            if (firsts) firsts->push_back(r);
        }
    }
}

}  // namespace

// ---------------------------------------------------------------- RngState
RngState::RngState() : position_(kWords) { seed_words(0, words_); }

Status RngState::from_seed(int32_t seed, RngState* out) {
    if (out == nullptr || seed == INT32_MIN) return Status::invalid_argument;
    seed_words(seed, out->words_);
    out->position_ = kWords;
    return Status::ok;
}

Status RngState::from_vector(const int32_t* words626, RngState* out) {
    if (out == nullptr || words626 == nullptr) return Status::invalid_argument;
    if (words626[0] != kKindCode) return Status::unsupported;
    bool all_zero = true;
    for (int i = 0; i < kWords; ++i) all_zero = all_zero && (words626[2 + i] == 0);
    if (all_zero) return Status::unsupported;
    // As R reads a state: a position of 0 becomes 624 when the state is read; 624 and one of 626
    // or above regenerate the words at the next draw (unif) and stay until then. A negative
    // position and 625 (which R handles otherwise) are not taken.
    if (words626[1] < 0 || words626[1] == kWords + 1) return Status::unsupported;
    for (int i = 0; i < kWords; ++i) out->words_[i] = static_cast<uint32_t>(words626[2 + i]);
    out->position_ = words626[1] == 0 ? kWords : words626[1];
    return Status::ok;
}

void RngState::to_vector(int32_t* words626) const {
    if (words626 == nullptr) return;
    words626[0] = kKindCode;
    words626[1] = position_;
    for (int i = 0; i < kWords; ++i) words626[2 + i] = static_cast<int32_t>(words_[i]);
}

void RngState::regenerate() {
    tenex_mt19937::regenerate(words_);
    position_ = 0;
}

double RngState::unif() {
    if (position_ >= kWords) regenerate();
    const uint32_t y = tenex_mt19937::temper(words_[position_++]);
    const double u = static_cast<double>(y) * 2.3283064365386963e-10;  // exact: y * 2^-32
    if (u <= 0.0) return from_bits(0x3de00000000fffffull);
    if (1.0 - u <= 0.0) return from_bits(0x3feffffffff00000ull);
    return u;
}

double RngState::norm() {
    constexpr double kScale = 134217728.0;  // 2^27
    const double u1 = unif();
    const double v = std::floor(kScale * u1) + unif();
    return quantile_as241(v / kScale);
}

int64_t RngState::uniform_index(int64_t n) {
    if (n < 1) return 0;
    int bits = 0;
    while (bits < 62 && (int64_t{1} << bits) < n) ++bits;  // ceil(log2(n))
    const int chunks = bits / 16 + 1;
    const uint64_t mask = (uint64_t{1} << bits) - 1;
    for (;;) {
        uint64_t v = 0;
        for (int c = 0; c < chunks; ++c)
            v = 65536u * v + static_cast<uint64_t>(std::floor(65536.0 * unif()));
        v &= mask;
        if (v < static_cast<uint64_t>(n)) return static_cast<int64_t>(v);
    }
}

Status RngState::sample_indices(int64_t n, int64_t size, int32_t* out, Diagnostics* diagnostics) {
    try {
        if (size < 0 || (size > 0 && out == nullptr)) return Status::invalid_argument;
        if (n == 0) {
            if (size == 0) return Status::ok;
            if (diagnostics)
                diagnostics->message = "cannot draw a sample from an empty population (n = 0)";
            return Status::reference_error;
        }
        if (n < 0) return Status::unsupported;
        if (size > n) {
            if (diagnostics) {
                diagnostics->message =
                    "sample size exceeds the population size. Sampling without replacement "
                    "needs size <= n";
            }
            return Status::reference_error;
        }
        if (n > INT32_MAX) return Status::unsupported;  // the reference returns doubles there
        if (n > kHashThreshold && static_cast<double>(size) <= static_cast<double>(n) / 2.0) {
            // Large population, small sample: indices over the whole population, drawn
            // again when already taken.
            std::unordered_set<int64_t> chosen;
            chosen.reserve(static_cast<size_t>(size) * 2 + 1);
            for (int64_t i = 0; i < size; ++i) {
                int64_t j;
                do {
                    j = uniform_index(n);
                } while (chosen.count(j) != 0);
                chosen.insert(j);
                out[i] = static_cast<int32_t>(j + 1);
            }
            return Status::ok;
        }
        std::vector<int32_t> pool(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) pool[static_cast<size_t>(i)] = static_cast<int32_t>(i + 1);
        int64_t live = n;
        for (int64_t i = 0; i < size; ++i) {
            const int64_t j = uniform_index(live);
            out[i] = pool[static_cast<size_t>(j)];
            pool[static_cast<size_t>(j)] = pool[static_cast<size_t>(live - 1)];
            --live;
        }
        return Status::ok;
    } catch (...) {
        return Status::internal_error;
    }
}

// ---------------------------------------------------------------- duplicated rows
void duplicated_rows(const double* m, int64_t rows, int64_t cols, uint8_t* dup) {
    if (dup == nullptr || rows <= 0 || cols < 0 || (cols > 0 && m == nullptr)) return;
    try {
        mark_rows(m, rows, cols, dup, nullptr);
    } catch (...) {
        // Out of memory for the hash table: quadratic fallback without allocation.
        for (int64_t r = 0; r < rows; ++r) {
            dup[r] = 0;
            for (int64_t e = 0; e < r && !dup[r]; ++e)
                if (same_row(m, rows, cols, e, r)) dup[r] = 1;
        }
    }
}

Status unique_rows(const double* m, int64_t rows, int64_t cols,
                   std::vector<int64_t>* first_rows_zero_based) {
    try {
        if (first_rows_zero_based == nullptr || rows < 0 || cols < 0) return Status::invalid_argument;
        if (rows > 0 && cols > 0 && m == nullptr) return Status::invalid_argument;
        first_rows_zero_based->clear();
        mark_rows(m, rows, cols, nullptr, first_rows_zero_based);
        return Status::ok;
    } catch (...) {
        return Status::internal_error;
    }
}

Status draw_normals(RngState* state, int64_t n, double mean, double sd, double* out) {
    if (state == nullptr || n < 0 || (n > 0 && out == nullptr)) return Status::invalid_argument;
    if (!std::isfinite(mean) || !std::isfinite(sd) || !(sd > 0.0)) return Status::unsupported;
    for (int64_t i = 0; i < n; ++i) out[i] = mean + (sd * state->norm());
    return Status::ok;
}

Status normal_quantile(double p, double* z_out) {
    if (z_out == nullptr || std::isnan(p)) return Status::invalid_argument;
    if (!(p >= 0x1p-60 && p <= 1.0 - 0x1p-53)) return Status::unsupported;
    *z_out = quantile_as241(p);
    return Status::ok;
}

}  // namespace tnx_traj::reference_rng
