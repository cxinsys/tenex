// Numeric label formatting: the decimal text of one binary64.
#pragma once
#include <cstdint>
#include <string>

namespace tnx_traj::labels {

// Decimal text of one binary64 with at most 15 significant digits, fixed or scientific
// notation by the shorter width (fixed on equal widths), decimal point ".".
// Returns false for NA (a NaN whose low 32 bits are 1954). *out is then empty.
// Otherwise writes the string to *out and returns true. out may be nullptr (the result is
// then discarded). If an internal consistency check fails (this cannot happen for binary64
// inputs), returns false with *out empty, never a wrong string.
// Callers tell NA apart by its bit pattern.
bool real_label_text(double x, std::string* out);

// Optional diagnostics for tests: the decimal exponent, the significant-digit count and the
// notation of x. Returns false for NaN, the infinities and the zeros, true otherwise.
struct RealLabelForm {
    int32_t decimal_exponent = 0;    // E
    int32_t significant_digits = 0;  // n, 1..15
    bool scientific = false;         // notation chosen by comparing the two lengths
};
bool real_label_form(double x, RealLabelForm* form);

}  // namespace tnx_traj::labels
