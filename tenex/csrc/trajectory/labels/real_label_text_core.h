// Table-parameterised entry points of the numeric label formatting, for tests that compare
// powers-of-ten tables in one process. TENEX code calls real_label_text.h only.
#pragma once
#include <string>

#include "real_label_text.h"
#include "scale_powers.h"

namespace tnx_traj::labels::detail {

// Source of P(j) for |j| >= 28 (same contract as scale_power of scale_powers.h).
using ScalePowerSource = bool (*)(int j, Binary80Bits* out);

// real_label_text / real_label_form with the given source of P(j) instead of scale_power.
bool real_label_text_with(double x, ScalePowerSource powers, std::string* out);
bool real_label_form_with(double x, ScalePowerSource powers, RealLabelForm* form);

// Pieces of the formatter, exposed for unit tests:
// B(m), the binary64 nearest to 10^m, for 0 <= m <= 27, else 0.
double b_power(int m);
// Spellings of a finite nonzero x: fixed with f fraction digits, scientific with
// n significant digits, trailing zeros (and a bare point) removed. false on bad arguments.
bool spell_fixed_text(double x, int f, std::string* out);
bool spell_scientific_text(double x, int n, std::string* out);

}  // namespace tnx_traj::labels::detail
