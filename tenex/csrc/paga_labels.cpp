// Cluster label coding of sc.tl.paga (see paga_labels.h for the contract).
//
// References (upstream behavior followed; no upstream code is included; cited in
// docs/references.md):
//   anndata 0.13.4  AnnData.strings_to_categoricals (natsorted categories)
//   natsort 8.4.0   natsort_keygen(alg=ns.DEFAULT): regex (\d+), int(),
//                   sep_inserter, NFD normalization
//   pandas 3.0.6    pd.Categorical(values): sorted distinct values, NaN code -1
//   scanpy 1.12.4   PAGA._compute_connectivities_v1_2 (cat.codes membership)
// Notice of the Scanpy code followed (BSD-3-Clause): THIRD_PARTY_NOTICES and
// tenex/csrc/third_party/scanpy/.

#include "paga_labels.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <string_view>
#include <unordered_map>

namespace tnx_pt {
namespace paga_labels {
namespace {

// CPython int() refuses decimal strings longer than this (sys.int_info
// default_max_str_digits). natsort then keeps the chunk as text and the key
// comparison raises TypeError, so such labels are rejected.
constexpr std::size_t kMaxIntDigits = 4300;

inline bool is_digit(char c) { return c >= '0' && c <= '9'; }

struct Token {
    bool number;
    uint32_t begin;
    uint32_t end;
};

// natsort key of an ASCII string: alternating text and number chunks, the
// first element always text ("" when the label starts with a digit).
std::vector<Token> natsort_tokens(const std::string& s) {
    std::vector<Token> tokens;
    const std::size_t n = s.size();
    TORCH_CHECK_VALUE(n < std::numeric_limits<uint32_t>::max(), "cluster label is too long");
    if (n != 0 && is_digit(s[0])) tokens.push_back({false, 0, 0});
    std::size_t i = 0;
    while (i < n) {
        const bool number = is_digit(s[i]);
        std::size_t j = i;
        while (j < n && is_digit(s[j]) == number) ++j;
        if (number)
            TORCH_CHECK_VALUE(j - i <= kMaxIntDigits,
                              "a cluster label contains a decimal run longer than ", kMaxIntDigits,
                              " digits, which natsort cannot order. Pass a pandas Categorical");
        tokens.push_back({number, static_cast<uint32_t>(i), static_cast<uint32_t>(j)});
        i = j;
    }
    return tokens;
}

// -1, 0, 1 comparison of two tokens of the same kind.
int compare_token(const std::string& a, const Token& ta, const std::string& b, const Token& tb) {
    std::string_view va(a.data() + ta.begin, ta.end - ta.begin);
    std::string_view vb(b.data() + tb.begin, tb.end - tb.begin);
    if (ta.number) {
        // int(): leading zeros do not change the value
        std::size_t za = 0, zb = 0;
        while (za < va.size() && va[za] == '0') ++za;
        while (zb < vb.size() && vb[zb] == '0') ++zb;
        va.remove_prefix(za);
        vb.remove_prefix(zb);
        if (va.size() != vb.size()) return va.size() < vb.size() ? -1 : 1;
    }
    const int c = va.compare(vb);
    return c < 0 ? -1 : (c > 0 ? 1 : 0);
}

int compare_keys(const std::string& a, const std::vector<Token>& ka,
                 const std::string& b, const std::vector<Token>& kb) {
    const std::size_t m = std::min(ka.size(), kb.size());
    for (std::size_t p = 0; p < m; ++p) {
        // Keys alternate text and numbers from a text element, so equal
        // positions always hold the same kind.
        TORCH_INTERNAL_ASSERT(ka[p].number == kb[p].number);
        const int c = compare_token(a, ka[p], b, kb[p]);
        if (c != 0) return c;
    }
    if (ka.size() == kb.size()) return 0;
    return ka.size() < kb.size() ? -1 : 1;
}

void require_ascii(const std::string& s) {
    for (const char c : s) {
        TORCH_CHECK_VALUE(static_cast<unsigned char>(c) < 0x80,
                          "string cluster labels must be ASCII: anndata orders categories with natsort, "
                          "which applies Unicode NFD normalization. Pass a pandas Categorical to fix the "
                          "category order explicitly");
    }
}

template <typename Key>
void code_sorted(const std::vector<Key>& keys, std::vector<int64_t>& codes,
                 std::vector<int64_t>& first) {
    const int64_t n = static_cast<int64_t>(keys.size());
    std::vector<int64_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&keys](int64_t a, int64_t b) { return keys[a] < keys[b]; });
    codes.assign(n, 0);
    first.clear();
    int64_t code = -1;
    for (int64_t p = 0; p < n; ++p) {
        const int64_t cell = order[p];
        if (p == 0 || keys[order[p - 1]] < keys[cell]) {
            ++code;
            first.push_back(cell);
        }
        codes[cell] = code;
    }
}

}  // namespace

bool natsort_less(const std::string& a, const std::string& b) {
    require_ascii(a);
    require_ascii(b);
    return compare_keys(a, natsort_tokens(a), b, natsort_tokens(b)) < 0;
}

std::vector<std::string> sanitized_string_categories(const std::vector<std::string>& values) {
    std::vector<std::string> categories(values);
    for (const auto& v : categories) require_ascii(v);
    // pd.Categorical: distinct values in code-point (= byte, for ASCII) order
    std::sort(categories.begin(), categories.end());
    categories.erase(std::unique(categories.begin(), categories.end()), categories.end());
    // natsorted is a stable sort of that list by the natsort key
    std::vector<std::vector<Token>> keys;
    keys.reserve(categories.size());
    for (const auto& v : categories) keys.push_back(natsort_tokens(v));
    std::vector<std::size_t> order(categories.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return compare_keys(categories[a], keys[a], categories[b], keys[b]) < 0;
    });
    std::vector<std::string> sorted;
    sorted.reserve(categories.size());
    for (const std::size_t p : order) sorted.push_back(categories[p]);
    return sorted;
}

Coding code_strings(const std::vector<std::string>& values, const torch::Device& device) {
    const int64_t n = static_cast<int64_t>(values.size());
    TORCH_CHECK_VALUE(n >= 1, "clusters must contain at least one label");
    std::unordered_map<std::string_view, int64_t> provisional;
    provisional.reserve(static_cast<std::size_t>(std::min<int64_t>(n, 1 << 20)));
    std::vector<std::string> distinct;
    std::vector<int64_t> cell_ids(n);
    for (int64_t i = 0; i < n; ++i) {
        auto found = provisional.find(std::string_view(values[i]));
        if (found == provisional.end()) {
            require_ascii(values[i]);
            const int64_t id = static_cast<int64_t>(distinct.size());
            provisional.emplace(std::string_view(values[i]), id);
            distinct.push_back(values[i]);
            cell_ids[i] = id;
        } else {
            cell_ids[i] = found->second;
        }
    }
    TORCH_CHECK_VALUE(static_cast<int64_t>(distinct.size()) < n,
                      "every cell has a distinct string label: anndata keeps such a column as strings "
                      "and sc.tl.paga cannot read category codes from it");
    Coding coding;
    coding.string_categories = sanitized_string_categories(distinct);
    std::unordered_map<std::string_view, int64_t> final_code;
    final_code.reserve(coding.string_categories.size());
    for (std::size_t c = 0; c < coding.string_categories.size(); ++c)
        final_code.emplace(std::string_view(coding.string_categories[c]), static_cast<int64_t>(c));
    std::vector<int64_t> remap(distinct.size());
    for (std::size_t d = 0; d < distinct.size(); ++d) remap[d] = final_code.at(std::string_view(distinct[d]));
    torch::Tensor codes = torch::empty({n}, torch::TensorOptions().dtype(torch::kInt64));
    int64_t* out = codes.data_ptr<int64_t>();
    for (int64_t i = 0; i < n; ++i) out[i] = remap[cell_ids[i]];
    coding.n_clusters = static_cast<int64_t>(coding.string_categories.size());
    coding.codes = device.is_cpu() ? codes : codes.to(device);
    return coding;
}

Coding code_category_codes_cpu(const torch::Tensor& input) {
    TORCH_CHECK_VALUE(input.dim() == 1 && input.numel() >= 1,
                      "category codes must be a nonempty one-dimensional array");
    const auto type = input.scalar_type();
    TORCH_CHECK_TYPE(type == torch::kInt8 || type == torch::kInt16 || type == torch::kInt32 ||
                         type == torch::kInt64,
                     "category codes must be signed integers");
    torch::Tensor codes = input.to(torch::kInt64).contiguous();
    const int64_t* c = codes.data_ptr<int64_t>();
    int64_t max_code = -1;
    for (int64_t i = 0; i < codes.numel(); ++i) {
        TORCH_CHECK_VALUE(c[i] >= 0,
                          "cluster labels contain missing values (category code -1), which sc.tl.paga "
                          "cannot place in a cluster");
        max_code = std::max(max_code, c[i]);
    }
    Coding coding;
    coding.codes = codes;
    coding.n_clusters = max_code + 1;
    return coding;
}

Coding code_numeric_cpu(const torch::Tensor& input) {
    TORCH_CHECK_VALUE(input.dim() == 1 && input.numel() >= 1,
                      "clusters must be a nonempty one-dimensional array");
    const auto type = input.scalar_type();
    torch::Tensor values = input.contiguous();
    const int64_t n = values.numel();
    std::vector<int64_t> codes, first;
    if (type == torch::kFloat32 || type == torch::kFloat64) {
        std::vector<double> keys(n);
        if (type == torch::kFloat32) {
            const float* v = values.data_ptr<float>();
            for (int64_t i = 0; i < n; ++i) keys[i] = static_cast<double>(v[i]);
        } else {
            const double* v = values.data_ptr<double>();
            for (int64_t i = 0; i < n; ++i) keys[i] = v[i];
        }
        for (auto& k : keys) {
            TORCH_CHECK_VALUE(!std::isnan(k),
                              "cluster labels contain NaN, which pd.Categorical treats as missing");
            if (k == 0.0) k = 0.0;  // -0.0 and 0.0 are one category
        }
        code_sorted(keys, codes, first);
    } else if (type == torch::kBool || type == torch::kUInt8 || type == torch::kInt8 ||
               type == torch::kInt16 || type == torch::kInt32 || type == torch::kInt64) {
        torch::Tensor wide = values.to(torch::kInt64);
        const int64_t* v = wide.data_ptr<int64_t>();
        std::vector<int64_t> keys(v, v + n);
        code_sorted(keys, codes, first);
    } else {
        TORCH_CHECK_TYPE(false, "numeric cluster labels must be bool, integer, float32, or float64, got ",
                         type);
    }
    Coding coding;
    coding.codes = torch::from_blob(codes.data(), {n}, torch::kInt64).clone();
    coding.n_clusters = static_cast<int64_t>(first.size());
    torch::Tensor first_t = torch::from_blob(first.data(), {coding.n_clusters}, torch::kInt64).clone();
    coding.numeric_categories = values.index_select(0, first_t);
    return coding;
}

Coding code_labels(int64_t kind, const torch::Tensor& values,
                   const std::vector<std::string>& strings,
                   const torch::Device& device) {
    if (kind == kStrings) return code_strings(strings, device);
    TORCH_CHECK_VALUE(values.device() == device,
                      "cluster labels must be on the device of the cell coordinates");
    if (kind == kCategoryCodes) {
#if defined(TENEX_WITH_CUDA)
        if (values.is_cuda()) return code_category_codes_cuda(values);
#endif
        return code_category_codes_cpu(values);
    }
    TORCH_CHECK_VALUE(kind == kNumeric, "unknown cluster label kind ", kind);
#if defined(TENEX_WITH_CUDA)
    if (values.is_cuda()) return code_numeric_cuda(values);
#endif
    return code_numeric_cpu(values);
}

}  // namespace paga_labels
}  // namespace tnx_pt
