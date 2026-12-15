#pragma once
// Cluster label coding of sc.tl.paga (Scanpy 1.12.4) for tenex.pseudotime.paga.
//
// Scanpy uses adata.obs[groups].cat.codes as the cluster memberships. The
// coding therefore follows three input kinds:
//
//   kCategoryCodes  pandas Categorical codes, used as given. The PAGA matrix
//                   has max(code) + 1 rows, as the reference sizes the
//                   clustering by the largest membership value: an unused
//                   interior category keeps an empty row, unused trailing
//                   categories are dropped. Missing values (code -1) are
//                   rejected.
//   kStrings        plain strings, which anndata 0.13 sanitizes with
//                   pd.Categorical (code-point order of the distinct values)
//                   followed by natsort.natsorted (natsort 8.4, ns.DEFAULT):
//                   keys alternate text chunks and unsigned decimal integers,
//                   with an empty leading chunk when the label starts with a
//                   digit, and equal keys keep code-point order. natsort
//                   normalizes to NFD first, so only ASCII labels are coded
//                   here and other labels must come as a Categorical. A
//                   column with as many distinct strings as cells is not
//                   converted by anndata and Scanpy fails; this is rejected.
//   kNumeric        numeric or boolean values, coded as pd.Categorical(values):
//                   ascending distinct values, NaN rejected, -0.0 equal to 0.0.
//
// CPU tensors are coded on the CPU and CUDA tensors on the device (CUB radix
// sort and custom kernels). String labels are host objects; their codes are
// computed in C++ on the host and copied to the target device once.

#include <torch/extension.h>

#include <cstdint>
#include <string>
#include <vector>

namespace tnx_pt {
namespace paga_labels {

enum Kind : int64_t { kCategoryCodes = 0, kStrings = 1, kNumeric = 2 };

struct Coding {
    torch::Tensor codes;                         // int64, one per cell, on the target device
    int64_t n_clusters = 0;                      // rows of the PAGA matrix
    torch::Tensor numeric_categories;            // kNumeric: distinct values (input dtype)
    std::vector<std::string> string_categories;  // kStrings: ordered distinct labels
};

// natsort 8.4 ns.DEFAULT comparison of two ASCII strings (strict weak order).
bool natsort_less(const std::string& a, const std::string& b);

// Ordered categories of anndata strings_to_categoricals for ASCII strings.
std::vector<std::string> sanitized_string_categories(const std::vector<std::string>& values);

Coding code_category_codes_cpu(const torch::Tensor& codes);
Coding code_numeric_cpu(const torch::Tensor& values);
Coding code_strings(const std::vector<std::string>& values, const torch::Device& device);
#if defined(TENEX_WITH_CUDA)
Coding code_category_codes_cuda(const torch::Tensor& codes);
Coding code_numeric_cuda(const torch::Tensor& values);
#endif

// Dispatch on the input kind and the device of ``values``. ``strings`` is
// used only for kStrings; ``device`` is the device of the cell coordinates.
Coding code_labels(int64_t kind, const torch::Tensor& values,
                   const std::vector<std::string>& strings,
                   const torch::Device& device);

}  // namespace paga_labels
}  // namespace tnx_pt
