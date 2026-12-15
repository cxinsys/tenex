// Character coercion of cluster labels (as in the Slingshot reference). Host only.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "../common/traj_common.h"

namespace tnx_traj::labels {

// Character form of a double. Returns false for NA (a NaN whose low 32 bits are 1954);
// *out is then empty.
bool double_to_string(double x, std::string* out);
// Character form of an integer. Returns false for NA (INT32_MIN).
bool integer_to_string(int32_t v, std::string* out);
// Character form of a logical. v: 1 = TRUE, 0 = FALSE, any other value = NA (returns false).
bool logical_to_string(int32_t v, std::string* out);

enum class Kind { integer, real, string, factor, logical };

// One label vector of n cells. Exactly one of the arrays is used, by kind:
//   integer: ints (INT32_MIN = NA); real: reals; string: strings + string_na;
//   factor: codes (1-based, 0 = NA) into levels; logical: unsupported.
struct LabelInput {
    Kind kind = Kind::string;
    int64_t n = 0;
    const int32_t* ints = nullptr;
    const double* reals = nullptr;
    const std::vector<std::string>* strings = nullptr;
    const std::vector<uint8_t>* string_na = nullptr;    // 1 = NA, may be nullptr
    const int32_t* codes = nullptr;
    const std::vector<std::string>* levels = nullptr;
};

struct ClusterLabels {
    std::vector<std::string> cluster_names;   // first appearance, "-1" removed
    std::vector<int64_t> cell_cluster;        // per cell: index into cluster_names, -1 = unclustered
    bool na_message = false;                  // set when some labels were NA
};
// logical labels or an empty-string label -> unsupported; no cluster left (every label NA
// or "-1") -> reference_error, with the reason in diagnostics->message.
Status slingshot_cluster_labels(const LabelInput& labels, ClusterLabels* out,
                                Diagnostics* diagnostics);

// Converts start/end arguments (same LabelInput, n = number of entries).
Status coerce_names(const LabelInput& values, std::vector<std::string>* names,
                    std::vector<uint8_t>* is_na);
// End clusters: each must name an existing cluster, else reference_error (reason in
// diagnostics->message).
// Writes zero-based cluster indices in the given order (repeats kept).
Status match_end_clusters(const std::vector<std::string>& end_names,
                          const std::vector<std::string>& cluster_names,
                          std::vector<int64_t>* indices, Diagnostics* diagnostics);
// Start clusters: zero-based index per entry, -1 when absent (no error).
std::vector<int64_t> match_start_clusters(const std::vector<std::string>& start_names,
                                          const std::vector<std::string>& cluster_names);
}  // namespace tnx_traj::labels
