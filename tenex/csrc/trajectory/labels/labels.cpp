// Character coercion of cluster labels (as in the Slingshot reference). Host only.
//
// Doubles are converted by real_label_text (real_label_text.h).
#include "labels.h"

#include <cmath>
#include <cstring>
#include <exception>
#include <string>
#include <unordered_map>
#include <vector>

#include "real_label_text.h"

namespace tnx_traj::labels {
namespace {

// Low 32 bits of the payload of NA (a NaN): 1954.
constexpr uint32_t kNaLowWord = 1954u;
const char* const kUnclustered = "-1";

void append_int32(int32_t v, std::string* out) {
    char buf[12];
    int t = 0;
    // |INT32_MIN| is excluded by the callers (it is NA); negate in 64 bits anyway
    int64_t a = v;
    const bool negative = a < 0;
    if (negative) a = -a;
    do {
        buf[t++] = static_cast<char>('0' + a % 10);
        a /= 10;
    } while (a != 0);
    if (negative) out->push_back('-');
    while (t > 0) out->push_back(buf[--t]);
}

// One converted entry: a string or NA.
struct Converted {
    std::string text;
    bool na = false;
};

// Converts entry i of a label vector. Returns invalid_argument for a factor code
// outside 0..levels, internal_error when a conversion invariant fails.
Status convert_entry(const LabelInput& in, int64_t i, Converted* c) {
    c->text.clear();
    c->na = false;
    switch (in.kind) {
        case Kind::integer:
            c->na = !integer_to_string(in.ints[i], &c->text);
            return Status::ok;
        case Kind::real: {
            const double x = in.reals[i];
            if (!double_to_string(x, &c->text)) {
                uint64_t bits;
                std::memcpy(&bits, &x, sizeof bits);
                const bool is_na = std::isnan(x) && static_cast<uint32_t>(bits) == kNaLowWord;
                if (!is_na) return Status::internal_error;
                c->na = true;
            }
            return Status::ok;
        }
        case Kind::string:
            if (in.string_na != nullptr && (*in.string_na)[static_cast<size_t>(i)] != 0) {
                c->na = true;
            } else {
                c->text = (*in.strings)[static_cast<size_t>(i)];
            }
            return Status::ok;
        case Kind::factor: {
            const int32_t code = in.codes[i];
            if (code == 0) {
                c->na = true;
                return Status::ok;
            }
            if (code < 0 || static_cast<size_t>(code) > in.levels->size()) return Status::invalid_argument;
            c->text = (*in.levels)[static_cast<size_t>(code) - 1];
            return Status::ok;
        }
        case Kind::logical:
            // Only coerce_names accepts logical values (labels are rejected earlier).
            if (in.ints != nullptr) {
                c->na = !logical_to_string(in.ints[i], &c->text);
            } else if (in.string_na != nullptr && (*in.string_na)[static_cast<size_t>(i)] != 0) {
                c->na = true;
            } else {
                c->text = (*in.strings)[static_cast<size_t>(i)];
            }
            return Status::ok;
    }
    return Status::internal_error;
}

// Shape and pointer checks for one label vector.
Status validate(const LabelInput& in) {
    if (in.n < 0) return Status::invalid_argument;
    if (in.n == 0) return Status::ok;
    const size_t n = static_cast<size_t>(in.n);
    switch (in.kind) {
        case Kind::integer:
            return in.ints != nullptr ? Status::ok : Status::invalid_argument;
        case Kind::real:
            return in.reals != nullptr ? Status::ok : Status::invalid_argument;
        case Kind::string:
            if (in.strings == nullptr || in.strings->size() != n) return Status::invalid_argument;
            if (in.string_na != nullptr && in.string_na->size() != n) return Status::invalid_argument;
            return Status::ok;
        case Kind::factor:
            return (in.codes != nullptr && in.levels != nullptr) ? Status::ok : Status::invalid_argument;
        case Kind::logical:
            if (in.ints != nullptr) return Status::ok;
            if (in.strings == nullptr || in.strings->size() != n) return Status::invalid_argument;
            if (in.string_na != nullptr && in.string_na->size() != n) return Status::invalid_argument;
            return Status::ok;
    }
    return Status::invalid_argument;
}

void set_message(Diagnostics* diagnostics, const char* text) {
    if (diagnostics != nullptr) diagnostics->message = text;
}

}  // namespace


bool double_to_string(double x, std::string* out) {
    return real_label_text(x, out);
}

bool integer_to_string(int32_t v, std::string* out) {
    std::string local;
    std::string* dst = out != nullptr ? out : &local;
    dst->clear();
    if (v == INT32_MIN) return false;
    append_int32(v, dst);
    return true;
}

bool logical_to_string(int32_t v, std::string* out) {
    std::string local;
    std::string* dst = out != nullptr ? out : &local;
    dst->clear();
    if (v == 1) {
        dst->assign("TRUE");
        return true;
    }
    if (v == 0) {
        dst->assign("FALSE");
        return true;
    }
    return false;
}

Status slingshot_cluster_labels(const LabelInput& labels, ClusterLabels* out,
                                Diagnostics* diagnostics) {
    try {
        if (out == nullptr) return Status::invalid_argument;
        out->cluster_names.clear();
        out->cell_cluster.clear();
        out->na_message = false;
        const Status v = validate(labels);
        if (v != Status::ok) {
            set_message(diagnostics, "invalid label vector (null pointer or size mismatch)");
            return v;
        }
        if (labels.kind == Kind::logical) {
            // The reference fails on logical labels (with a C stack overflow error).
            set_message(diagnostics, "logical cluster labels are not supported");
            return Status::unsupported;
        }
        const int64_t n = labels.n;
        // All distinct strings in first-appearance order, "-1" included.
        std::vector<std::string> names;
        std::unordered_map<std::string, int64_t> name_slot;
        std::vector<int64_t> cell_slot(static_cast<size_t>(n), -1);
        // Caches from the raw value to its slot, so each distinct value is converted once.
        std::unordered_map<uint64_t, int64_t> value_slot;
        std::vector<int64_t> code_slot;
        if (labels.kind == Kind::factor) code_slot.assign(labels.levels->size() + 1, -1);
        bool saw_na = false;
        Converted c;
        for (int64_t i = 0; i < n; ++i) {
            uint64_t key = 0;
            bool cached = false;
            if (labels.kind == Kind::integer) {
                key = static_cast<uint32_t>(labels.ints[i]);
                cached = true;
            } else if (labels.kind == Kind::real) {
                std::memcpy(&key, &labels.reals[i], sizeof key);
                cached = true;
            } else if (labels.kind == Kind::factor) {
                const int32_t code = labels.codes[i];
                if (code >= 0 && static_cast<size_t>(code) <= labels.levels->size() &&
                    code_slot[static_cast<size_t>(code)] >= 0) {
                    cell_slot[static_cast<size_t>(i)] = code_slot[static_cast<size_t>(code)];
                    continue;
                }
            }
            if (cached) {
                const auto it = value_slot.find(key);
                if (it != value_slot.end()) {
                    cell_slot[static_cast<size_t>(i)] = it->second;
                    continue;
                }
            }
            const Status st = convert_entry(labels, i, &c);
            if (st != Status::ok) {
                set_message(diagnostics, st == Status::invalid_argument
                                             ? "factor code outside 0..number of levels"
                                             : "internal conversion failure");
                return st;
            }
            if (c.na) {
                saw_na = true;                       // NA becomes "-1"
                c.text.assign(kUnclustered);
            } else if (c.text.empty()) {
                // The reference renames an empty-string cluster to its position and can
                // then fail; such labels are rejected (fail closed).
                set_message(diagnostics, "empty-string cluster labels are not supported");
                return Status::unsupported;
            }
            int64_t slot;
            const auto it = name_slot.find(c.text);
            if (it == name_slot.end()) {
                slot = static_cast<int64_t>(names.size());
                name_slot.emplace(c.text, slot);
                names.push_back(c.text);
            } else {
                slot = it->second;
            }
            cell_slot[static_cast<size_t>(i)] = slot;
            if (cached) value_slot.emplace(key, slot);
            if (labels.kind == Kind::factor) code_slot[static_cast<size_t>(labels.codes[i])] = slot;
        }
        // Drop the cluster named exactly "-1".
        int64_t removed = -1;
        const auto it = name_slot.find(kUnclustered);
        if (it != name_slot.end()) removed = it->second;
        if (static_cast<int64_t>(names.size()) - (removed >= 0 ? 1 : 0) == 0 && n > 0) {
            // No cluster remains (every label NA or "-1"); the reference fails here as well.
            set_message(diagnostics, "no cluster remains: every label is missing or \"-1\"");
            return Status::reference_error;
        }
        out->cluster_names.reserve(names.size());
        for (int64_t j = 0; j < static_cast<int64_t>(names.size()); ++j) {
            if (j != removed) out->cluster_names.push_back(std::move(names[static_cast<size_t>(j)]));
        }
        out->cell_cluster.resize(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            const int64_t slot = cell_slot[static_cast<size_t>(i)];
            int64_t idx;
            if (slot == removed) {
                idx = -1;
            } else {
                idx = (removed >= 0 && slot > removed) ? slot - 1 : slot;
            }
            out->cell_cluster[static_cast<size_t>(i)] = idx;
        }
        out->na_message = saw_na;
        return Status::ok;
    } catch (const std::bad_alloc&) {
        set_message(diagnostics, "out of memory");
        return Status::internal_error;
    } catch (...) {
        set_message(diagnostics, "internal error");
        return Status::internal_error;
    }
}

Status coerce_names(const LabelInput& values, std::vector<std::string>* names,
                    std::vector<uint8_t>* is_na) {
    try {
        if (names == nullptr) return Status::invalid_argument;
        names->clear();
        if (is_na != nullptr) is_na->clear();
        const Status v = validate(values);
        if (v != Status::ok) return v;
        names->reserve(static_cast<size_t>(values.n));
        if (is_na != nullptr) is_na->reserve(static_cast<size_t>(values.n));
        Converted c;
        for (int64_t i = 0; i < values.n; ++i) {
            const Status st = convert_entry(values, i, &c);
            if (st != Status::ok) return st;
            // NA is stored as "" (never a cluster name: empty labels are rejected), flagged
            // in is_na.
            names->push_back(c.na ? std::string() : c.text);
            if (is_na != nullptr) is_na->push_back(c.na ? 1 : 0);
        }
        return Status::ok;
    } catch (...) {
        return Status::internal_error;
    }
}

Status match_end_clusters(const std::vector<std::string>& end_names,
                          const std::vector<std::string>& cluster_names,
                          std::vector<int64_t>* indices, Diagnostics* diagnostics) {
    try {
        if (indices == nullptr) return Status::invalid_argument;
        indices->clear();
        std::unordered_map<std::string, int64_t> pos;
        for (size_t j = 0; j < cluster_names.size(); ++j) {
            pos.emplace(cluster_names[j], static_cast<int64_t>(j));   // first occurrence wins
        }
        std::vector<int64_t> result;
        result.reserve(end_names.size());
        for (const std::string& name : end_names) {
            const auto it = name.empty() ? pos.end() : pos.find(name);
            if (it == pos.end()) {
                // Any end cluster that is not a cluster name (NA, "-1", unmatched).
                set_message(diagnostics, "an end cluster is not the name of a cluster");
                return Status::reference_error;
            }
            result.push_back(it->second);
        }
        *indices = std::move(result);
        return Status::ok;
    } catch (...) {
        return Status::internal_error;
    }
}

std::vector<int64_t> match_start_clusters(const std::vector<std::string>& start_names,
                                          const std::vector<std::string>& cluster_names) {
    std::vector<int64_t> result;
    try {
        std::unordered_map<std::string, int64_t> pos;
        for (size_t j = 0; j < cluster_names.size(); ++j) {
            pos.emplace(cluster_names[j], static_cast<int64_t>(j));
        }
        result.reserve(start_names.size());
        for (const std::string& name : start_names) {
            const auto it = name.empty() ? pos.end() : pos.find(name);
            result.push_back(it == pos.end() ? -1 : it->second);
        }
    } catch (...) {
        result.assign(start_names.size(), -1);
    }
    return result;
}

}  // namespace tnx_traj::labels
