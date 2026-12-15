// Input scope of the exact Monocle 3 path; see monocle3_scope.h.

#include "monocle3_scope.h"

#include <algorithm>
#include <cmath>
#include <map>

namespace tnx_traj::mgraph {
namespace {

Status reject(Status status, Diagnostics* diagnostics, std::string message) {
    if (diagnostics) diagnostics->message = std::move(message);
    return status;
}

std::string cells_text(int64_t n) {
    return std::to_string(n) + (n == 1 ? " cell" : " cells");
}

}  // namespace

Status check_scope(const ScopeInput& in, Diagnostics* diagnostics) {
    try {
        if (in.embedding == nullptr || in.clusters == nullptr || in.partitions == nullptr)
            return reject(Status::invalid_argument, diagnostics,
                          "the embedding, clusters and partitions are required");
        if (in.cells < 1)
            return reject(Status::invalid_argument, diagnostics,
                          "the embedding must contain at least one cell");
        if (static_cast<int64_t>(in.clusters->size()) != in.cells ||
            static_cast<int64_t>(in.partitions->size()) != in.cells)
            return reject(Status::invalid_argument, diagnostics,
                          "clusters and partitions must contain one label per cell");
        for (int64_t i = 0; i < 2 * in.cells; ++i)
            if (!std::isfinite(in.embedding[i]))
                return reject(Status::unsupported, diagnostics,
                              "the embedding contains a non-finite coordinate");
        if (in.ncenter < 0)
            return reject(Status::invalid_argument, diagnostics, "ncenter must be >= 0");
        if (in.maxiter < 1)
            return reject(Status::invalid_argument, diagnostics, "maxiter must be >= 1");
        if (in.cell_names) {
            const std::vector<std::string>& names = *in.cell_names;
            if (static_cast<int64_t>(names.size()) != in.cells)
                return reject(Status::invalid_argument, diagnostics,
                              "cell_names must contain one name per cell");
            std::vector<std::string> sorted_names(names);
            std::sort(sorted_names.begin(), sorted_names.end());
            if (std::adjacent_find(sorted_names.begin(), sorted_names.end()) != sorted_names.end())
                return reject(Status::unsupported, diagnostics, "cell names must be distinct");
            for (const auto& name : names)
                if (name.empty() || name.find('\n') != std::string::npos)
                    return reject(Status::unsupported, diagnostics,
                                  "cell names must be non-empty and contain no newline");
        }
        const std::vector<int32_t>& clusters = *in.clusters;
        const std::vector<int32_t>& partitions = *in.partitions;
        for (int64_t i = 0; i < in.cells; ++i)
            if (clusters[i] < 1 || partitions[i] < 1)
                return reject(Status::invalid_argument, diagnostics,
                              "clusters and partitions must be one-based integer codes (1 to 2**31 - 1)");
        // Cells of each partition learned by learn_graph, in increasing label order.
        std::map<int32_t, int64_t> sizes;
        if (in.use_partition) {
            for (int64_t i = 0; i < in.cells; ++i) ++sizes[partitions[i]];
        } else {
            sizes[1] = in.cells;
        }
        if (in.close_loop && !in.louvain_available && sizes.size() > 1)
            return reject(Status::unsupported, diagnostics,
                          "several partitions with close_loop=True need the Louvain draws of "
                          "connect_tips, which this build does not include");
        if (in.ncenter == 1)
            return reject(Status::unsupported, diagnostics,
                          "ncenter = 1 gives fewer than two principal points. Use ncenter >= 2");
        int64_t small = 0;
        int32_t first_label = 0;
        int64_t first_size = 0;
        for (const auto& [label, size] : sizes) {
            if (size >= kMinimumPartitionCells) continue;
            if (small++ == 0) { first_label = label; first_size = size; }
        }
        if (small > 0) {
            const std::string minimum = std::to_string(kMinimumPartitionCells);
            if (!in.use_partition)
                return reject(Status::unsupported, diagnostics,
                              "the embedding contains " + cells_text(first_size) +
                              ", and learn_graph needs at least " + minimum + " cells");
            std::string message = "partition " + std::to_string(first_label) + " contains " +
                                  cells_text(first_size);
            if (small > 1)
                message += " (" + std::to_string(small) + " of " + std::to_string(sizes.size()) +
                           " partitions have fewer than " + minimum + " cells)";
            message += ", and learn_graph needs at least " + minimum +
                       " cells in each partition (merge or remove the small partitions, or "
                       "use use_partition=False)";
            return reject(Status::unsupported, diagnostics, std::move(message));
        }
        return Status::ok;
    } catch (...) {
        return Status::internal_error;
    }
}

}  // namespace tnx_traj::mgraph
