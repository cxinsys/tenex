// Vector form of the cluster scan of the Hartigan-Wong optimal-transfer step
// (hartigan_wong_kmeans.cpp). scan_clusters_avx2 tests the clusters l in [0, k),
// l != a and l != b, in increasing order exactly as the scan one cluster at a time
// does: a cluster replaces the candidate when its squared distance to the point is
// below cost / add[l], and then cost = distance * add[l]. ct holds the centers
// dimension-major (ct[j * k + l]). The AVX2 version is chosen at run time when the
// CPU has AVX2; kmeans_isa="scalar" or avx2 requests one (an unavailable request
// is an error). Every choice gives the same results.
#pragma once

#include <cstdint>

namespace tnx_traj::kmeans::scan {

using ScanFn = void (*)(const double* xi, int64_t d, const double* ct, const double* add, int64_t k,
                        int64_t a, int64_t b, int64_t* candidate, double* cost);

void scan_clusters_avx2(const double* xi, int64_t d, const double* ct, const double* add, int64_t k,
                        int64_t a, int64_t b, int64_t* candidate, double* cost);

// The AVX2 scan, or nullptr for the scan one cluster at a time (first call: detection
// and the request of the hook kmeans_isa; throws std::invalid_argument / std::runtime_error for
// an invalid or unavailable request).
ScanFn selected();

}  // namespace tnx_traj::kmeans::scan
