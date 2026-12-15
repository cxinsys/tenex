// Named undirected graphs of the Monocle 3 path. The vertex ids, edge order, tie order
// and distances of each function are fixed below; with them the graph outputs equal
// those of Monocle 3 1.4.27.
//
// Host only, reentrant, runs on the calling thread, never prints.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "../common/traj_common.h"

namespace tnx_traj::mgraph {

struct NamedGraph {                                  // undirected
    std::vector<std::string> vertex_names;          // vertex id = index
    std::vector<std::pair<int64_t,int64_t>> edges;  // zero-based, reference edge order, smaller id first
    std::vector<double> weights;                    // per edge (may be +inf); empty = unweighted
};

// Vertex ids follow the first appearance of each name in from[0], ..., from[rows-1],
// then to[0], ..., to[rows-1]. Edges keep the row order (duplicate rows give parallel
// edges) with their weights. weights may be empty (unweighted) or have one entry per row.
NamedGraph graph_from_edge_rows(const std::vector<std::string>& from,
                                const std::vector<std::string>& to,
                                const std::vector<double>& weights);

// Unweighted graph from an n x n adjacency matrix (mode "undirected", which takes the
// larger of a[i,j] and a[j,i]); edges in the "upper" catalog order (i < j, i outer,
// j inner). A positive integer entry c gives c parallel edges, any other non-zero entry
// one edge. The diagonal is ignored (Monocle's inputs have a zero diagonal).
// names: n names, or empty (then vertex_names stays empty).
NamedGraph graph_from_dense_adjacency(const double* a, int64_t n,
                                      const std::vector<std::string>& names);

// Distances (Dijkstra; breadth-first when the graph is unweighted). out is
// sources x vertices row-major; unreachable = +inf. Parallel edges: the smallest weight
// counts; +inf edges are never used. Negative or NaN weights -> invalid_argument.
Status distances(const NamedGraph& g, const std::vector<int64_t>& sources, double* out);

// Neighbors of v sorted by vertex id (a neighbor joined by several edges appears once
// per edge).
std::vector<int64_t> neighbors(const NamedGraph& g, int64_t v);

// Largest finite breadth-first eccentricity (edge count); weights ignored.
int64_t diameter_unweighted(const NamedGraph& g);

// Removes the given vertices; the remaining vertices and edges keep their relative order,
// names travel with the vertices. Ids out of range are ignored.
NamedGraph remove_vertices(const NamedGraph& g, const std::vector<int64_t>& ids);

// n x n edge counts (symmetric; a loop adds 1 to its diagonal entry).
std::vector<double> adjacency_matrix(const NamedGraph& g);

// Union by vertex name. Vertex ids follow the first appearance of each name in the
// vertex lists of the parts, part by part. Each distinct vertex pair is one edge
// (smaller id, larger id); edges are in decreasing lexicographic order of these pairs.
// The result is unweighted.
NamedGraph graph_union(const std::vector<NamedGraph>& parts);

// Connected components in increasing order of their smallest vertex id,
// vertices in increasing id. Edge order inside a component: if the component holds more
// than half of the vertices of g, its edges keep their order in g; otherwise they are
// sorted stably by larger local endpoint, then by smaller local endpoint. Weights travel
// with the edges.
std::vector<NamedGraph> decompose(const NamedGraph& g);

// ---- Further helpers ----

// Component index (in decompose order) of every vertex.
std::vector<int64_t> component_membership(const NamedGraph& g, int64_t* component_count);

}  // namespace tnx_traj::mgraph
