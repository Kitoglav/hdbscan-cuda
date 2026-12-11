#include "linkage.hpp"
#include "parallel.hpp"

#include <cmath>
#include <numeric>
#include <stdexcept>

namespace image_hdbscan::detail {
namespace {
constexpr int grain = 32768;
struct Vertex { int node; int size; };
struct RankedEdge { int u; int v; int rank; };
struct Job { const Vertex* vertices; int vertex_count; const RankedEdge* edges; int edge_count; };

int find(int* parents, int point) {
    int root = point;
    while (parents[root] != root) root = parents[root];
    while (point != root) { int next = parents[point]; parents[point] = root; point = next; }
    return root;
}

void serial(Job job, std::vector<LinkageNode>& tree, const std::vector<Edge>& mst, int n) {
    int small[3 * 64];
    std::vector<int> large;
    if (job.vertex_count > 64) large.resize(static_cast<std::size_t>(job.vertex_count) * 3);
    int* parents = large.empty() ? small : large.data();
    int* nodes = parents + job.vertex_count;
    int* sizes = nodes + job.vertex_count;
    for (int i = 0; i < job.vertex_count; ++i) {
        parents[i] = i; nodes[i] = job.vertices[i].node; sizes[i] = job.vertices[i].size;
    }
    for (int i = 0; i < job.edge_count; ++i) {
        const auto edge = job.edges[i];
        int a = find(parents, edge.u), b = find(parents, edge.v);
        if (a == b) throw std::runtime_error("MST contains a cycle");
        int id = n + edge.rank;
        tree[id] = LinkageNode{nodes[a], nodes[b], sizes[a] + sizes[b], mst[edge.rank].distance};
        if (sizes[a] < sizes[b]) std::swap(a, b);
        parents[b] = a; sizes[a] = tree[id].size; nodes[a] = id;
    }
}

struct Partition {
    std::vector<Vertex> low_vertices, high_vertices;
    std::vector<RankedEdge> low_edges, high_edges;
    std::vector<Job> low_jobs;
};

Partition partition(Job job, int n) {
    int middle = job.edge_count / 2, count = job.vertex_count;
    std::vector<int> parents(count), sizes(count, 1), component(count, -1);
    std::iota(parents.begin(), parents.end(), 0);
    for (int i = 0; i < middle; ++i) {
        int a = find(parents.data(), job.edges[i].u), b = find(parents.data(), job.edges[i].v);
        if (a == b) throw std::runtime_error("MST contains a cycle");
        if (sizes[a] < sizes[b]) std::swap(a, b);
        parents[b] = a; sizes[a] += sizes[b];
    }
    int components = 0;
    for (int i = 0; i < count; ++i) {
        int root = find(parents.data(), i);
        if (component[root] < 0) component[root] = components++;
    }
    std::vector<int> ids(count), vertex_offsets(components + 1, 0), edge_offsets(components + 1, 0);
    for (int i = 0; i < count; ++i) { ids[i] = component[find(parents.data(), i)]; ++vertex_offsets[ids[i] + 1]; }
    for (int i = 0; i < middle; ++i) ++edge_offsets[ids[job.edges[i].u] + 1];
    std::partial_sum(vertex_offsets.begin(), vertex_offsets.end(), vertex_offsets.begin());
    std::partial_sum(edge_offsets.begin(), edge_offsets.end(), edge_offsets.begin());
    auto vertex_cursor = vertex_offsets, edge_cursor = edge_offsets;
    std::vector<int> local(count);
    Partition result;
    result.low_vertices.resize(count);
    result.low_edges.resize(middle);
    result.high_vertices.resize(components, Vertex{-1, 0});
    for (int i = 0; i < count; ++i) {
        int c = ids[i], position = vertex_cursor[c]++;
        local[i] = position - vertex_offsets[c];
        result.low_vertices[position] = job.vertices[i];
        result.high_vertices[c].node = job.vertices[i].node;
        result.high_vertices[c].size += job.vertices[i].size;
    }
    for (int i = 0; i < middle; ++i) {
        auto edge = job.edges[i];
        int c = ids[edge.u];
        result.low_edges[edge_cursor[c]++] = RankedEdge{local[edge.u], local[edge.v], edge.rank};
        result.high_vertices[c].node = n + edge.rank;
    }
    for (int c = 0; c < components; ++c) {
        int edges = edge_offsets[c + 1] - edge_offsets[c];
        if (edges) result.low_jobs.push_back(Job{result.low_vertices.data() + vertex_offsets[c],
            vertex_offsets[c + 1] - vertex_offsets[c], result.low_edges.data() + edge_offsets[c], edges});
    }
    result.high_edges.reserve(job.edge_count - middle);
    for (int i = middle; i < job.edge_count; ++i) {
        const auto edge = job.edges[i];
        if (ids[edge.u] == ids[edge.v]) throw std::runtime_error("MST contains a cycle");
        result.high_edges.push_back(RankedEdge{ids[edge.u], ids[edge.v], edge.rank});
    }
    return result;
}

void build(Job job, int workers, std::vector<LinkageNode>& tree, const std::vector<Edge>& mst, int n);

void build_jobs(const Job* jobs, int count, int workers,
                std::vector<LinkageNode>& tree, const std::vector<Edge>& mst, int n) {
    if (!count) return;
    if (count == 1) { build(jobs[0], workers, tree, mst, n); return; }
    if (workers <= 1) { for (int i = 0; i < count; ++i) build(jobs[i], 1, tree, mst, n); return; }
    std::size_t work = 0;
    for (int i = 0; i < count; ++i) work += jobs[i].edge_count;
    std::size_t prefix = 0;
    int middle = 0;
    do { prefix += jobs[middle++].edge_count; } while (middle < count - 1 && prefix < work / 2);
    int left_workers = workers / 2;
    auto left = std::async(std::launch::async, [&] { build_jobs(jobs, middle, left_workers, tree, mst, n); });
    build_jobs(jobs + middle, count - middle, workers - left_workers, tree, mst, n);
    left.get();
}

void build(Job job, int workers, std::vector<LinkageNode>& tree, const std::vector<Edge>& mst, int n) {
    if (workers <= 1 || job.edge_count < grain) { serial(job, tree, mst, n); return; }
    auto split = partition(job, n);
    Job high{split.high_vertices.data(), static_cast<int>(split.high_vertices.size()),
             split.high_edges.data(), static_cast<int>(split.high_edges.size())};
    int high_workers = workers / 2;
    auto high_task = std::async(std::launch::async, [&] { build(high, high_workers, tree, mst, n); });
    build_jobs(split.low_jobs.data(), static_cast<int>(split.low_jobs.size()), workers - high_workers, tree, mst, n);
    high_task.get();
}
}

std::vector<LinkageNode> build_linkage(std::vector<Edge>& mst, int n, int workers) {
    if (n < 2 || mst.size() != static_cast<std::size_t>(n - 1)) throw std::invalid_argument("MST must contain N-1 edges");
    parallel_for(mst.size(), workers, 16384, [&](std::size_t i) {
        const auto& edge = mst[i];
        if (edge.u < 0 || edge.u >= n || edge.v < 0 || edge.v >= n ||
            !std::isfinite(edge.distance) || edge.distance < 0) throw std::runtime_error("Invalid MST edge");
    });
    parallel_sort(mst.begin(), mst.end(), workers, [](const Edge& a, const Edge& b) {
        if (a.distance != b.distance) return a.distance < b.distance;
        if (a.u != b.u) return a.u < b.u;
        return a.v < b.v;
    });
    std::vector<LinkageNode> tree(static_cast<std::size_t>(n) * 2 - 1);
    std::vector<Vertex> vertices(n);
    std::vector<RankedEdge> edges(n - 1);
    parallel_for(n, workers, 16384, [&](std::size_t i) { vertices[i] = Vertex{static_cast<int>(i), 1}; });
    parallel_for(edges.size(), workers, 16384, [&](std::size_t i) { edges[i] = RankedEdge{mst[i].u, mst[i].v, static_cast<int>(i)}; });
    build(Job{vertices.data(), n, edges.data(), n - 1}, workers, tree, mst, n);
    return tree;
}

}
