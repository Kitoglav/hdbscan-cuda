#pragma once

#include "linkage_types.hpp"
#include "mst_types.hpp"
#include "pandora_types.hpp"

#include <cuda/atomic>
#include <cuda_runtime.h>

namespace image_hdbscan::detail {

__global__ void fill_integers(int* data, int count, int value) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) data[i] = value;
}

__global__ void mst_sort_keys(const Edge* edges, unsigned int* keys, int count, int field) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) keys[i] = field == 0 ? static_cast<unsigned int>(edges[i].v) :
        field == 1 ? static_cast<unsigned int>(edges[i].u) : __float_as_uint(edges[i].distance);
}

__global__ void initialize_pandora(const Edge* mst, RankedTreeEdge* current, int* mapped_u, int* mapped_v,
    int* chains, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    current[i] = {mst[i].u, mst[i].v, i};
    mapped_u[i] = mst[i].u; mapped_v[i] = mst[i].v; chains[i] = -1;
}

__global__ void incident_edges(const RankedTreeEdge* edges, int* incident, int count, bool global_rank) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    auto edge = edges[i];
    int rank = global_rank ? edge.rank : i;
    atomicMin(incident + edge.u, rank); atomicMin(incident + edge.v, rank);
}

__global__ void alpha_flags(const RankedTreeEdge* edges, const int* incident, int* flags, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) flags[i] = alpha_edge(i, incident[edges[i].u], incident[edges[i].v]);
}

__global__ void contraction_pointers(const RankedTreeEdge* edges, const int* incident, int* pointers,
    int* dendrogram_parents, int vertices, int n, bool first) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= vertices) return;
    auto edge = edges[incident[v]];
    int neighbour = edge.u == v ? edge.v : edge.u;
    pointers[v] = incident[v] == incident[neighbour] && v < neighbour ? v : neighbour;
    if (first) dendrogram_parents[v] = n + edge.rank;
}

__global__ void jump_pointers(const int* input, int* output, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] = input[input[i]];
}

__global__ void root_flags(const int* roots, int* flags, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) flags[i] = roots[i] == i;
}

__global__ void contraction_counts(const int* roots, const int* offsets, int vertices, int* counts) {
    if (threadIdx.x == 0) counts[1] = offsets[vertices - 1] + (roots[vertices - 1] == vertices - 1);
}

__global__ void compact_vertex_map(const int* roots, const int* offsets, int* map, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) map[i] = offsets[roots[i]];
}

__global__ void remap_contracted_edges(RankedTreeEdge* edges, const int* map, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) { edges[i].u = map[edges[i].u]; edges[i].v = map[edges[i].v]; }
}

__global__ void chain_anchors(const int* incident, int* anchors, int base, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) anchors[base + i] = incident[i] == absent_rank ? -1 : incident[i];
}

__global__ void assign_leaf_chains(int* mapped_u, int* mapped_v, int* chains, const int* map,
    const int* incident, int base, int count) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= count || chains[e] >= 0) return;
    int u = map[mapped_u[e]], v = map[mapped_v[e]];
    mapped_u[e] = u; mapped_v[e] = v;
    if (u == v && leaf_chain(e, incident[u])) chains[e] = base + u;
}

__global__ void make_chain_keys(const int* chains, unsigned long long* keys, int* invalid, int count) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= count) return;
    if (chains[e] < 0) atomicExch(invalid, 1);
    keys[e] = chain_key(chains[e], e);
}

__global__ void stitch_chains(const unsigned long long* keys, const int* anchors, int* parents, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n - 1) return;
    int e = static_cast<int>(static_cast<unsigned int>(keys[i]));
    int chain = static_cast<int>(keys[i] >> 32);
    int parent = i + 1 < n - 1 && static_cast<int>(keys[i + 1] >> 32) == chain ?
        static_cast<int>(static_cast<unsigned int>(keys[i + 1])) : anchors[chain];
    parents[n + e] = parent < 0 ? -1 : n + parent;
}

__global__ void initialize_linkage(const Edge* mst, LinkageNode* tree, int count, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    LinkageNode node;
    if (i >= n) { node.left = absent_rank; node.right = -1; node.size = 0; node.distance = mst[i - n].distance; }
    tree[i] = node;
}

__global__ void attach_linkage(const int* parents, LinkageNode* tree, int* child_count, int* invalid, int count, int n) {
    int child = blockIdx.x * blockDim.x + threadIdx.x;
    if (child >= count) return;
    int parent = parents[child];
    if (parent < 0) { if (child != count - 1) atomicExch(invalid, 1); return; }
    if (parent < n || parent <= child || parent >= count) { atomicExch(invalid, 1); return; }
    atomicMin(&tree[parent].left, child); atomicMax(&tree[parent].right, child);
    atomicAdd(child_count + parent - n, 1);
}

__global__ void check_linkage_children(const int* children, int* invalid, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && children[i] != 2) atomicExch(invalid, 1);
}

__global__ void linkage_sizes(LinkageNode* tree, const int* parents, int* arrivals, int n) {
    int leaf = blockIdx.x * blockDim.x + threadIdx.x;
    if (leaf >= n) return;
    for (int parent = parents[leaf]; parent >= 0; parent = parents[parent]) {
        auto arrival = cuda::atomic_ref<int, cuda::thread_scope_device>(arrivals[parent - n]);
        if (arrival.fetch_add(1, cuda::memory_order_acq_rel) == 0) break;
        auto& node = tree[parent];
        node.size = tree[node.left].size + tree[node.right].size;
    }
}

}
