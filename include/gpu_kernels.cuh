#pragma once

#include "mst_types.hpp"
#include "radix_tree.hpp"
#include "warp_queries.cuh"

namespace image_hdbscan::detail {
constexpr int tree_threads = 128;
constexpr int queries_per_block = tree_threads / 32;

__device__ inline int root(int* parents, int vertex) {
    for (;;) {
        int next = cuda::atomic_ref<int, cuda::thread_scope_device>(parents[vertex]).load(cuda::memory_order_relaxed);
        if (next == vertex) return vertex;
        vertex = next;
    }
}

__global__ void initialize_parents(int* parents, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) parents[i] = i;
}

__global__ void snapshot_components(int* parents, int* components, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int component = root(parents, i);
        components[i] = component;
        cuda::atomic_ref<int, cuda::thread_scope_device>(parents[i]).store(component, cuda::memory_order_relaxed);
    }
}

__global__ void merge_kernel(int* parents, const int* components, const int* neighbours,
    const unsigned long long* keys, Edge* mst, int* edge_count, int n, bool squared) {
    int component = blockIdx.x * blockDim.x + threadIdx.x;
    if (component >= n || components[component] != component) return;
    unsigned long long key = keys[component];
    if (key == ~0ULL) return;
    int u = static_cast<int>(static_cast<unsigned int>(key));
    int v = neighbours[u];
    for (;;) {
        int a = root(parents, u);
        int b = root(parents, v);
        if (a == b) return;
        if (a < b) { int temporary = a; a = b; b = temporary; }
        auto parent = cuda::atomic_ref<int, cuda::thread_scope_device>(parents[a]);
        int expected = a;
        if (parent.compare_exchange_strong(expected, b, cuda::memory_order_relaxed)) {
            int position = atomicAdd(edge_count, 1);
            float cost = __uint_as_float(static_cast<unsigned int>(key >> 32));
            mst[position] = Edge{u < v ? u : v, u < v ? v : u, squared ? sqrtf(cost) : cost};
            return;
        }
    }
}

template<int Items>
__global__ void tree_core_kernel(const Feature* features, const SpatialNode* nodes,
    float* core, int n, int dimensions, int k, int first) {
    using Sort = cub::WarpMergeSort<float, Items>;
    __shared__ typename Sort::TempStorage scratch[queries_per_block];
    __shared__ int stacks[queries_per_block][traversal_capacity];
    int warp = threadIdx.x / 32;
    int i = first + blockIdx.x * queries_per_block + warp;
    if (i >= n) return;
    float cost = warp_core_cost<Items>(features, nodes, i, dimensions, k, stacks[warp], scratch[warp]);
    if ((threadIdx.x & 31) == 0) core[i] = cost;
}

__global__ void core_to_distance(float* core, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) core[i] = sqrtf(core[i]);
}

template<bool Squared>
__global__ void seed_component_bounds(const Feature* features, const float* core, const int* components,
    int* neighbours, unsigned long long* keys, int n, int dimensions, float alpha) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    TreeCandidate best;
    int candidates[3] = {neighbours[i], i - 1, i + 1};
    for (int j : candidates) if (j >= 0 && j < n && components[i] != components[j]) {
        float cost = reachability_cost(features[i], features[j], core[i], core[j], dimensions, alpha, Squared);
        if (cost < best.distance || (cost == best.distance && (best.vertex < 0 || j < best.vertex))) best = {cost, j};
    }
    neighbours[i] = best.vertex;
    if (best.vertex >= 0) {
        auto key = (static_cast<unsigned long long>(__float_as_uint(best.distance)) << 32) | static_cast<unsigned int>(i);
        atomicMin(keys + components[i], key);
    }
}

template<bool Squared>
__global__ void tree_candidate_kernel(const Feature* features, const SpatialNode* nodes, const float* core,
    const float* node_core, const int* components, const int* node_components, int* neighbours,
    unsigned long long* keys, int n, int dimensions, float alpha, int first) {
    __shared__ int stacks[queries_per_block][traversal_capacity];
    int warp = threadIdx.x / 32;
    int i = first + blockIdx.x * queries_per_block + warp;
    if (i >= n) return;
    auto best = warp_outgoing_cost<Squared>(features, nodes, core, node_core, components,
        node_components, keys, i, dimensions, alpha, neighbours[i], stacks[warp]);
    if ((threadIdx.x & 31) == 0 && best.vertex >= 0) {
        neighbours[i] = best.vertex;
        auto candidate = (static_cast<unsigned long long>(__float_as_uint(best.distance)) << 32) | static_cast<unsigned int>(i);
        atomicMin(keys + components[i], candidate);
    }
}

}
