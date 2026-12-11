#pragma once

#include "radix_tree.hpp"
#include "pixel_types.hpp"
#include "mst_types.hpp"
#include "tree_queries.hpp"

#include <cuda/atomic>
#include <cuda_runtime.h>

namespace image_hdbscan::detail {

__global__ void remap_mst(Edge* mst, const int* indices, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int a = indices[mst[i].u], b = indices[mst[i].v];
    mst[i].u = a < b ? a : b;
    mst[i].v = a > b ? a : b;
}

__global__ void normalize_index(const Pixel* pixels, Feature* features, unsigned long long* keys,
    int* indices, int n, int width, int height, int dimensions, float xy_weight) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const auto pixel = pixels[i];
    Feature point{{pixel.r / 255.0f, pixel.g / 255.0f, pixel.b / 255.0f,
        width <= 1 ? 0.0f : xy_weight * (float(pixel.x) / (width - 1)),
        height <= 1 ? 0.0f : xy_weight * (float(pixel.y) / (height - 1))}};
    features[i] = point;
    keys[i] = morton_key(point, dimensions, dimensions == 5 && xy_weight > 1.0f ? xy_weight : 1.0f);
    indices[i] = i;
}

__global__ void reorder_index(const Feature* input, const int* indices, Feature* output,
    const unsigned long long* sorted_keys, unsigned long long* leaf_keys, int n, int leaf_size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    output[i] = input[indices[i]];
    if (i % leaf_size == 0) leaf_keys[i / leaf_size] = sorted_keys[i];
}

__global__ void index_topology(const unsigned long long* leaf_keys, SpatialNode* nodes, int* parents,
    int leaves, int n, int leaf_size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= leaves) return;
    int id = leaves - 1 + i;
    SpatialNode leaf;
    leaf.begin = i * leaf_size;
    leaf.end = leaf.begin + leaf_size < n ? leaf.begin + leaf_size : n;
    nodes[id] = leaf;
    if (i == leaves - 1) return;
    auto branch = radix_branch(leaf_keys, leaves, i);
    SpatialNode node;
    node.begin = branch.first * leaf_size;
    node.end = (branch.last + 1) * leaf_size < n ? (branch.last + 1) * leaf_size : n;
    node.left = branch.left; node.right = branch.right;
    nodes[i] = node;
    parents[branch.left] = i; parents[branch.right] = i;
}

__global__ void index_boxes(const Feature* features, SpatialNode* nodes, const int* parents,
    int* arrivals, int leaves, int dimensions) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= leaves) return;
    int id = leaves - 1 + i;
    auto& leaf = nodes[id];
    for (int c = 0; c < dimensions; ++c) {
        float lower = max_cost, upper = -max_cost;
        for (int j = leaf.begin; j < leaf.end; ++j) {
            lower = fminf(lower, features[j].value[c]); upper = fmaxf(upper, features[j].value[c]);
        }
        leaf.lower[c] = lower; leaf.upper[c] = upper;
    }
    for (int parent = parents[id]; parent >= 0; parent = parents[parent]) {
        auto arrival = cuda::atomic_ref<int, cuda::thread_scope_device>(arrivals[parent]);
        if (arrival.fetch_add(1, cuda::memory_order_acq_rel) == 0) break;
        auto& node = nodes[parent];
        for (int c = 0; c < dimensions; ++c) {
            node.lower[c] = fminf(nodes[node.left].lower[c], nodes[node.right].lower[c]);
            node.upper[c] = fmaxf(nodes[node.left].upper[c], nodes[node.right].upper[c]);
        }
    }
}

__global__ void bottom_up_metadata(const SpatialNode* nodes, const int* parents, const float* core,
    const int* components, float* node_core, int* node_components, int* arrivals, int leaves, bool initialize_core) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= leaves) return;
    int id = leaves - 1 + i;
    const auto& leaf = nodes[id];
    float minimum = max_cost;
    int component = components[leaf.begin];
    for (int j = leaf.begin; j < leaf.end; ++j) {
        if (initialize_core) minimum = fminf(minimum, core[j]);
        if (components[j] != component) component = -1;
    }
    if (initialize_core) node_core[id] = minimum;
    node_components[id] = component;
    for (int parent = parents[id]; parent >= 0; parent = parents[parent]) {
        auto arrival = cuda::atomic_ref<int, cuda::thread_scope_device>(arrivals[parent]);
        if (arrival.fetch_add(1, cuda::memory_order_acq_rel) == 0) break;
        const auto& node = nodes[parent];
        if (initialize_core) node_core[parent] = fminf(node_core[node.left], node_core[node.right]);
        int a = node_components[node.left], b = node_components[node.right];
        node_components[parent] = a >= 0 && a == b ? a : -1;
    }
}

}
