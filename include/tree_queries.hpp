#pragma once

#include "radix_tree.hpp"

#if !defined(__CUDACC_RTC__)
#include <float.h>
#include <math.h>
#endif

#if defined(__CUDACC__)
#include <cuda/std/limits>
#else
#include <limits>
#endif

#if defined(__CUDACC__)
#define HDBSCAN_HD __host__ __device__
#else
#define HDBSCAN_HD
#endif

namespace image_hdbscan::detail {

#if defined(__CUDACC__)
using FloatLimits = cuda::std::numeric_limits<float>;
#else
using FloatLimits = std::numeric_limits<float>;
#endif
constexpr float max_cost = FloatLimits::max();

HDBSCAN_HD inline float point_distance_squared(const Feature& a, const Feature& b, int dimensions) {
    float sum = 0.0f;
    for (int c = 0; c < dimensions; ++c) {
        float difference = a.value[c] - b.value[c];
        sum += difference * difference;
    }
    return sum;
}

HDBSCAN_HD inline float box_distance_squared(const Feature& query, const SpatialNode& node, int dimensions) {
    float sum = 0.0f;
    for (int c = 0; c < dimensions; ++c) {
        float difference = fmaxf(fmaxf(node.lower[c] - query.value[c], query.value[c] - node.upper[c]), 0.0f);
        sum += difference * difference;
    }
    return sum;
}

HDBSCAN_HD inline bool outside_bound(float lower, float upper) {
    return lower > upper + (8.0f * FloatLimits::epsilon()) * upper + 8.0f * FloatLimits::min();
}

template<int Capacity>
HDBSCAN_HD float tree_core_distance(const Feature* features, const SpatialNode* nodes,
                                    int query_index, int dimensions, int k) {
    float nearest[Capacity];
    for (int i = 0; i < k; ++i) nearest[i] = max_cost;
    int stack[traversal_capacity], count = 1;
    stack[0] = 0;
    const Feature query = features[query_index];
    while (count) {
        const SpatialNode& node = nodes[stack[--count]];
        if (outside_bound(box_distance_squared(query, node, dimensions), nearest[k - 1])) continue;
        if (node.left < 0) {
            for (int j = node.begin; j < node.end; ++j) {
                if (j == query_index) continue;
                float distance = point_distance_squared(query, features[j], dimensions);
                if (distance >= nearest[k - 1]) continue;
                int position = k - 1;
                while (position > 0 && distance < nearest[position - 1]) {
                    nearest[position] = nearest[position - 1];
                    --position;
                }
                nearest[position] = distance;
            }
            if (nearest[k - 1] == 0.0f) break;
        } else {
            int near_child = node.left, far_child = node.right;
            if (box_distance_squared(query, nodes[near_child], dimensions) >
                box_distance_squared(query, nodes[far_child], dimensions)) {
                int temporary = near_child; near_child = far_child; far_child = temporary;
            }
            stack[count++] = far_child;
            stack[count++] = near_child;
        }
    }
    return sqrtf(nearest[k - 1]);
}

struct TreeCandidate {
    float distance = max_cost;
    int vertex = -1;
};

HDBSCAN_HD inline float spatial_cost(float distance_squared, float alpha, bool squared) {
    return squared ? distance_squared : sqrtf(distance_squared) / alpha;
}

HDBSCAN_HD inline float reachability_cost(const Feature& a, const Feature& b, float core_a,
                                          float core_b, int dimensions, float alpha, bool squared) {
    return fmaxf(fmaxf(core_a, core_b), spatial_cost(point_distance_squared(a, b, dimensions), alpha, squared));
}

HDBSCAN_HD inline TreeCandidate tree_outgoing_edge(
    const Feature* features, const SpatialNode* nodes, const float* core,
    const float* node_core_min, const int* components, const int* node_components,
    int query_index, int dimensions, float alpha, float upper = max_cost, int seed = -1, bool squared = false) {
    const Feature query = features[query_index];
    const int component = components[query_index];
    const float query_core = core[query_index];
    TreeCandidate best{upper, -1};
    if (seed >= 0 && components[seed] != component) {
        float distance = reachability_cost(query, features[seed], query_core, core[seed], dimensions, alpha, squared);
        if (distance <= upper) best = TreeCandidate{distance, seed};
    }
    int stack[traversal_capacity], count = 1;
    stack[0] = 0;
    while (count) {
        const int id = stack[--count];
        const SpatialNode& node = nodes[id];
        if (node_components[id] == component) continue;
        if (best.vertex >= 0 && best.distance == query_core && node.begin >= best.vertex) continue;
        float lower = fmaxf(fmaxf(query_core, node_core_min[id]),
                           spatial_cost(box_distance_squared(query, node, dimensions), alpha, squared));
        if (outside_bound(lower, best.distance)) continue;
        if (node.left < 0) {
            for (int j = node.begin; j < node.end; ++j) {
                if (components[j] == component || core[j] > best.distance) continue;
                float distance = reachability_cost(query, features[j], query_core, core[j], dimensions, alpha, squared);
                if (distance < best.distance ||
                    (distance == best.distance && (best.vertex < 0 || j < best.vertex))) {
                    best = TreeCandidate{distance, j};
                }
            }
        } else {
            int near_child = node.left, far_child = node.right;
            float left = fmaxf(node_core_min[near_child], spatial_cost(box_distance_squared(query, nodes[near_child], dimensions), alpha, squared));
            float right = fmaxf(node_core_min[far_child], spatial_cost(box_distance_squared(query, nodes[far_child], dimensions), alpha, squared));
            if (left > right) { int temporary = near_child; near_child = far_child; far_child = temporary; }
            stack[count++] = far_child;
            stack[count++] = near_child;
        }
    }
    return best;
}

}

#undef HDBSCAN_HD
