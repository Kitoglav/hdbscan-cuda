#pragma once

#include "tree_queries.hpp"

#include <cuda/atomic>
#include <cub/warp/warp_merge_sort.cuh>
#include <cuda_runtime.h>

namespace image_hdbscan::detail {
constexpr unsigned int warp_mask = 0xFFFFFFFFu;

struct FloatLess {
    __device__ bool operator()(float a, float b) const { return a < b; }
};

template<int Items>
__device__ float kth(const float (&items)[Items], int k) {
    float value = max_cost;
    #pragma unroll
    for (int s = 0; s < Items; ++s) if (s == (k - 1) % Items) value = items[s];
    return __shfl_sync(warp_mask, value, (k - 1) / Items);
}

template<int Items>
__device__ float warp_core_cost(const Feature* features, const SpatialNode* nodes, int query_index,
                                int dimensions, int k, int* stack,
                                typename cub::WarpMergeSort<float, Items>::TempStorage& scratch) {
    using Sort = cub::WarpMergeSort<float, Items>;
    const int lane = threadIdx.x & 31;
    const Feature query = features[query_index];
    float items[Items];
    #pragma unroll
    for (int s = 0; s < Items; ++s) items[s] = max_cost;
    int count = 1;
    if (lane == 0) stack[0] = 0;
    float threshold = max_cost;
    while (count) {
        __syncwarp();
        --count;
        int id = __shfl_sync(warp_mask, lane == 0 ? stack[count] : 0, 0);
        const auto& node = nodes[id];
        float lower = lane == 0 ? box_distance_squared(query, node, dimensions) : 0.0f;
        lower = __shfl_sync(warp_mask, lower, 0);
        if (outside_bound(lower, threshold)) continue;
        if (node.left < 0) {
            for (int start = node.begin; start < node.end; start += 32) {
                #pragma unroll
                for (int s = 0; s < Items; ++s) {
                    int rank = lane * Items + s;
                    if (rank >= k) {
                        int j = start + rank - k;
                        items[s] = rank < k + 32 && j < node.end && j != query_index
                            ? point_distance_squared(query, features[j], dimensions) : max_cost;
                    }
                }
                __syncwarp();
                Sort(scratch).Sort(items, FloatLess{});
                __syncwarp();
                threshold = kth(items, k);
            }
            if (threshold == 0.0f) break;
        } else {
            if (lane == 0) {
                int near_child = node.left, far_child = node.right;
                if (box_distance_squared(query, nodes[near_child], dimensions) >
                    box_distance_squared(query, nodes[far_child], dimensions)) {
                    int temporary = near_child; near_child = far_child; far_child = temporary;
                }
                stack[count] = far_child;
                stack[count + 1] = near_child;
            }
            count += 2;
        }
    }
    return threshold;
}

__device__ TreeCandidate warp_minimum(TreeCandidate value) {
    const int lane = threadIdx.x & 31;
    for (int offset = 16; offset; offset /= 2) {
        float distance = __shfl_down_sync(warp_mask, value.distance, offset);
        int vertex = __shfl_down_sync(warp_mask, value.vertex, offset);
        if (lane + offset < 32 && vertex >= 0 && (value.vertex < 0 || distance < value.distance ||
            (distance == value.distance && vertex < value.vertex))) value = TreeCandidate{distance, vertex};
    }
    return TreeCandidate{__shfl_sync(warp_mask, value.distance, 0), __shfl_sync(warp_mask, value.vertex, 0)};
}

template<bool Squared>
__device__ TreeCandidate warp_outgoing_cost(const Feature* features, const SpatialNode* nodes,
    const float* core, const float* node_core, const int* components, const int* node_components,
    unsigned long long* keys, int query_index, int dimensions, float alpha, int seed, int* stack) {
    const int lane = threadIdx.x & 31;
    const int component = components[query_index];
    const Feature query = features[query_index];
    const float query_core = core[query_index];
    TreeCandidate best;
    if (seed >= 0 && components[seed] != component) {
        best = TreeCandidate{reachability_cost(query, features[seed], query_core, core[seed], dimensions, alpha, Squared), seed};
    }
    int count = 1;
    if (lane == 0) stack[0] = 0;
    while (count) {
        __syncwarp();
        auto key = lane == 0 ? cuda::atomic_ref<unsigned long long, cuda::thread_scope_device>(keys[component])
            .load(cuda::memory_order_relaxed) : 0ULL;
        unsigned int weight_bits = __shfl_sync(warp_mask, static_cast<unsigned int>(key >> 32), 0);
        unsigned int source = __shfl_sync(warp_mask, static_cast<unsigned int>(key), 0);
        float global_bound = weight_bits == 0xFFFFFFFFu ? max_cost : __uint_as_float(weight_bits);
        float bound = fminf(best.distance, global_bound);
        if (query_core > bound || (query_core == bound && static_cast<unsigned int>(query_index) >= source)) break;
        --count;
        int id = __shfl_sync(warp_mask, lane == 0 ? stack[count] : 0, 0);
        const auto& node = nodes[id];
        if (node_components[id] == component) continue;
        if (best.vertex >= 0 && best.distance == query_core && node.begin >= best.vertex) continue;
        float lower = lane == 0 ? fmaxf(fmaxf(query_core, node_core[id]),
            spatial_cost(box_distance_squared(query, node, dimensions), alpha, Squared)) : 0.0f;
        lower = __shfl_sync(warp_mask, lower, 0);
        if (outside_bound(lower, bound)) continue;
        if (node.left < 0) {
            for (int start = node.begin; start < node.end; start += 32) {
                int j = start + lane;
                TreeCandidate candidate;
                if (j < node.end && components[j] != component && core[j] <= bound) {
                    float cost = reachability_cost(query, features[j], query_core, core[j], dimensions, alpha, Squared);
                    if (cost <= bound) candidate = TreeCandidate{cost, j};
                }
                candidate = warp_minimum(candidate);
                if (candidate.vertex >= 0 && (best.vertex < 0 || candidate.distance < best.distance ||
                    (candidate.distance == best.distance && candidate.vertex < best.vertex))) best = candidate;
                bound = fminf(bound, best.distance);
            }
        } else {
            if (lane == 0) {
                int near_child = node.left, far_child = node.right;
                float a = fmaxf(node_core[near_child], spatial_cost(box_distance_squared(query, nodes[near_child], dimensions), alpha, Squared));
                float b = fmaxf(node_core[far_child], spatial_cost(box_distance_squared(query, nodes[far_child], dimensions), alpha, Squared));
                if (a > b) { int temporary = near_child; near_child = far_child; far_child = temporary; }
                stack[count] = far_child;
                stack[count + 1] = near_child;
            }
            count += 2;
        }
    }
    return best;
}

}
