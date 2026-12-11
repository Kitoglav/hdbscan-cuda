#include "hdbscan.hpp"
#include "gpu_kernels.cuh"
#include "index_kernels.cuh"
#include "pandora.cuh"

#include <cub/device/device_radix_sort.cuh>

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace image_hdbscan {
namespace {
using namespace detail;
constexpr int threads = 256;

template<int Items>
void tree_core_batches(const detail::Feature* features, const detail::SpatialNode* nodes,
                        float* core, int n, int dimensions, int k, int blocks, cudaStream_t stream) {
    for (int first = 0; first < n; first += blocks * queries_per_block) {
        int count = std::min(blocks, (n - first + queries_per_block - 1) / queries_per_block);
        tree_core_kernel<Items><<<count, tree_threads, 0, stream>>>(features, nodes, core, n, dimensions, k, first);
        check(cudaGetLastError());
    }
}

template<bool Squared>
void candidate_batches(const detail::Feature* features, const detail::SpatialNode* nodes, const float* core,
    const float* node_core, const int* components, const int* node_components, int* neighbours,
    unsigned long long* keys, int n, int dimensions, float alpha, int blocks, cudaStream_t stream) {
    seed_component_bounds<Squared><<<(n + threads - 1) / threads, threads, 0, stream>>>(
        features, core, components, neighbours, keys, n, dimensions, alpha);
    check(cudaGetLastError());
    for (int first = 0; first < n; first += blocks * queries_per_block) {
        tree_candidate_kernel<Squared><<<std::min(blocks, (n - first + queries_per_block - 1) / queries_per_block), tree_threads, 0, stream>>>(
            features, nodes, core, node_core, components, node_components, neighbours, keys, n, dimensions, alpha, first);
        check(cudaGetLastError());
    }
}

using Clock = std::chrono::steady_clock;

double stage_end(Clock::time_point& start, cudaStream_t stream, PipelineTimings* timings) {
    if (!timings) return 0;
    check(cudaStreamSynchronize(stream));
    const auto end = Clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count();
    start = end;
    return ms;
}

void build_device_mst(const Image& image, const Options& options, DeviceBuffer<Edge>& mst, cudaStream_t stream,
                      PipelineTimings* timings = nullptr) {
    auto start = Clock::now();
    const int n = static_cast<int>(image.pixels.size());
    const int dimensions = options.features == "rgb" ? 3 : 5;
    const int leaves = (n + options.leaf_size - 1) / options.leaf_size;
    const int node_count = 2 * leaves - 1;
    const int blocks = std::min(options.query_batch, (n + queries_per_block - 1) / queries_per_block);
    const bool squared = options.alpha == 1.0f;
    DeviceBuffer<Feature> features(n);
    DeviceBuffer<SpatialNode> nodes(node_count);
    DeviceBuffer<int> indices(n), node_parents(node_count), arrivals(node_count);
    {
        DeviceBuffer<Pixel> pixels(n);
        DeviceBuffer<Feature> unordered(n);
        DeviceBuffer<unsigned long long> keys(n), sorted_keys(n), leaf_keys(leaves);
        DeviceBuffer<int> original(n);
        CudaWorkspace workspace;
        check(cudaMemcpyAsync(pixels.get(), image.pixels.data(), n * sizeof(Pixel), cudaMemcpyHostToDevice, stream));
        normalize_index<<<(n + threads - 1) / threads, threads, 0, stream>>>(pixels.get(), unordered.get(),
            keys.get(), original.get(), n, image.width, image.height, dimensions, options.xy_weight);
        check(cudaGetLastError());
        workspace.run([&](void* temp, std::size_t& bytes) {
            return cub::DeviceRadixSort::SortPairs(temp, bytes, keys.get(), sorted_keys.get(), original.get(),
                indices.get(), n, 0, 64, stream);
        });
        reorder_index<<<(n + threads - 1) / threads, threads, 0, stream>>>(unordered.get(), indices.get(),
            features.get(), sorted_keys.get(), leaf_keys.get(), n, options.leaf_size);
        check(cudaGetLastError());
        check(cudaMemsetAsync(node_parents.get(), 0xFF, node_count * sizeof(int), stream));
        check(cudaMemsetAsync(arrivals.get(), 0, node_count * sizeof(int), stream));
        index_topology<<<(leaves + threads - 1) / threads, threads, 0, stream>>>(leaf_keys.get(), nodes.get(),
            node_parents.get(), leaves, n, options.leaf_size);
        check(cudaGetLastError());
        index_boxes<<<(leaves + threads - 1) / threads, threads, 0, stream>>>(features.get(), nodes.get(),
            node_parents.get(), arrivals.get(), leaves, dimensions);
        check(cudaGetLastError());
    }
    const double index_ms = stage_end(start, stream, timings);
    if (timings) timings->index_ms = index_ms;
    DeviceBuffer<float> core(n), node_core(node_count);
    DeviceBuffer<int> parents(n), components(n), node_components(node_count), neighbours(n), edge_count(1);
    DeviceBuffer<unsigned long long> keys(n);
    int k = options.min_samples;
    if (k <= 32) tree_core_batches<2>(features.get(), nodes.get(), core.get(), n, dimensions, k, blocks, stream);
    else if (k <= 64) tree_core_batches<4>(features.get(), nodes.get(), core.get(), n, dimensions, k, blocks, stream);
    else if (k <= 128) tree_core_batches<8>(features.get(), nodes.get(), core.get(), n, dimensions, k, blocks, stream);
    else tree_core_batches<16>(features.get(), nodes.get(), core.get(), n, dimensions, k, blocks, stream);
    if (!squared) {
        core_to_distance<<<(n + threads - 1) / threads, threads, 0, stream>>>(core.get(), n);
        check(cudaGetLastError());
    }
    const double core_ms = stage_end(start, stream, timings);
    if (timings) timings->core_ms = core_ms;
    initialize_parents<<<(n + threads - 1) / threads, threads, 0, stream>>>(parents.get(), n);
    check(cudaGetLastError());
    check(cudaMemsetAsync(neighbours.get(), 0xFF, n * sizeof(int), stream));
    check(cudaMemsetAsync(edge_count.get(), 0, sizeof(int), stream));
    int completed = 0;
    for (int round = 0; completed < n - 1; ++round) {
        if (round >= 64) throw std::runtime_error("Tree Boruvka exceeded 64 rounds");
        snapshot_components<<<(n + threads - 1) / threads, threads, 0, stream>>>(parents.get(), components.get(), n);
        check(cudaGetLastError());
        check(cudaMemsetAsync(arrivals.get(), 0, node_count * sizeof(int), stream));
        bottom_up_metadata<<<(leaves + threads - 1) / threads, threads, 0, stream>>>(nodes.get(), node_parents.get(),
            core.get(), components.get(), node_core.get(), node_components.get(), arrivals.get(), leaves, round == 0);
        check(cudaGetLastError());
        check(cudaMemsetAsync(keys.get(), 0xFF, n * sizeof(unsigned long long), stream));
        if (squared) candidate_batches<true>(features.get(), nodes.get(), core.get(), node_core.get(), components.get(),
            node_components.get(), neighbours.get(), keys.get(), n, dimensions, options.alpha, blocks, stream);
        else candidate_batches<false>(features.get(), nodes.get(), core.get(), node_core.get(), components.get(),
            node_components.get(), neighbours.get(), keys.get(), n, dimensions, options.alpha, blocks, stream);
        merge_kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(
            parents.get(), components.get(), neighbours.get(), keys.get(), mst.get(), edge_count.get(), n, squared);
        check(cudaGetLastError());
        int next = 0;
        check(cudaMemcpyAsync(&next, edge_count.get(), sizeof(int), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        if (next <= completed) throw std::runtime_error("Tree MST did not progress");
        completed = next;
        if (timings) timings->mst_rounds = round + 1;
    }
    remap_mst<<<(n - 1 + threads - 1) / threads, threads, 0, stream>>>(mst.get(), indices.get(), n - 1);
    check(cudaGetLastError());
    const double mst_ms = stage_end(start, stream, timings);
    if (timings) timings->mst_ms = mst_ms;
}
}

std::vector<Edge> build_mst_cuda(const Image& image, const Options& options) {
    check(cudaSetDevice(options.device));
    Stream stream;
    DeviceBuffer<Edge> mst(image.pixels.size() - 1);
    build_device_mst(image, options, mst, stream.value);
    std::vector<Edge> result(image.pixels.size() - 1);
    check(cudaMemcpyAsync(result.data(), mst.get(), result.size() * sizeof(Edge), cudaMemcpyDeviceToHost, stream.value));
    check(cudaStreamSynchronize(stream.value));
    return result;
}

CudaInfo initialize_cuda(int device) {
    check(cudaSetDevice(device));
    check(cudaFree(nullptr));
    check(cudaDeviceSynchronize());
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, device));
    CudaInfo info;
    info.name = properties.name;
    info.multiprocessors = properties.multiProcessorCount;
    info.major = properties.major; info.minor = properties.minor;
    info.memory_bytes = properties.totalGlobalMem;
    check(cudaDriverGetVersion(&info.driver));
    check(cudaRuntimeGetVersion(&info.runtime));
    return info;
}

std::vector<detail::LinkageNode> build_linkage_cuda(const Image& image, const Options& options,
                                                  PipelineTimings* timings) {
    check(cudaSetDevice(options.device));
    Stream stream;
    DeviceBuffer<Edge> mst(image.pixels.size() - 1);
    build_device_mst(image, options, mst, stream.value, timings);
    auto start = Clock::now();
    auto result = pandora_cuda(mst, static_cast<int>(image.pixels.size()), stream.value);
    const double linkage_ms = stage_end(start, stream.value, timings);
    if (timings) timings->linkage_ms = linkage_ms;
    return result;
}
}
