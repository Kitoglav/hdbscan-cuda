#pragma once

#include "mst_types.hpp"
#include "pixel_types.hpp"
#include "linkage_types.hpp"

#include <cstdint>
#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

namespace image_hdbscan {

struct Options {
    std::filesystem::path input;
    std::filesystem::path output_csv;
    std::filesystem::path output_png;
    std::string features = "rgbxy";
    std::string selection = "eom";
    std::string render = "mean";
    int min_cluster_size = 20;
    int min_samples = 10;
    int max_cluster_size = 0;
    int device = 0;
    int query_batch = 1024;
    int leaf_size = 32;
    int cpu_threads = 0;
    float xy_weight = 0.1f;
    float alpha = 1.0f;
    float epsilon = 0.0f;
    bool allow_single_cluster = false;
    bool timings = false;
    bool profile_stages = false;
};

struct PipelineTimings {
    double index_ms = 0, core_ms = 0, mst_ms = 0, linkage_ms = 0;
    int mst_rounds = 0;
};

struct CudaInfo {
    std::string name;
    int multiprocessors = 0, major = 0, minor = 0, driver = 0, runtime = 0;
    std::size_t memory_bytes = 0;
};

CudaInfo initialize_cuda(int device);

struct Image {
    int width = 0;
    int height = 0;
    std::vector<Pixel> pixels;
};

struct Clustering {
    std::vector<int> labels;
    std::vector<float> probabilities;
    int cluster_count = 0;
};

Image read_image(const std::filesystem::path& path);
void write_csv(const std::filesystem::path& path, const Image& image, const Clustering& result);
void write_png(const std::filesystem::path& path, const Image& image,
               const Clustering& result, const std::string& render);
std::vector<Edge> build_mst_cuda(const Image& image, const Options& options);
std::vector<detail::LinkageNode> build_linkage_cuda(const Image& image, const Options& options,
                                                  PipelineTimings* timings = nullptr);
Clustering extract_clusters(std::vector<Edge> mst, int point_count, const Options& options);
Clustering extract_clusters_from_linkage(std::vector<detail::LinkageNode> tree, int point_count, const Options& options);

}
