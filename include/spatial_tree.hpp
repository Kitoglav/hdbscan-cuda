#pragma once

#include "hdbscan.hpp"
#include "spatial_types.hpp"

namespace image_hdbscan::detail {

struct SpatialTree {
    int dimensions = 0;
    int levels = 0;
    std::vector<Feature> features;
    std::vector<int> original_indices;
    std::vector<SpatialNode> nodes;
};

SpatialTree build_spatial_tree(const Image& image, const Options& options);

}
