#include "spatial_tree.hpp"
#include "parallel.hpp"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace image_hdbscan::detail {
namespace {
class Builder {
public:
    Builder(const Image& image, const Options& options) : leaf_size_(options.leaf_size) {
        const int workers = worker_count(options.cpu_threads);
        int n = static_cast<int>(image.pixels.size());
        if (n < 2 || leaf_size_ < 4 || leaf_size_ > 256) {
            throw std::invalid_argument("Spatial tree requires >=2 points and leaf-size in 4..256");
        }
        tree_.dimensions = options.features == "rgbxy" ? 5 : 3;
        tree_.features.resize(n);
        tree_.original_indices.resize(n);
        std::iota(tree_.original_indices.begin(), tree_.original_indices.end(), 0);
        parallel_for(n, workers, 16384, [&](std::size_t i) {
            const auto& pixel = image.pixels[i];
            tree_.features[i] = Feature{{pixel.r / 255.0f, pixel.g / 255.0f, pixel.b / 255.0f,
                image.width <= 1 ? 0.0f : options.xy_weight * (static_cast<float>(pixel.x) / (image.width - 1)),
                image.height <= 1 ? 0.0f : options.xy_weight * (static_cast<float>(pixel.y) / (image.height - 1))}};
        });
        int leaves = 1;
        tree_.levels = 1;
        while ((n + leaves - 1) / leaves > leaf_size_) {
            leaves *= 2;
            ++tree_.levels;
        }
        tree_.nodes.resize(static_cast<std::size_t>(leaves) * 2 - 1);
        split(0, 0, n, workers);
        auto unsorted = std::move(tree_.features);
        tree_.features.resize(n);
        parallel_for(n, workers, 16384, [&](std::size_t i) { tree_.features[i] = unsorted[tree_.original_indices[i]]; });
    }

    SpatialTree take() { return std::move(tree_); }

private:
    void split(int id, int begin, int end, int workers) {
        auto& node = tree_.nodes[id];
        node.begin = begin;
        node.end = end;
        for (int c = 0; c < tree_.dimensions; ++c) {
            node.lower[c] = std::numeric_limits<float>::max();
            node.upper[c] = -std::numeric_limits<float>::max();
            for (int i = begin; i < end; ++i) {
                float value = tree_.features[tree_.original_indices[i]].value[c];
                node.lower[c] = std::min(node.lower[c], value);
                node.upper[c] = std::max(node.upper[c], value);
            }
        }
        if (end - begin <= leaf_size_) return;
        int axis = 0;
        for (int c = 1; c < tree_.dimensions; ++c) {
            if (node.upper[c] - node.lower[c] > node.upper[axis] - node.lower[axis]) axis = c;
        }
        int middle = begin + (end - begin) / 2;
        auto first = tree_.original_indices.begin();
        std::nth_element(first + begin, first + middle, first + end, [&](int a, int b) {
            float x = tree_.features[a].value[axis], y = tree_.features[b].value[axis];
            return x < y || (x == y && a < b);
        });
        node.left = id * 2 + 1;
        node.right = node.left + 1;
        if (workers > 1 && end - begin >= 32768) {
            int left_workers = workers / 2;
            auto left = std::async(std::launch::async, [&] { split(node.left, begin, middle, left_workers); });
            split(node.right, middle, end, workers - left_workers);
            left.get();
        } else {
            split(node.left, begin, middle, 1);
            split(node.right, middle, end, 1);
        }
    }

    int leaf_size_;
    SpatialTree tree_;
};
}

SpatialTree build_spatial_tree(const Image& image, const Options& options) {
    return Builder(image, options).take();
}

}
