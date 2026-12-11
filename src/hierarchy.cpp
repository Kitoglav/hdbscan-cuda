#include "hdbscan.hpp"
#include "linkage.hpp"
#include "parallel.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace image_hdbscan {
namespace {
struct Cluster {
    int parent = -1;
    int size = 0;
    double birth = 0;
    double death = 0;
    long double stability = 0;
    std::vector<int> children;
};

double lambda(double distance) {
    return distance == 0 ? std::numeric_limits<double>::infinity() : 1.0 / distance;
}

long double persistence(double exit, double birth, int size) {
    if (exit == birth) return 0;
    return (static_cast<long double>(exit) - birth) * size;
}
}

Clustering extract_clusters(std::vector<Edge> mst, int n, const Options& options) {
    const int workers = detail::worker_count(options.cpu_threads);
    auto tree = detail::build_linkage(mst, n, workers);
    std::vector<Edge>().swap(mst);
    return extract_clusters_from_linkage(std::move(tree), n, options);
}

Clustering extract_clusters_from_linkage(std::vector<detail::LinkageNode> tree, int n, const Options& options) {
    const int workers = detail::worker_count(options.cpu_threads);
    if (n < 2 || tree.size() != static_cast<std::size_t>(2 * n - 1) || tree.back().size != n)
        throw std::invalid_argument("Invalid linkage dimensions");

    std::vector<Cluster> clusters(1);
    clusters[0].size = n;
    std::vector<int> owner(n, -1);
    std::vector<double> point_exit(n, 0);
    struct Emission { int node; int cluster; double exit; };
    std::vector<Emission> emissions;
    std::vector<std::pair<int, int>> pending{{2 * n - 2, 0}};
    auto emit_points = [&](int subtree, int cluster, double exit) {
        emissions.push_back(Emission{subtree, cluster, exit});
        clusters[cluster].stability += persistence(exit, clusters[cluster].birth, tree[subtree].size);
        clusters[cluster].death = std::max(clusters[cluster].death, exit);
    };

    while (!pending.empty()) {
        auto [node, cluster] = pending.back(); pending.pop_back();
        if (node < n) { emit_points(node, cluster, std::numeric_limits<double>::infinity()); continue; }
        int left = tree[node].left, right = tree[node].right;
        double exit = lambda(tree[node].distance);
        bool left_large = tree[left].size >= options.min_cluster_size;
        bool right_large = tree[right].size >= options.min_cluster_size;
        if (left_large && right_large) {
            clusters[cluster].stability += persistence(exit, clusters[cluster].birth, tree[node].size);
            clusters[cluster].death = std::max(clusters[cluster].death, exit);
            for (int child : {left, right}) {
                int id = static_cast<int>(clusters.size());
                clusters.push_back(Cluster{cluster, tree[child].size, exit, 0, 0, {}});
                clusters[cluster].children.push_back(id);
                pending.emplace_back(child, id);
            }
        } else {
            if (left_large) pending.emplace_back(left, cluster); else emit_points(left, cluster, exit);
            if (right_large) pending.emplace_back(right, cluster); else emit_points(right, cluster, exit);
        }
    }

    for (std::size_t i = 0; i < emissions.size(); ++i) {
        while (tree[emissions[i].node].size > 8192) {
            auto emission = emissions[i];
            emissions[i].node = tree[emission.node].left;
            emissions.push_back(Emission{tree[emission.node].right, emission.cluster, emission.exit});
        }
    }
    detail::parallel_for(emissions.size(), workers, 128, [&](std::size_t i) {
        const auto emission = emissions[i];
        if (emission.node < n) {
            owner[emission.node] = emission.cluster;
            point_exit[emission.node] = emission.exit;
            return;
        }
        std::vector<int> stack{emission.node};
        while (!stack.empty()) {
            int node = stack.back(); stack.pop_back();
            if (node < n) { owner[node] = emission.cluster; point_exit[node] = emission.exit; }
            else { stack.push_back(tree[node].left); stack.push_back(tree[node].right); }
        }
    });

    std::vector<long double> score(clusters.size(), 0);
    std::vector<bool> chosen(clusters.size(), false);
    for (int i = static_cast<int>(clusters.size()) - 1; i >= 0; --i) {
        long double children_score = 0;
        for (int child : clusters[i].children) children_score += score[child];
        bool eligible = (i != 0 || options.allow_single_cluster);
        if (options.selection == "leaf") {
            chosen[i] = i != 0 && clusters[i].children.empty();
        } else {
            int selection_size = clusters[i].size;
            if (i == 0) {
                selection_size = 0;
                for (int child : clusters[i].children) selection_size += clusters[child].size;
            }
            eligible = eligible && (!options.max_cluster_size || selection_size <= options.max_cluster_size);
            chosen[i] = eligible && clusters[i].stability >= children_score;
        }
        score[i] = chosen[i] ? clusters[i].stability : children_score;
    }

    std::vector<int> selected_ancestor(clusters.size(), -1);
    for (std::size_t i = 0; i < clusters.size(); ++i) {
        int parent = clusters[i].parent;
        int ancestor = parent < 0 ? -1 : selected_ancestor[parent];
        if (ancestor >= 0) chosen[i] = false;
        selected_ancestor[i] = chosen[i] ? static_cast<int>(i) : ancestor;
    }
    if (options.epsilon > 0) {
        std::vector<bool> merged(clusters.size(), false);
        for (std::size_t i = 0; i < clusters.size(); ++i) {
            if (!chosen[i]) continue;
            int selected = static_cast<int>(i);
            while (clusters[selected].parent >= 0 && clusters[selected].birth > 1.0 / options.epsilon) {
                int parent = clusters[selected].parent;
                if (parent == 0 && !options.allow_single_cluster) break;
                selected = parent;
            }
            merged[selected] = true;
        }
        chosen.swap(merged);
    }

    std::vector<int> label_for_cluster(clusters.size(), -1), effective(clusters.size(), -1);
    Clustering result;
    for (std::size_t i = 0; i < clusters.size(); ++i) {
        int parent = clusters[i].parent;
        int ancestor = parent < 0 ? -1 : effective[parent];
        if (ancestor >= 0) chosen[i] = false;
        if (chosen[i]) label_for_cluster[i] = result.cluster_count++;
        effective[i] = chosen[i] ? static_cast<int>(i) : ancestor;
    }
    result.labels.resize(n, -1);
    result.probabilities.resize(n, 0);
    detail::parallel_for(n, workers, 16384, [&](std::size_t point) {
        int selected = effective[owner[point]];
        if (selected < 0) return;
        double death = clusters[selected].death;
        if (selected == 0) {
            double threshold = options.epsilon > 0 ? 1.0 / options.epsilon : death;
            if (point_exit[point] < threshold) return;
        }
        result.labels[point] = label_for_cluster[selected];
        result.probabilities[point] = death == 0 || std::isinf(point_exit[point]) ? 1.0f
            : static_cast<float>(std::min(point_exit[point], death) / death);
    });
    return result;
}
}
