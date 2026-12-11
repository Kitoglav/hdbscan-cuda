#pragma once

#include "hdbscan.hpp"
#include "linkage_types.hpp"

namespace image_hdbscan::detail {

std::vector<LinkageNode> build_linkage(std::vector<Edge>& mst, int point_count, int workers);

}
