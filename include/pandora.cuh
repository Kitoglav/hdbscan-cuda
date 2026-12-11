#pragma once

#include "cuda_support.cuh"
#include "linkage_types.hpp"
#include "mst_types.hpp"

#include <vector>

namespace image_hdbscan::detail {

std::vector<LinkageNode> pandora_cuda(DeviceBuffer<Edge>& mst, int n, cudaStream_t stream);

}
