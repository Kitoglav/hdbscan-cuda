#pragma once

namespace image_hdbscan::detail {

struct Feature {
    float value[5]{};
};

struct SpatialNode {
    float lower[5]{};
    float upper[5]{};
    int begin = 0;
    int end = 0;
    int left = -1;
    int right = -1;
};

}
