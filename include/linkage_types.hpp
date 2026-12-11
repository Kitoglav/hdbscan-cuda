#pragma once

namespace image_hdbscan::detail {

struct LinkageNode {
    int left = -1;
    int right = -1;
    int size = 1;
    double distance = 0;
};

}
