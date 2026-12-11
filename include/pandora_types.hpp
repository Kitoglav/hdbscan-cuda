#pragma once

#if defined(__CUDACC__)
#define HDBSCAN_HD __host__ __device__
#else
#define HDBSCAN_HD
#endif

namespace image_hdbscan::detail {

constexpr int absent_rank = 0x7FFFFFFF;
struct RankedTreeEdge { int u; int v; int rank; };

HDBSCAN_HD inline bool alpha_edge(int edge, int incident_u, int incident_v) {
    return edge != incident_u && edge != incident_v;
}

HDBSCAN_HD inline bool leaf_chain(int edge_rank, int incident_rank) {
    return edge_rank < incident_rank;
}

HDBSCAN_HD inline unsigned long long chain_key(int chain, int rank) {
    return (static_cast<unsigned long long>(static_cast<unsigned int>(chain)) << 32) |
        static_cast<unsigned int>(rank);
}

}

#undef HDBSCAN_HD
