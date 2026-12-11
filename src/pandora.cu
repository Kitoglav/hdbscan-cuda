#include "pandora.cuh"
#include "pandora_kernels.cuh"

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>

#include <stdexcept>

namespace image_hdbscan::detail {
namespace {
constexpr int block_size = 256;
int grid(int count) { return 1 + (count - 1) / block_size; }

void fill(int* data, int count, int value, cudaStream_t stream) {
    fill_integers<<<grid(count), block_size, 0, stream>>>(data, count, value);
    check(cudaGetLastError());
}

void require_valid(const int* invalid, cudaStream_t stream) {
    int flag = 0;
    check(cudaMemcpyAsync(&flag, invalid, sizeof(int), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    if (flag) throw std::runtime_error("Invalid PANDORA contraction or dendrogram");
}

void sort_mst(DeviceBuffer<Edge>& mst, int count, CudaWorkspace& workspace, cudaStream_t stream) {
    DeviceBuffer<Edge> output(count);
    DeviceBuffer<unsigned int> keys(count), sorted_keys(count);
    for (int field = 0; field < 3; ++field) {
        mst_sort_keys<<<grid(count), block_size, 0, stream>>>(mst.get(), keys.get(), count, field);
        check(cudaGetLastError());
        workspace.run([&](void* temp, std::size_t& bytes) {
            return cub::DeviceRadixSort::SortPairs(temp, bytes, keys.get(), sorted_keys.get(),
                mst.get(), output.get(), count, 0, 32, stream);
        });
        mst.swap(output);
    }
}
}

std::vector<LinkageNode> pandora_cuda(DeviceBuffer<Edge>& mst, int n, cudaStream_t stream) {
    const int edges = n - 1, nodes = 2 * n - 1;
    CudaWorkspace workspace;
    sort_mst(mst, edges, workspace, stream);
    DeviceBuffer<int> parents(nodes), invalid(1);
    fill(parents.get(), nodes, -1, stream);
    fill(invalid.get(), 1, 0, stream);
    {
        DeviceBuffer<RankedTreeEdge> current(edges), next(edges);
        DeviceBuffer<int> mapped_u(edges), mapped_v(edges), chains(edges), anchors(n), counts(2);
        initialize_pandora<<<grid(edges), block_size, 0, stream>>>(mst.get(), current.get(), mapped_u.get(),
            mapped_v.get(), chains.get(), edges);
        check(cudaGetLastError());
        int vertices = n, active = edges, base = 0, level = 0;
        while (active) {
            if (++level > 32) throw std::runtime_error("PANDORA exceeded contraction depth");
            DeviceBuffer<int> incident(vertices), flags(vertices), pointers(vertices), jumps(vertices),
                offsets(vertices), map(vertices);
            fill(incident.get(), vertices, absent_rank, stream);
            incident_edges<<<grid(active), block_size, 0, stream>>>(current.get(), incident.get(), active, false);
            check(cudaGetLastError());
            alpha_flags<<<grid(active), block_size, 0, stream>>>(current.get(), incident.get(), flags.get(), active);
            check(cudaGetLastError());
            workspace.run([&](void* temp, std::size_t& bytes) {
                return cub::DeviceSelect::Flagged(temp, bytes, current.get(), flags.get(), next.get(), counts.get(), active, stream);
            });
            contraction_pointers<<<grid(vertices), block_size, 0, stream>>>(current.get(), incident.get(),
                pointers.get(), parents.get(), vertices, n, level == 1);
            check(cudaGetLastError());
            for (int distance = 1; distance < vertices; distance *= 2) {
                jump_pointers<<<grid(vertices), block_size, 0, stream>>>(pointers.get(), jumps.get(), vertices);
                check(cudaGetLastError());
                pointers.swap(jumps);
            }
            root_flags<<<grid(vertices), block_size, 0, stream>>>(pointers.get(), flags.get(), vertices);
            check(cudaGetLastError());
            workspace.run([&](void* temp, std::size_t& bytes) {
                return cub::DeviceScan::ExclusiveSum(temp, bytes, flags.get(), offsets.get(), vertices, stream);
            });
            contraction_counts<<<1, 1, 0, stream>>>(pointers.get(), offsets.get(), vertices, counts.get());
            check(cudaGetLastError());
            int host_counts[2];
            check(cudaMemcpyAsync(host_counts, counts.get(), sizeof(host_counts), cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
            int remaining = host_counts[0], next_vertices = host_counts[1];
            if (remaining < 0 || remaining > (active - 1) / 2 || next_vertices != remaining + 1 || base + next_vertices > n)
                throw std::runtime_error("PANDORA contraction failed its tree invariant");
            compact_vertex_map<<<grid(vertices), block_size, 0, stream>>>(pointers.get(), offsets.get(), map.get(), vertices);
            check(cudaGetLastError());
            DeviceBuffer<int> next_incident(next_vertices);
            fill(next_incident.get(), next_vertices, absent_rank, stream);
            if (remaining) {
                remap_contracted_edges<<<grid(remaining), block_size, 0, stream>>>(next.get(), map.get(), remaining);
                check(cudaGetLastError());
                incident_edges<<<grid(remaining), block_size, 0, stream>>>(next.get(), next_incident.get(), remaining, true);
                check(cudaGetLastError());
            }
            chain_anchors<<<grid(next_vertices), block_size, 0, stream>>>(next_incident.get(), anchors.get(), base, next_vertices);
            check(cudaGetLastError());
            assign_leaf_chains<<<grid(edges), block_size, 0, stream>>>(mapped_u.get(), mapped_v.get(), chains.get(),
                map.get(), next_incident.get(), base, edges);
            check(cudaGetLastError());
            base += next_vertices; vertices = next_vertices; active = remaining;
            current.swap(next);
        }
        DeviceBuffer<unsigned long long> keys(edges), sorted_keys(edges);
        make_chain_keys<<<grid(edges), block_size, 0, stream>>>(chains.get(), keys.get(), invalid.get(), edges);
        check(cudaGetLastError());
        require_valid(invalid.get(), stream);
        workspace.run([&](void* temp, std::size_t& bytes) {
            return cub::DeviceRadixSort::SortKeys(temp, bytes, keys.get(), sorted_keys.get(), edges, 0, 64, stream);
        });
        stitch_chains<<<grid(edges), block_size, 0, stream>>>(sorted_keys.get(), anchors.get(), parents.get(), n);
        check(cudaGetLastError());
    }
    DeviceBuffer<LinkageNode> tree(nodes);
    DeviceBuffer<int> arrivals(edges);
    initialize_linkage<<<grid(nodes), block_size, 0, stream>>>(mst.get(), tree.get(), nodes, n);
    check(cudaGetLastError());
    fill(arrivals.get(), edges, 0, stream);
    attach_linkage<<<grid(nodes), block_size, 0, stream>>>(parents.get(), tree.get(), arrivals.get(), invalid.get(), nodes, n);
    check(cudaGetLastError());
    check_linkage_children<<<grid(edges), block_size, 0, stream>>>(arrivals.get(), invalid.get(), edges);
    check(cudaGetLastError());
    require_valid(invalid.get(), stream);
    fill(arrivals.get(), edges, 0, stream);
    linkage_sizes<<<grid(n), block_size, 0, stream>>>(tree.get(), parents.get(), arrivals.get(), n);
    check(cudaGetLastError());
    std::vector<LinkageNode> result(nodes);
    check(cudaMemcpyAsync(result.data(), tree.get(), nodes * sizeof(LinkageNode), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    if (result.back().size != n) throw std::runtime_error("PANDORA root has incorrect size");
    return result;
}

}
