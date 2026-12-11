#include "hdbscan.hpp"

#include <cmath>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
const char* help = R"(Usage: image-hdbscan --input image.png --output-csv labels.csv --output-png result.png [options]

Input: PNG, JPEG, BMP or TGA image. Transparent pixels are composited on white.
Pixels are decoded as 8-bit RGB; no automatic resizing or EXIF rotation.
Output CSV: x,y,r,g,b,label,probability. Noise label is -1.

  --min-cluster-size N       Minimum cluster size, >=2 (default 20)
  --min-samples N            Neighbours excluding the point, 1..256 (default 10)
  --selection eom|leaf      Stability-based or leaf selection (default eom)
  --selection-epsilon F     Merge clusters below this distance (default 0)
  --max-cluster-size N      EOM size limit, 0 means unlimited (default 0)
  --allow-single-cluster    Allow the root cluster
  --features rgb|rgbxy      Feature set (default rgbxy)
  --xy-weight F             X/Y scale; RGB is normalized to [0,1] (default 0.1)
  --alpha F                 Robust single-linkage distance scale (default 1)
  --device N                CUDA device index (default 0)
  --leaf-size N             LBVH leaf size, 4..256 (default 32)
  --cpu-threads N           CPU workers for final point assignment, 0=auto, 1..256 (default 0)
  --query-batch N           Query blocks per kernel launch (default 1024)
  --render mean|labels      Mean RGB or false-colour clusters (default mean)
  --timings                 JSON wall-clock stages; excludes context setup and file I/O from compute_ms
  --profile-stages          Also synchronize and measure index/core/MST/linkage stages (implies --timings)
  --help                    Show this help

CUDA LBVH index, exact core distances, Boruvka MST and PANDORA linkage.
Tree backend prunes distance work; no downsampling or approximate k-NN graph.
CPU performs condensation/EOM and output. Worst-case search remains quadratic per round.
)";

int integer(const std::string& raw) {
    std::size_t end = 0;
    long long value = std::stoll(raw, &end);
    if (end != raw.size() || value < 0 || value > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("Expected a nonnegative 32-bit integer: " + raw);
    }
    return static_cast<int>(value);
}

float number(const std::string& raw) {
    std::size_t end = 0;
    float value = std::stof(raw, &end);
    if (end != raw.size() || !std::isfinite(value)) {
        throw std::invalid_argument("Expected a finite number: " + raw);
    }
    return value;
}

image_hdbscan::Options parse(int argc, char** argv) {
    image_hdbscan::Options options;
    std::set<std::string> seen;
    for (int i = 1; i < argc; ++i) {
        std::string name = argv[i];
        if (!seen.insert(name).second) throw std::invalid_argument("Duplicate option: " + name);
        if (name == "--allow-single-cluster") { options.allow_single_cluster = true; continue; }
        if (name == "--timings") { options.timings = true; continue; }
        if (name == "--profile-stages") { options.profile_stages = true; options.timings = true; continue; }
        if (i + 1 == argc) throw std::invalid_argument("Missing value for " + name);
        std::string value = argv[++i];
        if (name == "--input") options.input = std::filesystem::u8path(value);
        else if (name == "--output-csv") options.output_csv = std::filesystem::u8path(value);
        else if (name == "--output-png") options.output_png = std::filesystem::u8path(value);
        else if (name == "--features") options.features = value;
        else if (name == "--selection") options.selection = value;
        else if (name == "--render") options.render = value;
        else if (name == "--min-cluster-size") options.min_cluster_size = integer(value);
        else if (name == "--min-samples") options.min_samples = integer(value);
        else if (name == "--max-cluster-size") options.max_cluster_size = integer(value);
        else if (name == "--device") options.device = integer(value);
        else if (name == "--query-batch") options.query_batch = integer(value);
        else if (name == "--leaf-size") options.leaf_size = integer(value);
        else if (name == "--cpu-threads") options.cpu_threads = integer(value);
        else if (name == "--xy-weight") options.xy_weight = number(value);
        else if (name == "--alpha") options.alpha = number(value);
        else if (name == "--selection-epsilon") options.epsilon = number(value);
        else throw std::invalid_argument("Unknown option: " + name);
    }
    if (options.input.empty() || (options.output_csv.empty() && options.output_png.empty())) {
        throw std::invalid_argument("--input and at least one of --output-csv/--output-png are required");
    }
    if (options.min_cluster_size < 2 || options.min_samples < 1 || options.min_samples > 256 ||
        options.xy_weight < 0 || options.xy_weight > 1e6f || options.alpha < 1e-12f ||
        options.epsilon < 0 || options.query_batch < 1 || options.leaf_size < 4 || options.leaf_size > 256 || options.cpu_threads > 256) {
        throw std::invalid_argument("Invalid size, density, distance or weight parameter; see --help");
    }
    if (options.features != "rgb" && options.features != "rgbxy") throw std::invalid_argument("Invalid --features");
    if (options.selection != "eom" && options.selection != "leaf") throw std::invalid_argument("Invalid --selection");
    if (options.render != "mean" && options.render != "labels") throw std::invalid_argument("Invalid --render");
    if (options.max_cluster_size && options.selection != "eom") throw std::invalid_argument("--max-cluster-size requires eom");
    if (options.max_cluster_size && options.max_cluster_size < options.min_cluster_size) {
        throw std::invalid_argument("max-cluster-size must be zero or >= min-cluster-size");
    }
    auto input = std::filesystem::weakly_canonical(options.input);
    for (const auto& output : {options.output_csv, options.output_png}) {
        if (!output.empty() && std::filesystem::weakly_canonical(output) == input) {
            throw std::invalid_argument("Output must not overwrite the input");
        }
    }
    if (!options.output_csv.empty() && !options.output_png.empty() &&
        std::filesystem::weakly_canonical(options.output_csv) == std::filesystem::weakly_canonical(options.output_png)) {
        throw std::invalid_argument("CSV and PNG outputs must have different paths");
    }
    return options;
}
}

static int run_main(int argc, char** argv) {
    using Clock = std::chrono::steady_clock;
    const auto program_start = Clock::now();
    auto ms = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    try {
        if (argc == 1 || (argc == 2 && std::string(argv[1]) == "--help")) {
            std::cout << help;
            return 0;
        }
        const auto options = parse(argc, argv);
        const auto input_start = Clock::now();
        const auto image = image_hdbscan::read_image(options.input);
        const auto input_end = Clock::now();
        const auto n = static_cast<int>(image.pixels.size());
        if (options.min_samples >= n || options.min_cluster_size > n) {
            throw std::invalid_argument("Require min-samples < pixel count and min-cluster-size <= pixel count");
        }
        image_hdbscan::CudaInfo device;
        const auto init_start = Clock::now();
        if (options.timings) device = image_hdbscan::initialize_cuda(options.device);
        const auto compute_start = Clock::now();
        image_hdbscan::PipelineTimings timings;
        auto tree = image_hdbscan::build_linkage_cuda(image, options, options.profile_stages ? &timings : nullptr);
        const auto linkage_end = Clock::now();
        auto result = image_hdbscan::extract_clusters_from_linkage(std::move(tree), n, options);
        const auto compute_end = Clock::now();
        if (!options.output_csv.empty()) image_hdbscan::write_csv(options.output_csv, image, result);
        if (!options.output_png.empty()) image_hdbscan::write_png(options.output_png, image, result, options.render);
        const auto output_end = Clock::now();
        std::size_t noise = 0;
        for (int label : result.labels) noise += label == -1;
        std::cout << "{\"pixels\":" << n << ",\"clusters\":" << result.cluster_count
                  << ",\"noise_pixels\":" << noise << ",\"mst_backend\":\"tree\",\"index_backend\":\"gpu-lbvh\",\"linkage_backend\":\"gpu-pandora\"";
        if (options.timings) {
            std::cout << std::setprecision(12)
                      << ",\"schema_version\":2,\"timing_scope\":\"decoded_pixels_to_labels_v1\""
                      << ",\"compute_ms\":" << ms(compute_start, compute_end)
                      << ",\"initialization_ms\":" << ms(init_start, compute_start)
                      << ",\"input_ms\":" << ms(input_start, input_end)
                      << ",\"output_ms\":" << ms(compute_end, output_end)
                      << ",\"program_ms\":" << ms(program_start, output_end)
                      << ",\"gpu_pipeline_ms\":" << ms(compute_start, linkage_end)
                      << ",\"selection_ms\":" << ms(linkage_end, compute_end)
                      << ",\"gpu_name\":" << std::quoted(device.name)
                      << ",\"gpu_sm_count\":" << device.multiprocessors
                      << ",\"gpu_memory_bytes\":" << device.memory_bytes
                      << ",\"gpu_cc\":\"" << device.major << '.' << device.minor << "\""
                      << ",\"cuda_driver_version\":" << device.driver << ",\"cuda_runtime_version\":" << device.runtime;
            if (options.profile_stages) {
                std::cout << ",\"index_ms\":" << timings.index_ms << ",\"core_ms\":" << timings.core_ms
                          << ",\"mst_ms\":" << timings.mst_ms << ",\"linkage_ms\":" << timings.linkage_ms
                          << ",\"mst_rounds\":" << timings.mst_rounds;
            }
        }
        std::cout << "}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}

#if defined(_WIN32) && defined(_MSC_VER)
int wmain(int argc, wchar_t** argv) {
    std::vector<std::string> utf8;
    utf8.reserve(argc);
    for (int i = 0; i < argc; ++i) utf8.push_back(std::filesystem::path(argv[i]).u8string());
    std::vector<char*> arguments;
    arguments.reserve(argc);
    for (auto& argument : utf8) arguments.push_back(argument.data());
    return run_main(argc, arguments.data());
}
#else
int main(int argc, char** argv) { return run_main(argc, argv); }
#endif
