#include "hdbscan.hpp"

#include <stb_image.h>
#include <stb_image_write.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <memory>
#include <stdexcept>
#include <string>

namespace image_hdbscan {
namespace {
void parent_directory(const std::filesystem::path& path) {
    if (!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path());
}

std::uint8_t byte(double value) {
    return static_cast<std::uint8_t>(std::clamp(std::lround(value), 0L, 255L));
}
}

Image read_image(const std::filesystem::path& path) {
    const auto filename = path.u8string();
    Image image;
    int channels = 0;
    if (!stbi_info(filename.c_str(), &image.width, &image.height, &channels)) {
        const char* reason = stbi_failure_reason();
        throw std::runtime_error("Cannot read image: " + filename + ": " + (reason ? reason : "unsupported format"));
    }
    const auto count = static_cast<std::uint64_t>(image.width) * image.height;
    if (image.width <= 0 || image.height <= 0 || count < 2 ||
        count > static_cast<std::uint64_t>((std::numeric_limits<int>::max() - 1) / 2) ||
        image.width > std::numeric_limits<int>::max() / 3) {
        throw std::runtime_error("Image dimensions exceed supported hierarchy/PNG limits, or contain fewer than two pixels");
    }
    int decoded_width = 0, decoded_height = 0;
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> rgba(
        stbi_load(filename.c_str(), &decoded_width, &decoded_height, &channels, STBI_rgb_alpha), stbi_image_free);
    if (!rgba) {
        const char* reason = stbi_failure_reason();
        throw std::runtime_error("Image decode failed: " + filename + ": " + (reason ? reason : "unknown error"));
    }
    if (decoded_width != image.width || decoded_height != image.height) {
        throw std::runtime_error("Image dimensions changed during decoding");
    }
    image.pixels.resize(static_cast<std::size_t>(count));
    for (std::size_t i = 0; i < image.pixels.size(); ++i) {
        const auto* pixel = rgba.get() + i * 4;
        const int alpha = pixel[3];
        auto component = [&](int channel) {
            return static_cast<float>((pixel[channel] * alpha + 255 * (255 - alpha) + 127) / 255);
        };
        image.pixels[i] = Pixel{static_cast<int>(i % image.width), static_cast<int>(i / image.width),
                                component(0), component(1), component(2)};
    }
    return image;
}

void write_csv(const std::filesystem::path& path, const Image& image, const Clustering& result) {
    parent_directory(path);
    std::ofstream output(path);
    if (!output) throw std::runtime_error("Cannot open CSV output: " + path.string());
    output.imbue(std::locale::classic());
    output << "x,y,r,g,b,label,probability\n" << std::setprecision(9);
    for (std::size_t i = 0; i < image.pixels.size(); ++i) {
        const auto& pixel = image.pixels[i];
        output << pixel.x << ',' << pixel.y << ',' << pixel.r << ',' << pixel.g << ',' << pixel.b
               << ',' << result.labels[i] << ',' << result.probabilities[i] << '\n';
    }
    output.close();
    if (!output) throw std::runtime_error("CSV write failed");
}

void write_png(const std::filesystem::path& path, const Image& image,
               const Clustering& result, const std::string& render) {
    std::vector<std::array<double, 3>> sums(result.cluster_count);
    std::vector<std::size_t> counts(result.cluster_count, 0);
    for (std::size_t i = 0; i < image.pixels.size(); ++i) {
        int label = result.labels[i];
        if (label < 0) continue;
        const auto& pixel = image.pixels[i];
        sums[label][0] += pixel.r; sums[label][1] += pixel.g; sums[label][2] += pixel.b;
        ++counts[label];
    }
    std::vector<std::uint8_t> rgb(image.pixels.size() * 3);
    for (std::size_t i = 0; i < image.pixels.size(); ++i) {
        const auto& pixel = image.pixels[i];
        auto offset = (static_cast<std::size_t>(pixel.y) * image.width + pixel.x) * 3;
        int label = result.labels[i];
        if (label < 0) continue;
        std::uint32_t hash = (static_cast<std::uint32_t>(label) + 1) * 2654435761u;
        for (int c = 0; c < 3; ++c) {
            rgb[offset + c] = render == "mean" ? byte(sums[label][c] / counts[label])
                : static_cast<std::uint8_t>(48 + ((hash >> (c * 8)) & 0xCF));
        }
    }
    parent_directory(path);
    if (!stbi_write_png(path.u8string().c_str(), image.width, image.height, 3, rgb.data(), image.width * 3)) {
        throw std::runtime_error("PNG write failed: " + path.u8string());
    }
}
}
