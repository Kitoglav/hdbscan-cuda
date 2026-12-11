#pragma once

#include "spatial_types.hpp"

#if defined(__CUDACC__)
#define HDBSCAN_HD __host__ __device__
#else
#define HDBSCAN_HD
#endif

namespace image_hdbscan::detail {

constexpr int traversal_capacity = 128;

HDBSCAN_HD inline unsigned long long morton_key(const Feature& point, int dimensions, float extent) {
    const int bits = 63 / dimensions;
    const unsigned int maximum = (1u << bits) - 1;
    unsigned int coordinate[5]{};
    for (int c = 0; c < dimensions; ++c) {
        float value = point.value[c] / extent;
        value = value < 0 ? 0 : value > 1 ? 1 : value;
        coordinate[c] = static_cast<unsigned int>(value * maximum);
    }
    unsigned long long key = 0;
    for (int bit = 0; bit < bits; ++bit) for (int c = 0; c < dimensions; ++c)
        key |= static_cast<unsigned long long>((coordinate[c] >> bit) & 1u) << (bit * dimensions + c);
    return key;
}

HDBSCAN_HD inline int leading_zeroes(unsigned long long value) {
#if defined(__CUDA_ARCH__)
    return __clzll(value);
#else
    int count = 0;
    for (int bit = 63; bit >= 0 && !(value & (1ULL << bit)); --bit) ++count;
    return count;
#endif
}

HDBSCAN_HD inline int radix_prefix(const unsigned long long* keys, int count, int i, int j) {
    if (j < 0 || j >= count) return -1;
    if (keys[i] != keys[j]) return leading_zeroes(keys[i] ^ keys[j]);
    return 64 + leading_zeroes(static_cast<unsigned int>(i ^ j)) - 32;
}

struct RadixBranch { int first; int last; int left; int right; };

HDBSCAN_HD inline RadixBranch radix_branch(const unsigned long long* keys, int leaves, int i) {
    int direction = radix_prefix(keys, leaves, i, i + 1) >= radix_prefix(keys, leaves, i, i - 1) ? 1 : -1;
    int lower = radix_prefix(keys, leaves, i, i - direction);
    int maximum = 2;
    while (radix_prefix(keys, leaves, i, i + maximum * direction) > lower) maximum *= 2;
    int length = 0;
    for (int step = maximum / 2; step; step /= 2)
        if (radix_prefix(keys, leaves, i, i + (length + step) * direction) > lower) length += step;
    int other = i + length * direction;
    int first = i < other ? i : other, last = i > other ? i : other;
    int common = radix_prefix(keys, leaves, first, last), split = first, step = last - first;
    do {
        step = (step + 1) / 2;
        int candidate = split + step;
        if (candidate < last && radix_prefix(keys, leaves, first, candidate) > common) split = candidate;
    } while (step > 1);
    return {first, last, split == first ? leaves - 1 + split : split,
        split + 1 == last ? leaves + split : split + 1};
}

}

#undef HDBSCAN_HD
