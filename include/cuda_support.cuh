#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

namespace image_hdbscan::detail {

inline void check(cudaError_t status) {
    if (status == cudaSuccess) return;
    const char* description = cudaGetErrorString(status);
    throw std::runtime_error(description ? std::string("CUDA: ") + description
        : "CUDA error " + std::to_string(static_cast<int>(status)));
}

template<class T> class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) {
        if (count) check(cudaMalloc(reinterpret_cast<void**>(&data_), count * sizeof(T)));
    }
    ~DeviceBuffer() { if (data_) cudaFree(data_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept : data_(other.data_) { other.data_ = nullptr; }
    void swap(DeviceBuffer& other) noexcept { std::swap(data_, other.data_); }
    T* get() const { return data_; }
private:
    T* data_ = nullptr;
};

struct Stream {
    cudaStream_t value = nullptr;
    Stream() { check(cudaStreamCreate(&value)); }
    ~Stream() { if (value) cudaStreamDestroy(value); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

class CudaWorkspace {
public:
    template<class Operation> void run(Operation operation) {
        std::size_t bytes = 0;
        check(operation(nullptr, bytes));
        std::size_t required = bytes ? bytes : 1;
        if (required > capacity_) {
            DeviceBuffer<unsigned char> next(required);
            data_.swap(next); capacity_ = required;
        }
        check(operation(data_.get(), bytes));
    }
private:
    DeviceBuffer<unsigned char> data_{0};
    std::size_t capacity_ = 0;
};

}
