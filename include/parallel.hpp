#pragma once

#include <algorithm>
#include <cstddef>
#include <future>
#include <thread>
#include <vector>

namespace image_hdbscan::detail {

inline int worker_count(int requested) {
    return requested > 0 ? requested : std::max(1, std::min(256, static_cast<int>(std::thread::hardware_concurrency())));
}

template<class Function>
void parallel_for(std::size_t count, int workers, std::size_t grain, Function function) {
    int tasks = static_cast<int>(std::min<std::size_t>(workers, (count + grain - 1) / grain));
    if (tasks <= 1) { for (std::size_t i = 0; i < count; ++i) function(i); return; }
    auto range = [&](int task) {
        for (std::size_t i = count * task / tasks; i < count * (task + 1) / tasks; ++i) function(i);
    };
    std::vector<std::future<void>> futures;
    for (int task = 1; task < tasks; ++task) futures.push_back(std::async(std::launch::async, range, task));
    range(0);
    for (auto& future : futures) future.get();
}

template<class Iterator, class Compare>
void parallel_sort(Iterator begin, Iterator end, int workers, Compare compare) {
    if (workers <= 1 || end - begin < 65536) { std::sort(begin, end, compare); return; }
    auto middle = begin + (end - begin) / 2;
    int left_workers = workers / 2;
    auto left = std::async(std::launch::async, [=] { parallel_sort(begin, middle, left_workers, compare); });
    parallel_sort(middle, end, workers - left_workers, compare);
    left.get();
    std::inplace_merge(begin, middle, end, compare);
}

}
