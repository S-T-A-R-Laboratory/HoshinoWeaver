#pragma once

#include "common/compat.h"

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace hnw {

template <typename T> using RgbFrames = std::vector<pybind11::array_t<T, pybind11::array::c_style>>;
using SpatialMasks = std::optional<pybind11::array_t<uint8_t, pybind11::array::c_style>>;

// Borrow only while the binding owns every input array. Validate before releasing the GIL.
template <typename T>
std::vector<const T*> rgb_pointers(const RgbFrames<T>& frames, ssize_t height, ssize_t width) {
    std::vector<const T*> data;
    data.reserve(frames.size());
    for (const auto& frame : frames) {
        if (frame.ndim() != 3 || frame.shape(0) != height || frame.shape(1) != width ||
            frame.shape(2) != 3 || reinterpret_cast<uintptr_t>(frame.data()) % alignof(T) != 0)
            throw std::invalid_argument("RGB window: expected matching aligned frames");
        data.push_back(frame.data());
    }
    return data;
}

template <typename T, typename Reduce>
pybind11::array_t<T> reduce_rgb_window(const RgbFrames<T>& frames, const SpatialMasks& masks,
                                       Reduce reduce) {
    if (frames.empty() || frames.size() > std::numeric_limits<int>::max())
        throw std::invalid_argument("RGB window: invalid frame count");
    const auto& first = frames.front();
    if (first.ndim() != 3 || first.shape(2) != 3 || first.size() <= 0 ||
        first.size() > std::numeric_limits<int>::max())
        throw std::invalid_argument("RGB window: expected nonempty (H,W,3) frames");
    const ssize_t height = first.shape(0), width = first.shape(1), plane_size = first.size();
    const auto data = rgb_pointers(frames, height, width);
    const uint8_t* mask = nullptr;
    ssize_t stride = 0;
    if (masks) {
        if (masks->ndim() == 3 && masks->shape(0) == static_cast<ssize_t>(data.size()) &&
            masks->shape(1) == height && masks->shape(2) == width)
            stride = height * width;
        else if (masks->ndim() != 2 || masks->shape(0) != height || masks->shape(1) != width)
            throw std::invalid_argument("RGB window: expected (H,W) or (N,H,W) masks");
        mask = masks->data();
    }
    pybind11::array_t<T> result({height, width, ssize_t{3}});
    auto* out = result.mutable_data();
    {
        pybind11::gil_scoped_release release;
        reduce(data, mask, stride, plane_size, out);
    }
    return result;
}
} // namespace hnw
