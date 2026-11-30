#include "median_ops.h"

#include "common/compat.h"
#include "common/cpu_compat.h"

#include <pybind11/numpy.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

template <typename T> inline T median_average(T low, T high) {
    if constexpr (std::is_floating_point_v<T>) {
        return (low + high) * static_cast<T>(0.5);
    } else {
        // Integer types: use widened arithmetic to avoid overflow
        return static_cast<T>((static_cast<int64_t>(low) + static_cast<int64_t>(high)) / 2);
    }
}

template <typename T>
void median_reduce_chunk_kernel(const py::buffer_info& stack_info, py::buffer_info& out_info,
                                bool skip_zero_rgb) {
    const auto* HNW_RESTRICT stack_ptr = static_cast<const T*>(stack_info.ptr);
    auto* HNW_RESTRICT out_ptr = static_cast<T*>(out_info.ptr);
    const ssize_t n_frames = stack_info.shape[0];
    const ssize_t plane_size = out_info.size;

    if constexpr (std::is_same_v<T, uint8_t> || std::is_same_v<T, uint16_t>) {
        if (n_frames == 3 && !skip_zero_rgb) {
            HNW_PRAGMA_OMP_PARALLEL_FOR_SIMD(schedule(static))
            for (ssize_t idx = 0; idx < plane_size; ++idx) {
                const T a = stack_ptr[idx];
                const T b = stack_ptr[plane_size + idx];
                const T c = stack_ptr[2 * plane_size + idx];
                const T lo = std::min(a, b);
                const T hi = std::max(a, b);
                out_ptr[idx] = std::max(lo, std::min(c, hi));
            }
            return;
        }
    }

    const ssize_t channels = stack_info.ndim == 4 ? stack_info.shape[3] : 1;
    skip_zero_rgb = skip_zero_rgb && channels >= 3;

#if defined(_OPENMP)
#pragma omp parallel
    {
        std::vector<T> scratch(static_cast<size_t>(n_frames));
#if HNW_ENABLE_OMP_SIMD
        HNW_PRAGMA_OMP_FOR_SIMD(schedule(static))
#else
#pragma omp for schedule(static)
#endif
        for (ssize_t idx = 0; idx < plane_size; ++idx) {
            bool has_nan = false;
            ssize_t valid_count = 0;
            for (ssize_t frame_idx = 0; frame_idx < n_frames; ++frame_idx) {
                const ssize_t offset = frame_idx * plane_size;
                const ssize_t rgb = offset + (idx / channels) * channels;
                if (skip_zero_rgb && stack_ptr[rgb] == T(0) && stack_ptr[rgb + 1] == T(0) &&
                    stack_ptr[rgb + 2] == T(0)) {
                    continue;
                }
                const T value = stack_ptr[offset + idx];
                scratch[static_cast<size_t>(valid_count++)] = value;
                if constexpr (std::is_floating_point_v<T>) {
                    has_nan |= std::isnan(value);
                }
            }
            if constexpr (std::is_floating_point_v<T>) {
                if (has_nan) {
                    out_ptr[idx] = std::numeric_limits<T>::quiet_NaN();
                    continue;
                }
            }
            if (valid_count == 0) {
                out_ptr[idx] = T(0);
                continue;
            }
            const ssize_t mid = valid_count / 2;
            std::nth_element(scratch.begin(), scratch.begin() + mid, scratch.begin() + valid_count);
            const T high = scratch[static_cast<size_t>(mid)];
            if ((valid_count & 1) != 0) {
                out_ptr[idx] = high;
                continue;
            }
            const T low = *std::max_element(scratch.begin(), scratch.begin() + mid);
            out_ptr[idx] = median_average(low, high);
        }
    }
#else
    std::vector<T> scratch(static_cast<size_t>(n_frames));
    for (ssize_t idx = 0; idx < plane_size; ++idx) {
        bool has_nan = false;
        ssize_t valid_count = 0;
        for (ssize_t frame_idx = 0; frame_idx < n_frames; ++frame_idx) {
            const ssize_t offset = frame_idx * plane_size;
            const ssize_t rgb = offset + (idx / channels) * channels;
            if (skip_zero_rgb && stack_ptr[rgb] == T(0) && stack_ptr[rgb + 1] == T(0) &&
                stack_ptr[rgb + 2] == T(0)) {
                continue;
            }
            const T value = stack_ptr[offset + idx];
            scratch[static_cast<size_t>(valid_count++)] = value;
            if constexpr (std::is_floating_point_v<T>) {
                has_nan |= std::isnan(value);
            }
        }
        if constexpr (std::is_floating_point_v<T>) {
            if (has_nan) {
                out_ptr[idx] = std::numeric_limits<T>::quiet_NaN();
                continue;
            }
        }
        if (valid_count == 0) {
            out_ptr[idx] = T(0);
            continue;
        }
        const ssize_t mid = valid_count / 2;
        std::nth_element(scratch.begin(), scratch.begin() + mid, scratch.begin() + valid_count);
        const T high = scratch[static_cast<size_t>(mid)];
        if ((valid_count & 1) != 0) {
            out_ptr[idx] = high;
            continue;
        }
        const T low = *std::max_element(scratch.begin(), scratch.begin() + mid);
        out_ptr[idx] = median_average(low, high);
    }
#endif
}

template <typename T>
py::array_t<T>
median_reduce_chunk_impl(const py::array_t<T, py::array::c_style | py::array::forcecast>& stack,
                         bool skip_zero_rgb) {
    if (stack.ndim() != 3 && stack.ndim() != 4) {
        throw std::invalid_argument(
            "median_reduce_chunk: stack must have shape (N, H, W) or (N, H, W, C)");
    }
    if (stack.shape(0) <= 0) {
        throw std::invalid_argument("median_reduce_chunk: frame axis must be non-empty");
    }

    auto stack_info = stack.request();
    std::vector<ssize_t> out_shape;
    for (ssize_t dim = 1; dim < stack.ndim(); ++dim) {
        out_shape.push_back(stack.shape(dim));
    }
    py::array_t<T> out(out_shape);
    auto out_info = out.request();

    py::gil_scoped_release release;
    median_reduce_chunk_kernel<T>(stack_info, out_info, skip_zero_rgb);
    return out;
}

py::array median_reduce_chunk_dispatch(const py::array& stack, bool skip_zero_rgb) {
    if (py::isinstance<py::array_t<uint8_t>>(stack)) {
        return median_reduce_chunk_impl<uint8_t>(stack.cast<py::array_t<uint8_t>>(), skip_zero_rgb);
    }
    if (py::isinstance<py::array_t<uint16_t>>(stack)) {
        return median_reduce_chunk_impl<uint16_t>(stack.cast<py::array_t<uint16_t>>(),
                                                  skip_zero_rgb);
    }
    if (py::isinstance<py::array_t<float>>(stack)) {
        return median_reduce_chunk_impl<float>(stack.cast<py::array_t<float>>(), skip_zero_rgb);
    }
    if (py::isinstance<py::array_t<double>>(stack)) {
        return median_reduce_chunk_impl<double>(stack.cast<py::array_t<double>>(), skip_zero_rgb);
    }
    throw std::invalid_argument(
        "median_reduce_chunk: unsupported dtype; expected uint8/uint16/float32/float64");
}

} // namespace

void bind_median_ops(py::module_& m) {
    m.def("median_reduce_chunk", &median_reduce_chunk_dispatch, py::arg("stack"),
          py::arg("skip_zero_rgb") = false,
          "Compute the per-sample median along frame axis 0 on the CPU.");
}
