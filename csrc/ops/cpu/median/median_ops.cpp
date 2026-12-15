#include "median_ops.h"

#include "common/compat.h"
#include "common/cpu_compat.h"
#include "common/cpu_dispatch.h"
#include "median5_simd.h"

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

inline void order_samples(uint16_t& a, uint16_t& b) {
    const uint16_t first = std::min(a, b);
    b = std::max(a, b);
    a = first;
}

// The spatial mask applies to all three channels. Black pixels remain valid.
void median5_generic(const uint16_t* stack, const uint8_t* masks, uint16_t* out, int64_t stride,
                     int64_t pixels) {
    for (int64_t p = 0; p < pixels; ++p) {
        const bool a = masks[p] != 0, b = masks[p + stride] != 0, c = masks[p + 2 * stride] != 0;
        const bool d = masks[p + 3 * stride] != 0, e = masks[p + 4 * stride] != 0;
        const int count = a + b + c + d + e;
        for (int ch = 0; ch < 3; ++ch) {
            const auto* src = stack + 3 * p + ch;
            uint16_t v0 = a ? src[0] : UINT16_MAX;
            uint16_t v1 = b ? src[3 * stride] : UINT16_MAX;
            uint16_t v2 = c ? src[6 * stride] : UINT16_MAX;
            uint16_t v3 = d ? src[9 * stride] : UINT16_MAX;
            uint16_t v4 = e ? src[12 * stride] : UINT16_MAX;
            hnw::cpu::sort5(v0, v1, v2, v3, v4, order_samples);
            // With no contributors v0 is the original window's max-value fill.
            const auto low = count <= 2 ? v0 : (count <= 4 ? v1 : v2);
            const auto high = count <= 1 ? v0 : (count <= 3 ? v1 : v2);
            out[3 * p + ch] = median_average(low, high);
        }
    }
}

const auto& median5_dispatch() {
    static const hnw::cpu::Dispatch dispatch{
        median5_generic,
        {
#if defined(HNW_CPU_AVX2)
            {hnw::cpu::avx2(), hnw::cpu::median5_rgb_tiles},
#elif defined(__aarch64__) && defined(__ARM_NEON)
            {hnw::cpu::neon, hnw::cpu::median5_rgb_tiles},
#endif
        },
    };
    return dispatch;
}

py::tuple masked_median5_rgb_u16(const py::array_t<uint16_t, py::array::c_style>& stack,
                                 const py::array_t<uint8_t, py::array::c_style>& masks,
                                 bool generic) {
    if (stack.ndim() != 4 || stack.shape(0) != 5 || stack.shape(3) != 3 || masks.ndim() != 3 ||
        masks.shape(0) != 5 || masks.shape(1) != stack.shape(1) ||
        masks.shape(2) != stack.shape(2)) {
        throw std::invalid_argument("median5_rgb_u16: expected (5,H,W,3) stack and (5,H,W) masks");
    }
    py::array_t<uint16_t> result({stack.shape(1), stack.shape(2), stack.shape(3)});
    const auto* input = stack.data();
    const auto* valid = masks.data();
    auto* out = result.mutable_data();
    const ssize_t pixels = result.size() / 3;
    constexpr ssize_t block = 4096;
    constexpr ssize_t tile = 16;
    static_assert(block % tile == 0);
    const auto kernel = median5_dispatch().select(generic || pixels < tile);
    const auto full = pixels / tile * tile;
    {
        py::gil_scoped_release release;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (pixels >= 65536)
#endif
        for (ssize_t p = 0; p < full; p += block) {
            kernel.run(input + 3 * p, valid + p, out + 3 * p, pixels, std::min(block, full - p));
        }
        if (full < pixels)
            median5_generic(input + 3 * full, valid + full, out + 3 * full, pixels, pixels - full);
    }
    return py::make_tuple(result, kernel.isa.name);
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
    m.def("median5_auto_isa", [] { return median5_dispatch().select().isa.name; });
    m.def("masked_median5_rgb_u16", &masked_median5_rgb_u16, py::arg("stack").noconvert(),
          py::arg("masks").noconvert(), py::arg("generic") = false,
          "Return the five-frame masked RGB median and the executed CPU ISA.");
    m.def("median_reduce_chunk", &median_reduce_chunk_dispatch, py::arg("stack"),
          py::arg("skip_zero_rgb") = false,
          "Compute the per-sample median along frame axis 0 on the CPU.");
}
