#include "median_ops.h"

#include "common/compat.h"
#include "common/cpu_compat.h"
#include "common/cpu_dispatch.h"
#include "median5_simd.h"

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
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
void median5_generic(const hnw::cpu::Median5Input& input, uint16_t* out, int64_t begin,
                     int64_t end) {
    for (int64_t p = begin; p < end; ++p) {
        const auto valid = [&](int f) {
            return !input.masks || input.masks[f * input.mask_stride + p] != 0;
        };
        const bool a = valid(0), b = valid(1), c = valid(2), d = valid(3), e = valid(4);
        const int count = a + b + c + d + e;
        for (int ch = 0; ch < 3; ++ch) {
            const auto i = 3 * p + ch;
            uint16_t v0 = a ? input.frames[0][i] : UINT16_MAX;
            uint16_t v1 = b ? input.frames[1][i] : UINT16_MAX;
            uint16_t v2 = c ? input.frames[2][i] : UINT16_MAX;
            uint16_t v3 = d ? input.frames[3][i] : UINT16_MAX;
            uint16_t v4 = e ? input.frames[4][i] : UINT16_MAX;
            hnw::cpu::sort5(v0, v1, v2, v3, v4, order_samples);
            // With no contributors v0 is the original window's max-value fill.
            const auto low = count <= 2 ? v0 : (count <= 4 ? v1 : v2);
            const auto high = count <= 1 ? v0 : (count <= 3 ? v1 : v2);
            out[i] = median_average(low, high);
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

py::tuple run_median5(const hnw::cpu::Median5Input& input, ssize_t height, ssize_t width,
                      bool generic) {
    py::array_t<uint16_t> result({height, width, ssize_t{3}});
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
            kernel.run(input, out, p, std::min(p + block, full));
        }
        if (full < pixels)
            median5_generic(input, out, full, pixels);
    }
    return py::make_tuple(result, kernel.isa.name);
}

py::tuple masked_median5_rgb_u16(const py::array_t<uint16_t, py::array::c_style>& stack,
                                 const py::array_t<uint8_t, py::array::c_style>& masks,
                                 bool generic) {
    if (stack.ndim() != 4 || stack.shape(0) != 5 || stack.shape(3) != 3 || masks.ndim() != 3 ||
        masks.shape(0) != 5 || masks.shape(1) != stack.shape(1) ||
        masks.shape(2) != stack.shape(2)) {
        throw std::invalid_argument("median5_rgb_u16: expected (5,H,W,3) stack and (5,H,W) masks");
    }
    hnw::cpu::Median5Input input{};
    input.mask_stride = masks.size() / 5;
    input.masks = masks.data();
    for (int i = 0; i < 5; ++i)
        input.frames[i] = stack.data() + i * 3 * input.mask_stride;
    return run_median5(input, stack.shape(1), stack.shape(2), generic);
}

py::tuple masked_median5_rgb_u16_frames(
    const std::array<py::array_t<uint16_t, py::array::c_style>, 5>& frames,
    const std::optional<py::array_t<uint8_t, py::array::c_style>>& mask, bool generic) {
    // The array owners stay alive across the GIL-free parallel loop.
    hnw::cpu::Median5Input input{};
    for (int i = 0; i < 5; ++i) {
        const auto& frame = frames[i];
        if (frame.ndim() != 3 || frame.shape(2) != 3 || frame.shape(0) != frames[0].shape(0) ||
            frame.shape(1) != frames[0].shape(1) ||
            reinterpret_cast<uintptr_t>(frame.data()) % alignof(uint16_t) != 0)
            throw std::invalid_argument("median5_rgb_u16: expected five aligned (H,W,3) frames");
        input.frames[i] = frame.data();
    }
    const auto height = frames[0].shape(0), width = frames[0].shape(1);
    if (mask) {
        if (mask->ndim() != 2 || mask->shape(0) != height || mask->shape(1) != width)
            throw std::invalid_argument("median5_rgb_u16: expected (H,W) mask");
        input.masks = mask->data();
    }
    return run_median5(input, height, width, generic);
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
    bind_median_window(m);
    m.def("median5_auto_isa", [] { return median5_dispatch().select().isa.name; });
    m.def("masked_median5_rgb_u16", &masked_median5_rgb_u16, py::arg("stack").noconvert(),
          py::arg("masks").noconvert(), py::arg("generic") = false,
          "Return the five-frame masked RGB median and the executed CPU ISA.");
    m.def("masked_median5_rgb_u16_frames", &masked_median5_rgb_u16_frames,
          py::arg("frames").noconvert(), py::arg("mask").noconvert() = py::none(),
          py::arg("generic") = false,
          "Reduce five separate RGB frames with an optional shared spatial mask.");
    m.def("median_reduce_chunk", &median_reduce_chunk_dispatch, py::arg("stack"),
          py::arg("skip_zero_rgb") = false,
          "Compute the per-sample median along frame axis 0 on the CPU.");
}
