#include "sigma_clip_chunk_ops.h"

#include "common/cpu_compat.h"

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

// Match NumPy's two rounding steps even on MSVC versions that contract by default.
#if defined(_MSC_VER) && !defined(__clang__)
#pragma fp_contract(off)
#endif

namespace {

template <typename T>
inline bool is_pixel_zero_rgb_chunk(const T* HNW_RESTRICT ptr, ssize_t base, ssize_t channels) {
    for (ssize_t c = 0; c < channels && c < 3; ++c) {
        if (ptr[base + c] != static_cast<T>(0))
            return false;
    }
    return true;
}

template <typename T>
void sigma_clip_iterative_chunk_kernel(
    const T* HNW_RESTRICT stack, ssize_t n_frames, ssize_t plane_size,
    const double* HNW_RESTRICT total_sum, const double* HNW_RESTRICT total_sq,
    const double* HNW_RESTRICT total_n, double rej_high, double rej_low, int max_iter,
    const uint8_t* HNW_RESTRICT mask, // NULL or (n_frames * plane_size)
    double* HNW_RESTRICT out_sum, double* HNW_RESTRICT out_sq, double* HNW_RESTRICT out_n,
    bool skip_zero_rgb = false, ssize_t channels = 1) {

    // Working arrays
    std::vector<double> cur_sum(static_cast<size_t>(plane_size));
    std::vector<double> cur_sq(static_cast<size_t>(plane_size));
    std::vector<double> cur_n(static_cast<size_t>(plane_size));
    std::vector<double> low(static_cast<size_t>(plane_size));
    std::vector<double> high(static_cast<size_t>(plane_size));
    std::vector<uint8_t> converged(static_cast<size_t>(plane_size), 0);

    // Initialize current stats from total
    std::copy(total_sum, total_sum + plane_size, cur_sum.data());
    std::copy(total_sq, total_sq + plane_size, cur_sq.data());
    std::copy(total_n, total_n + plane_size, cur_n.data());

    // Dtype range for threshold clamping
    constexpr double dtype_min = 0.0;
    constexpr double dtype_max = static_cast<double>(std::numeric_limits<T>::max());

    for (int iter = 0; iter < max_iter; ++iter) {
        // 1. Compute thresholds from current accepted stats.
        // Each idx is independent; pixel-parallel writes do not conflict.
#if defined(_OPENMP) && HNW_ENABLE_OMP_SIMD
        HNW_PRAGMA_OMP_PARALLEL_FOR_SIMD(schedule(static))
#elif defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
        for (ssize_t idx = 0; idx < plane_size; ++idx) {
            if (converged[idx])
                continue;
            const double n = cur_n[idx];
            if (n <= 1.0) {
                converged[idx] = 1;
                continue;
            }
            const double mu = cur_sum[idx] / n;
            const double var = (cur_sq[idx] - cur_sum[idx] * cur_sum[idx] / n) / (n - 1.0);
            const double std_val = std::sqrt(std::fmax(var, 0.0));
            high[idx] = std::fmin(std::floor(mu + std_val * rej_high), dtype_max);
            low[idx] = std::fmax(std::ceil(mu - std_val * rej_low), dtype_min);
        }

        // 2. Rejected accumulators (allocated per iteration to ensure zeroed)
        std::vector<double> rej_sum(static_cast<size_t>(plane_size), 0.0);
        std::vector<double> rej_sq(static_cast<size_t>(plane_size), 0.0);
        std::vector<double> rej_n(static_cast<size_t>(plane_size), 0.0);

        // 3. Scan all frames. Each thread writes only its own rej_* range.
        if (skip_zero_rgb && channels >= 3) {
            const ssize_t spatial = plane_size / channels;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (ssize_t px = 0; px < spatial; ++px) {
                const ssize_t base = px * channels;
                for (ssize_t f = 0; f < n_frames; ++f) {
                    const T* HNW_RESTRICT frame_row = stack + f * plane_size;
                    const uint8_t* HNW_RESTRICT mask_row = mask ? mask + f * plane_size : nullptr;
                    if (is_pixel_zero_rgb_chunk(frame_row, base, channels))
                        continue;
#if defined(HNW_ENABLE_OMP_SIMD) && HNW_ENABLE_OMP_SIMD
#pragma omp simd
#endif
                    for (ssize_t c = 0; c < channels; ++c) {
                        const ssize_t idx = base + c;
                        if (converged[idx])
                            continue;
                        if (mask_row && !mask_row[idx])
                            continue;
                        const double val = static_cast<double>(frame_row[idx]);
                        if (val < low[idx] || val > high[idx]) {
                            rej_sum[idx] += val;
                            rej_sq[idx] += val * val;
                            rej_n[idx] += 1.0;
                        }
                    }
                }
            }
        } else {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (ssize_t idx = 0; idx < plane_size; ++idx) {
                if (converged[idx])
                    continue;
                for (ssize_t f = 0; f < n_frames; ++f) {
                    const T* HNW_RESTRICT frame_row = stack + f * plane_size;
                    const uint8_t* HNW_RESTRICT mask_row = mask ? mask + f * plane_size : nullptr;
                    if (mask_row && !mask_row[idx])
                        continue;
                    const double val = static_cast<double>(frame_row[idx]);
                    if (val < low[idx] || val > high[idx]) {
                        rej_sum[idx] += val;
                        rej_sq[idx] += val * val;
                        rej_n[idx] += 1.0;
                    }
                }
            }
        }

        // 4. Update accepted stats + convergence check
        int changed_count = 0;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) reduction(+ : changed_count)
#endif
        for (ssize_t idx = 0; idx < plane_size; ++idx) {
            if (converged[idx])
                continue;
            const double new_n = total_n[idx] - rej_n[idx];
            const double new_sum = total_sum[idx] - rej_sum[idx];
            const double new_sq = total_sq[idx] - rej_sq[idx];
            if (new_n == cur_n[idx] && new_sum == cur_sum[idx] && new_sq == cur_sq[idx]) {
                converged[idx] = 1;
            } else if (new_n <= 0.0) {
                // All frames rejected — fall back to total stats
                cur_sum[idx] = total_sum[idx];
                cur_sq[idx] = total_sq[idx];
                cur_n[idx] = total_n[idx];
                converged[idx] = 1;
            } else {
                cur_sum[idx] = new_sum;
                cur_sq[idx] = new_sq;
                cur_n[idx] = new_n;
                changed_count += 1;
            }
        }
        if (changed_count == 0)
            break;
    }

    // Output
    std::copy(cur_sum.data(), cur_sum.data() + plane_size, out_sum);
    std::copy(cur_sq.data(), cur_sq.data() + plane_size, out_sq);
    std::copy(cur_n.data(), cur_n.data() + plane_size, out_n);
}

py::tuple sigma_clip_iterative_chunk_dispatch(
    const py::array& stack,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& total_sum,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& total_sq,
    const py::array_t<double, py::array::c_style | py::array::forcecast>& total_n, double rej_high,
    double rej_low, int max_iter, const py::object& mask_obj, bool skip_zero_rgb,
    ssize_t channels) {

    // Validate stack shape: must be 2D (n_frames, plane_size)
    if (stack.ndim() != 2) {
        throw std::invalid_argument(
            "sigma_clip_iterative_chunk: stack must be 2D (n_frames, plane_size)");
    }
    const ssize_t n_frames = stack.shape(0);
    const ssize_t plane_size = stack.shape(1);

    if (n_frames <= 0) {
        throw std::invalid_argument("sigma_clip_iterative_chunk: n_frames must be > 0");
    }
    if (plane_size <= 0) {
        throw std::invalid_argument(
            "sigma_clip_iterative_chunk: stack dimensions must be positive");
    }
    if (n_frames > std::numeric_limits<int>::max() ||
        plane_size > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("sigma_clip_iterative_chunk: stack is too large");
    }
    if (channels <= 0 || channels > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("sigma_clip_iterative_chunk: channels must be positive");
    }
    if (skip_zero_rgb && channels >= 3 && plane_size % channels != 0) {
        throw std::invalid_argument("sigma_clip_iterative_chunk: plane_size must be divisible by "
                                    "channels when skip_zero_rgb is true");
    }
    if (total_sum.size() != plane_size || total_sq.size() != plane_size ||
        total_n.size() != plane_size) {
        throw std::invalid_argument(
            "sigma_clip_iterative_chunk: total stats size must match plane_size");
    }

    // Parse optional mask
    const uint8_t* mask_ptr = nullptr;
    py::array_t<uint8_t, py::array::c_style | py::array::forcecast> mask_arr;
    if (!mask_obj.is_none()) {
        mask_arr = mask_obj.cast<py::array_t<uint8_t, py::array::c_style | py::array::forcecast>>();
        if (mask_arr.ndim() != 2 || mask_arr.shape(0) != n_frames ||
            mask_arr.shape(1) != plane_size) {
            throw std::invalid_argument(
                "sigma_clip_iterative_chunk: mask must have shape (n_frames, plane_size)");
        }
        mask_ptr = static_cast<const uint8_t*>(mask_arr.request().ptr);
    }

    // Allocate output arrays
    py::array_t<double> out_sum({plane_size});
    py::array_t<double> out_sq({plane_size});
    py::array_t<double> out_n({plane_size});

    auto sum_info = total_sum.request();
    auto sq_info = total_sq.request();
    auto n_info = total_n.request();
    auto out_sum_info = out_sum.request();
    auto out_sq_info = out_sq.request();
    auto out_n_info = out_n.request();

    // Dispatch on stack dtype
    if (py::isinstance<py::array_t<uint8_t>>(stack)) {
        auto stack_arr =
            stack.cast<py::array_t<uint8_t, py::array::c_style | py::array::forcecast>>();
        auto stack_info = stack_arr.request();
        py::gil_scoped_release release;
        sigma_clip_iterative_chunk_kernel<uint8_t>(
            static_cast<const uint8_t*>(stack_info.ptr), n_frames, plane_size,
            static_cast<const double*>(sum_info.ptr), static_cast<const double*>(sq_info.ptr),
            static_cast<const double*>(n_info.ptr), rej_high, rej_low, max_iter, mask_ptr,
            static_cast<double*>(out_sum_info.ptr), static_cast<double*>(out_sq_info.ptr),
            static_cast<double*>(out_n_info.ptr), skip_zero_rgb, channels);
    } else if (py::isinstance<py::array_t<uint16_t>>(stack)) {
        auto stack_arr =
            stack.cast<py::array_t<uint16_t, py::array::c_style | py::array::forcecast>>();
        auto stack_info = stack_arr.request();
        py::gil_scoped_release release;
        sigma_clip_iterative_chunk_kernel<uint16_t>(
            static_cast<const uint16_t*>(stack_info.ptr), n_frames, plane_size,
            static_cast<const double*>(sum_info.ptr), static_cast<const double*>(sq_info.ptr),
            static_cast<const double*>(n_info.ptr), rej_high, rej_low, max_iter, mask_ptr,
            static_cast<double*>(out_sum_info.ptr), static_cast<double*>(out_sq_info.ptr),
            static_cast<double*>(out_n_info.ptr), skip_zero_rgb, channels);
    } else {
        throw std::invalid_argument(
            "sigma_clip_iterative_chunk: unsupported stack dtype; expected uint8/uint16");
    }

    return py::make_tuple(out_sum, out_sq, out_n);
}

struct ClipStats {
    double sum, square_sum, count;

    void add(double value) {
        sum += value;
        square_sum += value * value;
        count += 1.0;
    }
};

// Continue clipping only when the accepted set changed and is nonempty.
inline bool update_accepted(const ClipStats& total, const ClipStats& rejected, double& sum,
                            double& square_sum, double& count) {
    const ClipStats next{total.sum - rejected.sum, total.square_sum - rejected.square_sum,
                         total.count - rejected.count};
    if (next.count == count && next.sum == sum && next.square_sum == square_sum) {
        return false;
    }
    const bool all_rejected = next.count <= 0.0;
    const auto& accepted = all_rejected ? total : next;
    sum = accepted.sum;
    square_sum = accepted.square_sum;
    count = accepted.count;
    return !all_rejected;
}

enum class ClipMask { None, Sample, Pixel };

// Both contiguous chunks and independent window frames use the same rejection loop.
// read(frame, offset) returns the RGB samples and matching mask at a tile boundary.
template <typename T, ClipMask Mask, bool SkipZeroRgb, typename Read, typename Write>
void sigma_clip_fused_rgb_tiles(ssize_t n_frames, ssize_t plane_size, double rej_high,
                                double rej_low, int max_iter, Read read, Write write) {
    // A worker keeps all clipping passes for 128 complete RGB pixels in local storage.
    constexpr ssize_t tile_samples = 128 * 3;
    const ssize_t tile_count = (plane_size - 1) / tile_samples + 1;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (ssize_t tile = 0; tile < tile_count; ++tile) {
        const ssize_t offset = tile * tile_samples;
        const ssize_t samples = std::min(tile_samples, plane_size - offset);
        ClipStats total[tile_samples]{};
        ClipStats current[tile_samples];
        ClipStats rejected[tile_samples];
        constexpr int max_sample = std::numeric_limits<T>::max();
        int low[tile_samples], high[tile_samples];
        bool converged[tile_samples]{};

        for (ssize_t f = 0; f < n_frames; ++f) {
            const auto [row, valid] = read(f, offset);
            for (ssize_t pixel = 0; pixel < samples; pixel += 3) {
                if (SkipZeroRgb && (row[pixel] | row[pixel + 1] | row[pixel + 2]) == 0)
                    continue;
                if (Mask == ClipMask::Pixel && !valid[pixel / 3])
                    continue;
                for (ssize_t channel = 0; channel < 3; ++channel) {
                    const auto i = pixel + channel;
                    if (Mask != ClipMask::Sample || valid[i])
                        total[i].add(row[i]);
                }
            }
        }
        std::copy_n(total, samples, current);
        for (int iter = 0; iter < max_iter; ++iter) {
            bool active = false;
            for (ssize_t i = 0; i < samples; ++i) {
                const auto& cur = current[i];
                if (converged[i] || cur.count <= 1.0) {
                    converged[i] = true;
                    // The frame scan then accepts every value for an inactive channel.
                    low[i] = 0;
                    high[i] = max_sample;
                } else {
                    const double mu = cur.sum / cur.count;
                    const double var =
                        (cur.square_sum - cur.sum * cur.sum / cur.count) / (cur.count - 1.0);
                    const double std_val = std::sqrt(std::fmax(var, 0.0));
                    // Thresholds are integral after rounding. Preserve the original fmin/fmax
                    // NaN semantics and allow out-of-range cutoffs to reject every sample.
                    const double hi = std::fmin(std::floor(mu + std_val * rej_high), max_sample);
                    const double lo = std::fmax(std::ceil(mu - std_val * rej_low), 0.0);
                    high[i] = static_cast<int>(std::max(-1.0, hi));
                    low[i] = static_cast<int>(std::min(max_sample + 1.0, lo));
                    active = true;
                }
            }
            if (!active) {
                break;
            }
            std::fill_n(rejected, samples, ClipStats{});
            // Only outliers can change the rejected statistics. Check RGB validity
            // lazily: any nonzero sample already proves its pixel is valid.
            for (ssize_t f = 0; f < n_frames; ++f) {
                const auto [row, valid] = read(f, offset);
                for (ssize_t i = 0; i < samples; ++i) {
                    const int value = row[i];
                    if (value >= low[i] && value <= high[i])
                        continue;
                    if (Mask != ClipMask::None && !valid[Mask == ClipMask::Pixel ? i / 3 : i])
                        continue;
                    if (SkipZeroRgb && value == 0 && is_pixel_zero_rgb_chunk(row, i - i % 3, 3))
                        continue;
                    rejected[i].add(value);
                }
            }
            bool changed = false;
            for (ssize_t i = 0; i < samples; ++i) {
                if (!converged[i]) {
                    auto& cur = current[i];
                    const bool needs_next_pass =
                        update_accepted(total[i], rejected[i], cur.sum, cur.square_sum, cur.count);
                    converged[i] = !needs_next_pass;
                    changed |= needs_next_pass;
                }
            }
            if (!changed) {
                break;
            }
        }
        for (ssize_t i = 0; i < samples; ++i) {
            write(offset + i, current[i]);
        }
    }
}

// --- Fused variant: computes mean FGP internally then iterative clip ---

template <typename T>
void sigma_clip_fused_chunk_kernel(
    const T* HNW_RESTRICT stack, ssize_t n_frames, ssize_t plane_size, double rej_high,
    double rej_low, int max_iter,
    const uint8_t* HNW_RESTRICT mask, // NULL or (n_frames * plane_size)
    double* HNW_RESTRICT out_sum, double* HNW_RESTRICT out_sq, double* HNW_RESTRICT out_n,
    bool skip_zero_rgb = false, ssize_t channels = 1) {

    // Phase 1: Compute total FGP from stack (respecting mask)
    std::vector<double> total_sum(static_cast<size_t>(plane_size), 0.0);
    std::vector<double> total_sq(static_cast<size_t>(plane_size), 0.0);
    std::vector<double> total_n(static_cast<size_t>(plane_size), 0.0);

    if (skip_zero_rgb && channels >= 3) {
        const ssize_t spatial = plane_size / channels;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
        for (ssize_t px = 0; px < spatial; ++px) {
            const ssize_t base = px * channels;
            for (ssize_t f = 0; f < n_frames; ++f) {
                const T* HNW_RESTRICT frame_row = stack + f * plane_size;
                const uint8_t* HNW_RESTRICT mask_row = mask ? mask + f * plane_size : nullptr;
                if (is_pixel_zero_rgb_chunk(frame_row, base, channels))
                    continue;
#if defined(HNW_ENABLE_OMP_SIMD) && HNW_ENABLE_OMP_SIMD
#pragma omp simd
#endif
                for (ssize_t c = 0; c < channels; ++c) {
                    const ssize_t idx = base + c;
                    if (mask_row && !mask_row[idx])
                        continue;
                    const double val = static_cast<double>(frame_row[idx]);
                    total_sum[idx] += val;
                    total_sq[idx] += val * val;
                    total_n[idx] += 1.0;
                }
            }
        }
    } else {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
        for (ssize_t idx = 0; idx < plane_size; ++idx) {
            for (ssize_t f = 0; f < n_frames; ++f) {
                const T* HNW_RESTRICT frame_row = stack + f * plane_size;
                const uint8_t* HNW_RESTRICT mask_row = mask ? mask + f * plane_size : nullptr;
                if (mask_row && !mask_row[idx])
                    continue;
                const double val = static_cast<double>(frame_row[idx]);
                total_sum[idx] += val;
                total_sq[idx] += val * val;
                total_n[idx] += 1.0;
            }
        }
    }

    // Phase 2: Iterative sigma clip (reuse existing kernel logic)
    sigma_clip_iterative_chunk_kernel<T>(
        stack, n_frames, plane_size, total_sum.data(), total_sq.data(), total_n.data(), rej_high,
        rej_low, max_iter, mask, out_sum, out_sq, out_n, skip_zero_rgb, channels);
}

template <typename T>
void run_fused_chunk(const T* stack, ssize_t n_frames, ssize_t plane_size, double rej_high,
                     double rej_low, int max_iter, const uint8_t* mask, double* out_sum,
                     double* out_sq, double* out_n, bool skip_zero_rgb, ssize_t channels) {
    // Bundle windows have explicit validity masks and must include valid black
    // samples. An incomplete flat RGB row is still legal when zero filtering is off.
    if (channels == 3 && plane_size % 3 == 0) {
        const auto read = [=](ssize_t f, ssize_t offset) {
            const auto start = f * plane_size + offset;
            return std::pair{stack + start, mask ? mask + start : nullptr};
        };
        const auto write = [=](ssize_t i, const ClipStats& stats) {
            out_sum[i] = stats.sum;
            out_sq[i] = stats.square_sum;
            out_n[i] = stats.count;
        };
        if (mask && skip_zero_rgb) {
            sigma_clip_fused_rgb_tiles<T, ClipMask::Sample, true>(n_frames, plane_size, rej_high,
                                                                  rej_low, max_iter, read, write);
        } else if (mask) {
            sigma_clip_fused_rgb_tiles<T, ClipMask::Sample, false>(n_frames, plane_size, rej_high,
                                                                   rej_low, max_iter, read, write);
        } else if (skip_zero_rgb) {
            sigma_clip_fused_rgb_tiles<T, ClipMask::None, true>(n_frames, plane_size, rej_high,
                                                                rej_low, max_iter, read, write);
        } else {
            sigma_clip_fused_rgb_tiles<T, ClipMask::None, false>(n_frames, plane_size, rej_high,
                                                                 rej_low, max_iter, read, write);
        }
        return;
    }
    sigma_clip_fused_chunk_kernel(stack, n_frames, plane_size, rej_high, rej_low, max_iter, mask,
                                  out_sum, out_sq, out_n, skip_zero_rgb, channels);
}

template <typename T>
py::array_t<T>
sigma_clip_rgb_window(const std::vector<py::array_t<T, py::array::c_style>>& frames,
                      const std::optional<py::array_t<uint8_t, py::array::c_style>>& masks,
                      double rej_high, double rej_low, int max_iter) {
    if (frames.empty() || frames.size() > std::numeric_limits<int>::max())
        throw std::invalid_argument("sigma_clip_rgb_window: invalid frame count");
    const auto& first = frames.front();
    if (first.ndim() != 3 || first.shape(2) != 3 || first.size() <= 0 ||
        first.size() > std::numeric_limits<int>::max())
        throw std::invalid_argument("sigma_clip_rgb_window: expected nonempty (H,W,3) frames");
    const ssize_t height = first.shape(0), width = first.shape(1), plane_size = first.size();
    const auto n_frames = static_cast<ssize_t>(frames.size());
    std::vector<const T*> data;
    data.reserve(frames.size());
    for (const auto& frame : frames) {
        if (frame.ndim() != 3 || frame.shape(0) != height || frame.shape(1) != width ||
            frame.shape(2) != 3 || reinterpret_cast<uintptr_t>(frame.data()) % alignof(T) != 0)
            throw std::invalid_argument("sigma_clip_rgb_window: expected matching aligned frames");
        data.push_back(frame.data());
    }
    const uint8_t* mask = nullptr;
    ssize_t stride = 0;
    if (masks) {
        if (masks->ndim() == 3 && masks->shape(0) == n_frames && masks->shape(1) == height &&
            masks->shape(2) == width)
            stride = height * width;
        else if (masks->ndim() != 2 || masks->shape(0) != height || masks->shape(1) != width)
            throw std::invalid_argument("sigma_clip_rgb_window: expected (H,W) or (N,H,W) masks");
        mask = masks->data();
    }
    py::array_t<T> result({height, width, ssize_t{3}});
    auto* out = result.mutable_data();
    const auto read = [&](ssize_t f, ssize_t offset) {
        return std::pair{data[f] + offset, mask ? mask + f * stride + offset / 3 : nullptr};
    };
    const auto write = [out](ssize_t i, const ClipStats& stats) {
        // Match FastGaussianParam.rounded_mean, including empty pixels and ties to even.
        out[i] = stats.count ? static_cast<T>(std::nearbyint(stats.sum / stats.count)) : T{0};
    };
    {
        py::gil_scoped_release release;
        if (mask)
            sigma_clip_fused_rgb_tiles<T, ClipMask::Pixel, false>(n_frames, plane_size, rej_high,
                                                                  rej_low, max_iter, read, write);
        else
            sigma_clip_fused_rgb_tiles<T, ClipMask::None, false>(n_frames, plane_size, rej_high,
                                                                 rej_low, max_iter, read, write);
    }
    return result;
}

py::tuple sigma_clip_fused_chunk_dispatch(const py::array& stack, double rej_high, double rej_low,
                                          int max_iter, const py::object& mask_obj,
                                          bool skip_zero_rgb, ssize_t channels) {

    if (stack.ndim() != 2) {
        throw std::invalid_argument(
            "sigma_clip_fused_chunk: stack must be 2D (n_frames, plane_size)");
    }
    const ssize_t n_frames = stack.shape(0);
    const ssize_t plane_size = stack.shape(1);

    if (n_frames <= 0) {
        throw std::invalid_argument("sigma_clip_fused_chunk: n_frames must be > 0");
    }
    if (plane_size <= 0) {
        throw std::invalid_argument("sigma_clip_fused_chunk: stack dimensions must be positive");
    }
    if (n_frames > std::numeric_limits<int>::max() ||
        plane_size > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("sigma_clip_fused_chunk: stack is too large");
    }
    if (channels <= 0 || channels > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("sigma_clip_fused_chunk: channels must be positive");
    }
    if (skip_zero_rgb && channels >= 3 && plane_size % channels != 0) {
        throw std::invalid_argument("sigma_clip_fused_chunk: plane_size must be divisible by "
                                    "channels when skip_zero_rgb is true");
    }

    // Parse optional mask
    const uint8_t* mask_ptr = nullptr;
    py::array_t<uint8_t, py::array::c_style | py::array::forcecast> mask_arr;
    if (!mask_obj.is_none()) {
        mask_arr = mask_obj.cast<py::array_t<uint8_t, py::array::c_style | py::array::forcecast>>();
        if (mask_arr.ndim() != 2 || mask_arr.shape(0) != n_frames ||
            mask_arr.shape(1) != plane_size) {
            throw std::invalid_argument(
                "sigma_clip_fused_chunk: mask must have shape (n_frames, plane_size)");
        }
        mask_ptr = static_cast<const uint8_t*>(mask_arr.request().ptr);
    }

    py::array_t<double> out_sum({plane_size});
    py::array_t<double> out_sq({plane_size});
    py::array_t<double> out_n({plane_size});

    auto out_sum_info = out_sum.request();
    auto out_sq_info = out_sq.request();
    auto out_n_info = out_n.request();

    if (py::isinstance<py::array_t<uint8_t>>(stack)) {
        auto stack_arr =
            stack.cast<py::array_t<uint8_t, py::array::c_style | py::array::forcecast>>();
        auto stack_info = stack_arr.request();
        py::gil_scoped_release release;
        run_fused_chunk<uint8_t>(static_cast<const uint8_t*>(stack_info.ptr), n_frames, plane_size,
                                 rej_high, rej_low, max_iter, mask_ptr,
                                 static_cast<double*>(out_sum_info.ptr),
                                 static_cast<double*>(out_sq_info.ptr),
                                 static_cast<double*>(out_n_info.ptr), skip_zero_rgb, channels);
    } else if (py::isinstance<py::array_t<uint16_t>>(stack)) {
        auto stack_arr =
            stack.cast<py::array_t<uint16_t, py::array::c_style | py::array::forcecast>>();
        auto stack_info = stack_arr.request();
        py::gil_scoped_release release;
        run_fused_chunk<uint16_t>(static_cast<const uint16_t*>(stack_info.ptr), n_frames,
                                  plane_size, rej_high, rej_low, max_iter, mask_ptr,
                                  static_cast<double*>(out_sum_info.ptr),
                                  static_cast<double*>(out_sq_info.ptr),
                                  static_cast<double*>(out_n_info.ptr), skip_zero_rgb, channels);
    } else {
        throw std::invalid_argument(
            "sigma_clip_fused_chunk: unsupported stack dtype; expected uint8/uint16");
    }

    return py::make_tuple(out_sum, out_sq, out_n);
}

} // namespace

void bind_sigma_clip_chunk_ops(py::module_& m) {
    m.def("sigma_clip_rgb_window", &sigma_clip_rgb_window<uint8_t>, py::arg("frames").noconvert(),
          py::arg("masks").noconvert(), py::arg("rej_high"), py::arg("rej_low"),
          py::arg("max_iter"));
    m.def("sigma_clip_rgb_window", &sigma_clip_rgb_window<uint16_t>, py::arg("frames").noconvert(),
          py::arg("masks").noconvert(), py::arg("rej_high"), py::arg("rej_low"),
          py::arg("max_iter"));
    m.def("sigma_clip_iterative_chunk", &sigma_clip_iterative_chunk_dispatch, py::arg("stack"),
          py::arg("total_sum"), py::arg("total_sq"), py::arg("total_n"), py::arg("rej_high"),
          py::arg("rej_low"), py::arg("max_iter"), py::arg("mask") = py::none(),
          py::arg("skip_zero_rgb") = false, py::arg("channels") = static_cast<ssize_t>(1),
          "Iterative sigma clipping on a chunk stack. Returns (accepted_sum, accepted_sq, "
          "accepted_n).");

    m.def("sigma_clip_fused_chunk", &sigma_clip_fused_chunk_dispatch, py::arg("stack"),
          py::arg("rej_high"), py::arg("rej_low"), py::arg("max_iter"),
          py::arg("mask") = py::none(), py::arg("skip_zero_rgb") = false,
          py::arg("channels") = static_cast<ssize_t>(1),
          "Fused mean + iterative sigma clipping on a chunk stack. Returns (accepted_sum, "
          "accepted_sq, accepted_n).");
}
