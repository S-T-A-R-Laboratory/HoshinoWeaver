#include "common/cpu_compat.h"
#include "common/rgb_window.h"
#include "median5_simd.h"
#include "median_ops.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace {

constexpr int tile_pixels = 128;
constexpr int max_frames = 9;

// Compare whole planes so the compiler can vectorize across consecutive RGB samples.
template <typename T> void order_planes(T* HNW_RESTRICT a, T* HNW_RESTRICT b, int size) {
    for (int i = 0; i < size; ++i) {
        const T low = std::min(a[i], b[i]);
        b[i] = std::max(a[i], b[i]);
        a[i] = low;
    }
}

template <typename T>
void median_tile(const T* const* frames, int n, const uint8_t* masks, ssize_t stride, T* out,
                 ssize_t start, int pixels) {
    constexpr T fill = std::numeric_limits<T>::max();
    alignas(64) T planes[max_frames][3 * tile_pixels];
    uint8_t counts[tile_pixels]{};
    const int size = 3 * pixels;
    for (int f = 0; f < n; ++f) {
        const T* src = frames[f] + 3 * start;
        if (!stride) {
            std::copy_n(src, size, planes[f]);
            continue;
        }
        const auto* valid = masks + f * stride + start;
        for (int p = 0; p < pixels; ++p) {
            const bool keep = valid[p] != 0;
            counts[p] += keep;
            for (int c = 3 * p; c < 3 * p + 3; ++c)
                planes[f][c] = keep ? src[c] : fill;
        }
    }

    // Start with the existing five-input network, then insert any remaining planes.
    const auto order = [size](T* a, T* b) { order_planes(a, b, size); };
    if (n >= 5)
        hnw::cpu::sort5(planes[0], planes[1], planes[2], planes[3], planes[4], order);
    for (int i = n >= 5 ? 5 : 1; i < n; ++i)
        for (int j = i; j > 0; --j)
            order(planes[j - 1], planes[j]);

    for (int p = 0; p < pixels; ++p) {
        // A shared mask admits all frames or none, so it only affects the output.
        const int count = stride ? counts[p] : (!masks || masks[start + p] ? n : 0);
        T* dst = out + 3 * (start + p);
        if (!count) {
            std::fill_n(dst, 3, fill);
            continue;
        }
        const T* low = planes[(count - 1) / 2] + 3 * p;
        const T* high = planes[count / 2] + 3 * p;
        for (int c = 0; c < 3; ++c)
            dst[c] = static_cast<T>((static_cast<unsigned>(low[c]) + high[c]) / 2);
    }
}

template <typename T>
py::array_t<T> masked_median_rgb_window(const hnw::RgbFrames<T>& frames,
                                        const hnw::SpatialMasks& masks) {
    if (frames.size() < 2 || frames.size() > max_frames)
        throw std::invalid_argument("masked_median_rgb_window: expected 2 to 9 frames");
    return hnw::reduce_rgb_window(
        frames, masks,
        [](const auto& data, const uint8_t* mask, ssize_t stride, ssize_t samples, T* out) {
            const ssize_t pixels = samples / 3;
            const int n = static_cast<int>(data.size());
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (pixels >= 65536)
#endif
            for (ssize_t start = 0; start < pixels; start += tile_pixels) {
                const int size = static_cast<int>(std::min<ssize_t>(pixels - start, tile_pixels));
                median_tile(data.data(), n, mask, stride, out, start, size);
            }
        });
}
} // namespace

void bind_median_window(py::module_& m) {
    m.def("masked_median_rgb_window", &masked_median_rgb_window<uint8_t>,
          py::arg("frames").noconvert(), py::arg("masks").noconvert());
    m.def("masked_median_rgb_window", &masked_median_rgb_window<uint16_t>,
          py::arg("frames").noconvert(), py::arg("masks").noconvert());
}
