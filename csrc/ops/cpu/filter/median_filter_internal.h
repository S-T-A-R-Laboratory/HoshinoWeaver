#pragma once

#include "common/cpu_compat.h"
#include "common/median_histogram.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace hnw::cpu {

inline ssize_t clamp_median_index(ssize_t value, ssize_t low, ssize_t high) {
    return std::max(low, std::min(value, high));
}

// Each bucket counts at most 13 * 13 samples. Descend one nibble at a time.
struct MedianHistogram13x13 {
    static constexpr ssize_t SIZE = 13;
    std::array<uint8_t, 16> high;
    std::array<uint8_t, 256> high_byte;
    std::array<uint8_t, 4096> high_twelve;
    std::vector<uint8_t> fine;

    MedianHistogram13x13() : fine(65536) {}

    void clear() {
        high.fill(0);
        high_byte.fill(0);
        high_twelve.fill(0);
        std::fill(fine.begin(), fine.end(), 0);
    }

    template <int Delta> void update(uint16_t value) {
        high[value >> 12] += Delta;
        high_byte[value >> 8] += Delta;
        high_twelve[value >> 4] += Delta;
        fine[value] += Delta;
    }

    static unsigned select_digit(const uint8_t* bins, unsigned& rank) {
        for (unsigned digit = 0; digit < 15; ++digit) {
            if (rank <= bins[digit]) {
                return digit;
            }
            rank -= bins[digit];
        }
        return 15;
    }

    uint16_t median() const {
        unsigned rank = SIZE * SIZE / 2 + 1;
        unsigned prefix = select_digit(high.data(), rank);
        prefix = prefix * 16 + select_digit(high_byte.data() + prefix * 16, rank);
        prefix = prefix * 16 + select_digit(high_twelve.data() + prefix * 16, rank);
        return static_cast<uint16_t>(prefix * 16 + select_digit(fine.data() + prefix * 16, rank));
    }
};

inline void median_filter_gray_u16_13x13(const uint16_t* input, uint16_t* output, ssize_t h,
                                         ssize_t w) {
    constexpr ssize_t size = MedianHistogram13x13::SIZE;
    constexpr ssize_t radius = size / 2;
#if defined(_OPENMP)
#pragma omp parallel
#endif
    {
        MedianHistogram13x13 hist;
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
        for (ssize_t y = 0; y < h; ++y) {
            hist.clear();
            std::array<const uint16_t*, size> rows;
            for (ssize_t i = 0; i < size; ++i) {
                const auto* row = input + clamp_median_index(y + i - radius, 0, h - 1) * w;
                rows[i] = row;
                for (ssize_t dx = -radius; dx <= radius; ++dx) {
                    hist.update<1>(row[clamp_median_index(dx, 0, w - 1)]);
                }
            }
            auto* dst = output + y * w;
            dst[0] = hist.median();
            for (ssize_t x = 1; x < w; ++x) {
                const auto left = std::max<ssize_t>(0, x - radius - 1);
                const auto right = std::min(w - 1, x + radius);
                for (const auto* row : rows) {
                    hist.update<-1>(row[left]);
                    hist.update<1>(row[right]);
                }
                dst[x] = hist.median();
            }
        }
    }
}

template <typename T>
inline T load_median_pixel(const T* HNW_RESTRICT input, ssize_t h, ssize_t w, ssize_t channels,
                           ssize_t y, ssize_t x, ssize_t c) {
    const ssize_t yy = clamp_median_index(y, 0, h - 1);
    const ssize_t xx = clamp_median_index(x, 0, w - 1);
    return input[(yy * w + xx) * channels + c];
}

template <typename T>
void median_filter_2d_kernel(const T* HNW_RESTRICT input, T* HNW_RESTRICT output, ssize_t h,
                             ssize_t w, ssize_t channels, ssize_t ksize) {
    if constexpr (std::is_same_v<T, uint16_t>) {
        if (channels == 1 && ksize == MedianHistogram13x13::SIZE) {
            median_filter_gray_u16_13x13(input, output, h, w);
            return;
        }
    }
    const ssize_t radius = ksize / 2;
    const uint64_t window_area = static_cast<uint64_t>(ksize) * static_cast<uint64_t>(ksize);
    const uint32_t target_rank = static_cast<uint32_t>(window_area / 2 + 1);
    const ssize_t task_count = h * channels;

#if defined(_OPENMP)
#pragma omp parallel
    {
        MedianHistogram<T> hist;
#pragma omp for schedule(static)
        for (ssize_t task = 0; task < task_count; ++task) {
            const ssize_t y = task / channels;
            const ssize_t c = task % channels;
            const auto at = [&](int64_t yy, int64_t xx) {
                return load_median_pixel(input, h, w, channels, static_cast<ssize_t>(yy),
                                         static_cast<ssize_t>(xx), c);
            };
            build_median_histogram_for_row(hist, at, y, radius);
            for (ssize_t x = 0; x < w; ++x) {
                output[(y * w + x) * channels + c] = hist.median(target_rank);
                if (x + 1 < w) {
                    slide_median_histogram_right(hist, at, y, x, radius);
                }
            }
        }
    }
#else
    MedianHistogram<T> hist;
    for (ssize_t task = 0; task < task_count; ++task) {
        const ssize_t y = task / channels;
        const ssize_t c = task % channels;
        const auto at = [&](int64_t yy, int64_t xx) {
            return load_median_pixel(input, h, w, channels, static_cast<ssize_t>(yy),
                                     static_cast<ssize_t>(xx), c);
        };
        build_median_histogram_for_row(hist, at, y, radius);
        for (ssize_t x = 0; x < w; ++x) {
            output[(y * w + x) * channels + c] = hist.median(target_rank);
            if (x + 1 < w) {
                slide_median_histogram_right(hist, at, y, x, radius);
            }
        }
    }
#endif
}

} // namespace hnw::cpu
