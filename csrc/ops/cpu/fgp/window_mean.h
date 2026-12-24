#pragma once

#include "common/compat.h"

#include <cstdint>
#include <vector>

namespace hnw::cpu {

// Integer quotient with ties to even, matching np.rint(sum / count).
inline uint32_t rounded_mean(uint32_t sum, uint32_t count) {
    const auto q = sum / count;
    const auto twice = 2 * (sum % count);
    return q + (twice > count || (twice == count && (q & 1)));
}

// A rolling sum includes all pixels, even when the output mask hides them.
// In a fresh reduction the masks may instead differ between frames.
template <typename T, typename Sum = uint32_t>
void rgb_mean(const std::vector<const T*>& added, const uint8_t* mask, ssize_t mask_stride,
              ssize_t pixels, T* out, Sum* total = nullptr,
              const std::vector<const T*>& removed = {}, uint32_t count = 0) {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) if (pixels >= 16384)
#endif
    for (ssize_t p = 0; p < pixels; ++p) {
        const auto i = 3 * p;
        uint32_t r = 0, g = 0, b = 0;
        uint32_t n = 0;
        if (total) {
            r = total[i];
            g = total[i + 1];
            b = total[i + 2];
            for (const auto* frame : removed) {
                r -= frame[i];
                g -= frame[i + 1];
                b -= frame[i + 2];
            }
        }
        for (size_t f = 0; f < added.size(); ++f) {
            if (mask_stride && !mask[f * mask_stride + p])
                continue;
            const auto* frame = added[f];
            r += frame[i];
            g += frame[i + 1];
            b += frame[i + 2];
            ++n;
        }
        if (total) {
            total[i] = static_cast<Sum>(r);
            total[i + 1] = static_cast<Sum>(g);
            total[i + 2] = static_cast<Sum>(b);
            n = count;
        }
        if (!n || (mask && !mask_stride && !mask[p])) {
            out[i] = out[i + 1] = out[i + 2] = 0;
        } else {
            out[i] = static_cast<T>(rounded_mean(r, n));
            out[i + 1] = static_cast<T>(rounded_mean(g, n));
            out[i + 2] = static_cast<T>(rounded_mean(b, n));
        }
    }
}
} // namespace hnw::cpu
