#pragma once

#include <stdint.h>

namespace hnw::cpu {

// Shared five-input sorting network for scalar samples and SIMD vectors.
template <typename T, typename Order> inline void sort5(T& a, T& b, T& c, T& d, T& e, Order order) {
    order(a, b);
    order(d, e);
    order(c, e);
    order(c, d);
    order(b, e);
    order(a, d);
    order(a, c);
    order(b, d);
    order(b, c);
}

#if defined(HNW_CPU_AVX2) || (defined(__aarch64__) && defined(__ARM_NEON))
// One or more complete 16-pixel tiles. The frame stride is measured in pixels.
void median5_rgb_tiles(const uint16_t* stack, const uint8_t* masks, uint16_t* out, int64_t stride,
                       int64_t pixels);
#endif
} // namespace hnw::cpu
