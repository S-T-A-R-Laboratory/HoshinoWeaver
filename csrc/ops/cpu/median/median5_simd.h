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

struct Median5Input {
    const uint16_t* frames[5];
    const uint8_t* masks; // nullptr means all valid
    int64_t mask_stride;  // zero for one shared spatial mask
};

#if defined(HNW_CPU_AVX2) || (defined(__aarch64__) && defined(__ARM_NEON))
// [begin, end) contains complete 16-pixel tiles.
void median5_rgb_tiles(const Median5Input& input, uint16_t* out, int64_t begin, int64_t end);
#endif
} // namespace hnw::cpu
