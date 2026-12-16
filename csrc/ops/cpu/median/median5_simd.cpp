#include "median5_simd.h"

#if defined(HNW_CPU_AVX2)
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#if defined(HNW_CPU_AVX2) || (defined(__aarch64__) && defined(__ARM_NEON))
namespace hnw::cpu {
namespace {

// A tile contains 16 spatial mask bytes and 48 interleaved RGB samples.
// Map each consecutive vector of samples back to its spatial mask entries.
struct RgbIndices {
    uint8_t data[48]{};
    constexpr RgbIndices() {
        for (int i = 0; i < 48; ++i)
            data[i] = static_cast<uint8_t>(i / 3);
    }
};
constexpr RgbIndices indices;

#if defined(HNW_CPU_AVX2)
using Mask = __m128i;
using Samples = __m256i;

inline Mask load_mask(const uint8_t* p) {
    return _mm_min_epu8(_mm_loadu_si128(reinterpret_cast<const Mask*>(p)), _mm_set1_epi8(1));
}
inline Mask add(Mask a, Mask b) {
    return _mm_add_epi8(a, b);
}
inline bool all_valid(Mask count) {
    return _mm_movemask_epi8(_mm_cmpeq_epi8(count, _mm_set1_epi8(5))) == 0xffff;
}
inline Samples expand(Mask v, int i) {
    const auto shuffle = _mm_loadu_si128(reinterpret_cast<const Mask*>(indices.data + i));
    return _mm256_cvtepu8_epi16(_mm_shuffle_epi8(v, shuffle));
}
inline Samples load(const uint16_t* p) {
    return _mm256_loadu_si256(reinterpret_cast<const Samples*>(p));
}
inline void store(uint16_t* p, Samples v) {
    _mm256_storeu_si256(reinterpret_cast<Samples*>(p), v);
}
inline Samples lower(Samples a, Samples b) {
    return _mm256_min_epu16(a, b);
}
inline Samples upper(Samples a, Samples b) {
    return _mm256_max_epu16(a, b);
}
inline Samples equals(Samples v, int n) {
    return _mm256_cmpeq_epi16(v, _mm256_set1_epi16(n));
}
inline Samples select(Samples cond, Samples yes, Samples no) {
    return _mm256_blendv_epi8(no, yes, cond);
}
inline Samples fill() {
    return _mm256_set1_epi16(-1);
}
inline Samples average(Samples a, Samples b) {
    // PAVGW rounds up. Integer medians truncate the widened sum divided by two.
    const auto odd = _mm256_and_si256(_mm256_xor_si256(a, b), _mm256_set1_epi16(1));
    return _mm256_sub_epi16(_mm256_avg_epu16(a, b), odd);
}
#else
using Mask = uint8x16_t;
using Samples = uint16x8_t;

inline Mask load_mask(const uint8_t* p) {
    return vminq_u8(vld1q_u8(p), vdupq_n_u8(1));
}
inline Mask add(Mask a, Mask b) {
    return vaddq_u8(a, b);
}
inline bool all_valid(Mask count) {
    return vminvq_u8(count) == 5;
}
inline Samples expand(Mask v, int i) {
    return vmovl_u8(vqtbl1_u8(v, vld1_u8(indices.data + i)));
}
inline Samples load(const uint16_t* p) {
    return vld1q_u16(p);
}
inline void store(uint16_t* p, Samples v) {
    vst1q_u16(p, v);
}
inline Samples lower(Samples a, Samples b) {
    return vminq_u16(a, b);
}
inline Samples upper(Samples a, Samples b) {
    return vmaxq_u16(a, b);
}
inline Samples equals(Samples v, int n) {
    return vceqq_u16(v, vdupq_n_u16(n));
}
inline Samples select(Samples cond, Samples yes, Samples no) {
    return vbslq_u16(cond, yes, no);
}
inline Samples fill() {
    return vdupq_n_u16(UINT16_MAX);
}
inline Samples average(Samples a, Samples b) {
    return vhaddq_u16(a, b);
}
#endif

inline Samples median5(Samples a, Samples b, Samples c, Samples d, Samples e) {
    // Drop the outer extremes of the first four, then take the median of three.
    const auto x = upper(lower(a, b), lower(c, d));
    const auto y = lower(upper(a, b), upper(c, d));
    return upper(lower(x, y), lower(upper(x, y), e));
}

inline void order_pair(Samples& a, Samples& b) {
    const auto first = lower(a, b);
    b = upper(a, b);
    a = first;
}

inline Samples masked_median(Samples a, Samples b, Samples c, Samples d, Samples e, Samples count) {
    // Sort five samples in each lane. Invalid samples were replaced by UINT16_MAX,
    // so only the three lowest ranks can contribute, even with saturated pixels.
    sort5(a, b, c, d, e, order_pair);
    auto result = select(equals(count, 1), a, fill());
    result = select(equals(count, 2), average(a, b), result);
    result = select(equals(count, 3), b, result);
    result = select(equals(count, 4), average(b, c), result);
    return select(equals(count, 5), c, result);
}

} // namespace

void median5_rgb_tiles(const Median5Input& input, uint16_t* out, int64_t begin, int64_t end) {
    constexpr int lanes = sizeof(Samples) / sizeof(uint16_t);
    const auto stride = input.mask_stride;
    for (int64_t p = begin; p < end; p += 16) {
        const auto read = [&](int frame, int i) { return load(input.frames[frame] + 3 * p + i); };
        const auto median = [&](int i) {
            return median5(read(0, i), read(1, i), read(2, i), read(3, i), read(4, i));
        };
        auto* dst = out + 3 * p;
        if (stride == 0) {
            // A shared mask admits either all five samples or none at each pixel.
            for (int i = 0; i < 48; i += lanes) {
                auto value = median(i);
                if (input.masks)
                    value = select(equals(expand(load_mask(input.masks + p), i), 0), fill(), value);
                store(dst + i, value);
            }
            continue;
        }
        const auto* masks = input.masks + p;
        const Mask a = load_mask(masks), b = load_mask(masks + stride);
        const Mask c = load_mask(masks + 2 * stride), d = load_mask(masks + 3 * stride);
        const Mask e = load_mask(masks + 4 * stride);
        const Mask count = add(add(a, b), add(add(c, d), e));
        if (all_valid(count)) {
            for (int i = 0; i < 48; i += lanes)
                store(dst + i, median(i));
        } else {
            for (int i = 0; i < 48; i += lanes) {
                const auto sample = [&](int frame, Mask valid) {
                    return select(equals(expand(valid, i), 0), fill(), read(frame, i));
                };
                store(dst + i, masked_median(sample(0, a), sample(1, b), sample(2, c), sample(3, d),
                                             sample(4, e), expand(count, i)));
            }
        }
    }
}
} // namespace hnw::cpu
#endif
