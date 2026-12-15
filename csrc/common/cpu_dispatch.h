#pragma once

#include <initializer_list>

namespace hnw::cpu {

struct Isa {
    const char* name;
    bool available;
};

inline constexpr Isa generic{"generic", true};

// The probe and its cache live in a baseline translation unit.
const Isa& avx2();

#if defined(__aarch64__) && defined(__ARM_NEON)
inline constexpr Isa neon{"neon", true};
#endif

// Construct once per kernel. Declaration order is the kernel's preference.
// Only the two callable entries survive resolution, with no runtime registry.
template <typename Fn> class Dispatch {
public:
    struct Kernel {
        Isa isa;
        Fn run;
    };

    constexpr Dispatch(Fn baseline, std::initializer_list<Kernel> candidates)
        : baseline_{generic, baseline}, preferred_(baseline_) {
        for (const auto& candidate : candidates) {
            if (candidate.isa.available) {
                preferred_ = candidate;
                break;
            }
        }
    }

    constexpr Kernel select(bool force_generic = false) const {
        return force_generic ? baseline_ : preferred_;
    }

private:
    Kernel baseline_;
    Kernel preferred_;
};

} // namespace hnw::cpu
