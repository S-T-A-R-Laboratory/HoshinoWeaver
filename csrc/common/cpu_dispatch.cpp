#include "cpu_dispatch.h"

#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

namespace hnw::cpu {
namespace {

bool has_avx2() {
#if defined(_MSC_VER) && defined(_M_X64)
    int regs[4];
    __cpuid(regs, 0);
    if (regs[0] < 7)
        return false;
    __cpuidex(regs, 1, 0);
    constexpr int osxsave_avx = (1 << 27) | (1 << 28);
    if ((regs[2] & osxsave_avx) != osxsave_avx || (_xgetbv(0) & 6) != 6)
        return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#elif defined(__x86_64__)
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}

} // namespace

const Isa& avx2() {
    static const Isa isa{"avx2", has_avx2()};
    return isa;
}

} // namespace hnw::cpu
