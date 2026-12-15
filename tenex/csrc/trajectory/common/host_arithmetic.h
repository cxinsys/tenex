// Floating-point control state of the host threads of the trajectory modules.
//
// The host results assume the default state: round to nearest, subnormal inputs and results
// kept (no flush-to-zero, no denormals-are-zero) and, where the x87 unit computes the
// binary80 sums, 64-bit precision control with round to nearest. A thread keeps the state it
// was created with, so a worker thread of a pool can carry another state than the thread
// that calls it.
//
// HostArithmeticScope sets the default state on the current thread and restores the previous
// state when it goes out of scope. Exception masks and sticky flags are left as they are.
// An entry point holds one on the calling thread, and every parallel region holds one on
// each of its threads, so that an item gets the same arithmetic on every thread.
// host_arithmetic_is_default() reads the state of the current thread.
#pragma once

#include <cfenv>

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64)
#include <xmmintrin.h>
#define TNX_TRAJ_HOST_MXCSR 1
#endif
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#define TNX_TRAJ_HOST_X87 1
#endif

namespace tnx_traj {

inline bool host_arithmetic_is_default() {
#if defined(TNX_TRAJ_HOST_MXCSR)
    if ((_mm_getcsr() & 0xE040u) != 0) return false;
#endif
#if defined(TNX_TRAJ_HOST_X87)
    unsigned short x87 = 0;
    __asm__ __volatile__("fnstcw %0" : "=m"(x87));
    if ((x87 & 0x0F00u) != 0x0300u) return false;
#endif
#if !defined(TNX_TRAJ_HOST_MXCSR) && !defined(TNX_TRAJ_HOST_X87)
    if (std::fegetround() != FE_TONEAREST) return false;
#endif
    return true;
}

class HostArithmeticScope {
public:
    HostArithmeticScope() {
#if defined(TNX_TRAJ_HOST_MXCSR)
        // SSE: rounding control (0x6000), flush-to-zero (0x8000), denormals-are-zero (0x0040).
        saved_mxcsr_ = _mm_getcsr();
        const unsigned int mxcsr = saved_mxcsr_ & ~0xE040u;
        if (mxcsr != saved_mxcsr_) _mm_setcsr(mxcsr);
#endif
#if defined(TNX_TRAJ_HOST_X87)
        // x87: precision control 64-bit (0x0300), rounding control nearest (0x0C00 clear).
        __asm__ __volatile__("fnstcw %0" : "=m"(saved_x87_));
        const unsigned short x87 = static_cast<unsigned short>((saved_x87_ & ~0x0F00u) | 0x0300u);
        if (x87 != saved_x87_) __asm__ __volatile__("fldcw %0" : : "m"(x87));
#endif
#if !defined(TNX_TRAJ_HOST_MXCSR) && !defined(TNX_TRAJ_HOST_X87)
        saved_rounding_ = std::fegetround();
        if (saved_rounding_ != FE_TONEAREST) std::fesetround(FE_TONEAREST);
#endif
    }
    ~HostArithmeticScope() {
#if defined(TNX_TRAJ_HOST_MXCSR)
        // The sticky flags raised inside the scope are kept, as without the scope.
        const unsigned int now = _mm_getcsr();
        const unsigned int mxcsr = (now & ~0xE040u) | (saved_mxcsr_ & 0xE040u);
        if (mxcsr != now) _mm_setcsr(mxcsr);
#endif
#if defined(TNX_TRAJ_HOST_X87)
        unsigned short now_x87 = 0;
        __asm__ __volatile__("fnstcw %0" : "=m"(now_x87));
        if (now_x87 != saved_x87_) __asm__ __volatile__("fldcw %0" : : "m"(saved_x87_));
#endif
#if !defined(TNX_TRAJ_HOST_MXCSR) && !defined(TNX_TRAJ_HOST_X87)
        if (saved_rounding_ != FE_TONEAREST) std::fesetround(saved_rounding_);
#endif
    }
    HostArithmeticScope(const HostArithmeticScope&) = delete;
    HostArithmeticScope& operator=(const HostArithmeticScope&) = delete;

private:
#if defined(TNX_TRAJ_HOST_MXCSR)
    unsigned int saved_mxcsr_ = 0;
#endif
#if defined(TNX_TRAJ_HOST_X87)
    unsigned short saved_x87_ = 0;
#endif
#if !defined(TNX_TRAJ_HOST_MXCSR) && !defined(TNX_TRAJ_HOST_X87)
    int saved_rounding_ = FE_TONEAREST;
#endif
};

}  // namespace tnx_traj
