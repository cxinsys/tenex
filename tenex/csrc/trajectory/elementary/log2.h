/*
 * The base-2 logarithm log2 whose results equal bit for bit those of the C math library of the
 * reference platform (libm 2.39, x86-64 Linux), in its two variants (elementary.h):
 *   fused = true   the results on a CPU with fused multiply-add,
 *   fused = false  the results on a CPU without fused multiply-add.
 * Host and CUDA device; header-only.
 *
 * Port of the Arm Optimized Routines function in math/log2.c with the data of math/log2_data.c,
 * commit 59afb6fed4275e2fc249df49fce43ee5e75af178 of https://github.com/ARM-software/optimized-routines
 * (log2.c sha256 68c786dbcff4206827c29196ae967f6bbf0789746be1d1c75d2f29e7802ef836,
 *  log2_data.c sha256 8cd9ec47b8699831c882705b78257fedd3b22476db305f82676df1c5ca1cc1a3).
 * The fused variant is the build with fused multiply-add (HAVE_FAST_FMA and the contraction of the
 * compiler, -O2 -mfma): its explicit fma calls and the products that the compiler fuses into
 * multiply-adds are written out with fma(), every other operation is rounded on its own. The
 * unfused variant keeps the source order of the build without fused multiply-add, one rounding
 * per operation.
 *
 *   Copyright (c) 2018-2025, Arm Limited.
 *   SPDX-License-Identifier: MIT OR Apache-2.0 WITH LLVM-exception
 *   TENEX uses this code under the MIT license:
 *
 *   Permission is hereby granted, free of charge, to any person obtaining a copy
 *   of this software and associated documentation files (the "Software"), to deal
 *   in the Software without restriction, including without limitation the rights
 *   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 *   copies of the Software, and to permit persons to whom the Software is
 *   furnished to do so, subject to the following conditions:
 *
 *   The above copyright notice and this permission notice shall be included in all
 *   copies or substantial portions of the Software.
 *
 *   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 *   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 *   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 *   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 *   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 *   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 *   SOFTWARE.
 *
 * Special values follow the reference library on x86-64: log2(+-0) = -inf, log2(+inf) = +inf,
 * log2(1) = +0, an input NaN is returned quieted with its sign and payload, and a negative
 * non-NaN input returns the x86 default NaN fff8000000000000. Build requirements as elementary.h.
 */
#pragma once

#include <cstdint>

#include "elementary.h"

namespace tnx_traj {
namespace elem {

TNX_TRAJ_HD double log2_ref(double x, bool fused);

namespace k {
// math/log2_data.c (N = 64, polynomial orders 7 and 11).
constexpr int log2_bits = 6;
constexpr double log2_invln2_hi = 0x1.7154765200000p+0;
constexpr double log2_invln2_lo = 0x1.705fc2eefa200p-33;
// poly (A[0..5]) for |x - 1| beyond the near-one interval
constexpr double log2_a0 = -0x1.71547652b8339p-1;
constexpr double log2_a1 = 0x1.ec709dc3a04bep-2;
constexpr double log2_a2 = -0x1.7154764702ffbp-2;
constexpr double log2_a3 = 0x1.2776c50034c48p-2;
constexpr double log2_a4 = -0x1.ec7b328ea92bcp-3;
constexpr double log2_a5 = 0x1.a6225e117f92ep-3;
// poly1 (B[0..9]) for x near 1
constexpr double log2_b0 = -0x1.71547652b82fep-1;
constexpr double log2_b1 = 0x1.ec709dc3a03f7p-2;
constexpr double log2_b2 = -0x1.71547652b7c3fp-2;
constexpr double log2_b3 = 0x1.2776c50f05be4p-2;
constexpr double log2_b4 = -0x1.ec709dd768fe5p-3;
constexpr double log2_b5 = 0x1.a61761ec4e736p-3;
constexpr double log2_b6 = -0x1.7153fbc64a79bp-3;
constexpr double log2_b7 = 0x1.484d154f01b4ap-3;
constexpr double log2_b8 = -0x1.289e4a72c383cp-3;
constexpr double log2_b9 = 0x1.0b32f285aee66p-3;
}  // namespace k

// tab: invc, logc of the 64 subintervals; tab2: chi, clo (used by the unfused variant).
#define TNX_TRAJ_ELEM_LOG2_TABLE_INIT { \
    0x1.724286bb1acf8p+0, -0x1.1095feecdb000p-1, 0x1.6e1f766d2cca1p+0, -0x1.08494bd76d000p-1, \
    0x1.6a13d0e30d48ap+0, -0x1.00143aee8f800p-1, 0x1.661ec32d06c85p+0, -0x1.efec5360b4000p-2, \
    0x1.623fa951198f8p+0, -0x1.dfdd91ab7e000p-2, 0x1.5e75ba4cf026cp+0, -0x1.cffae0cc79000p-2, \
    0x1.5ac055a214fb8p+0, -0x1.c043811fda000p-2, 0x1.571ed0f166e1ep+0, -0x1.b0b67323ae000p-2, \
    0x1.53909590bf835p+0, -0x1.a152f5a2db000p-2, 0x1.5014fed61adddp+0, -0x1.9217f5af86000p-2, \
    0x1.4cab88e487bd0p+0, -0x1.8304db0719000p-2, 0x1.49539b4334feep+0, -0x1.74189f9a9e000p-2, \
    0x1.460cbdfafd569p+0, -0x1.6552bb5199000p-2, 0x1.42d664ee4b953p+0, -0x1.56b23a29b1000p-2, \
    0x1.3fb01111dd8a6p+0, -0x1.483650f5fa000p-2, 0x1.3c995b70c5836p+0, -0x1.39de937f6a000p-2, \
    0x1.3991c4ab6fd4ap+0, -0x1.2baa1538d6000p-2, 0x1.3698e0ce099b5p+0, -0x1.1d98340ca4000p-2, \
    0x1.33ae48213e7b2p+0, -0x1.0fa853a40e000p-2, 0x1.30d191985bdb1p+0, -0x1.01d9c32e73000p-2, \
    0x1.2e025cab271d7p+0, -0x1.e857da2fa6000p-3, 0x1.2b404cf13cd82p+0, -0x1.cd3c8633d8000p-3, \
    0x1.288b02c7ccb50p+0, -0x1.b26034c14a000p-3, 0x1.25e2263944de5p+0, -0x1.97c1c2f4fe000p-3, \
    0x1.234563d8615b1p+0, -0x1.7d6023f800000p-3, 0x1.20b46e33eaf38p+0, -0x1.633a71a05e000p-3, \
    0x1.1e2eefdcda3ddp+0, -0x1.494f5e9570000p-3, 0x1.1bb4a580b3930p+0, -0x1.2f9e424e0a000p-3, \
    0x1.19453847f2200p+0, -0x1.162595afdc000p-3, 0x1.16e06c0d5d73cp+0, -0x1.f9c9a75bd8000p-4, \
    0x1.1485f47b7e4c2p+0, -0x1.c7b575bf9c000p-4, 0x1.12358ad0085d1p+0, -0x1.960c60ff48000p-4, \
    0x1.0fef00f532227p+0, -0x1.64ce247b60000p-4, 0x1.0db2077d03a8fp+0, -0x1.33f78b2014000p-4, \
    0x1.0b7e6d65980d9p+0, -0x1.0387d1a42c000p-4, 0x1.0953efe7b408dp+0, -0x1.a6f9208b50000p-5, \
    0x1.07325cac53b83p+0, -0x1.47a954f770000p-5, 0x1.05197e40d1b5cp+0, -0x1.d23a8c50c0000p-6, \
    0x1.03091c1208ea2p+0, -0x1.16a2629780000p-6, 0x1.0101025b37e21p+0, -0x1.720f8d8e80000p-8, \
    0x1.fc07ef9caa76bp-1, 0x1.6fe53b1500000p-7, 0x1.f4465d3f6f184p-1, 0x1.11ccce10f8000p-5, \
    0x1.ecc079f84107fp-1, 0x1.c4dfc8c8b8000p-5, 0x1.e573a99975ae8p-1, 0x1.3aa321e574000p-4, \
    0x1.de5d6f0bd3de6p-1, 0x1.918a0d08b8000p-4, 0x1.d77b681ff38b3p-1, 0x1.e72e9da044000p-4, \
    0x1.d0cb5724de943p-1, 0x1.1dcd2507f6000p-3, 0x1.ca4b2dc0e7563p-1, 0x1.476ab03dea000p-3, \
    0x1.c3f8ee8d6cb51p-1, 0x1.7074377e22000p-3, 0x1.bdd2b4f020c4cp-1, 0x1.98ede8ba94000p-3, \
    0x1.b7d6c006015cap-1, 0x1.c0db86ad2e000p-3, 0x1.b20366e2e338fp-1, 0x1.e840aafcee000p-3, \
    0x1.ac57026295039p-1, 0x1.0790ab4678000p-2, 0x1.a6d01bc2731ddp-1, 0x1.1ac056801c000p-2, \
    0x1.a16d3bc3ff18bp-1, 0x1.2db11d4fee000p-2, 0x1.9c2d14967feadp-1, 0x1.406464ec58000p-2, \
    0x1.970e4f47c9902p-1, 0x1.52dbe093af000p-2, 0x1.920fb3982bcf2p-1, 0x1.651902050d000p-2, \
    0x1.8d30187f759f1p-1, 0x1.771d2cdeaf000p-2, 0x1.886e5ebb9f66dp-1, 0x1.88e9c857d9000p-2, \
    0x1.83c97b658b994p-1, 0x1.9a80155e16000p-2, 0x1.7f405ffc61022p-1, 0x1.abe186ed3d000p-2, \
    0x1.7ad22181415cap-1, 0x1.bd0f2aea0e000p-2, 0x1.767dcf99eff8cp-1, 0x1.ce0a43dbf4000p-2, \
}
#define TNX_TRAJ_ELEM_LOG2_TABLE2_INIT { \
    0x1.6200012b90a8ep-1, 0x1.904ab0644b605p-55, 0x1.66000045734a6p-1, 0x1.1ff9bea62f7a9p-57, \
    0x1.69fffc325f2c5p-1, 0x1.27ecfcb3c90bap-55, 0x1.6e00038b95a04p-1, 0x1.8ff8856739326p-55, \
    0x1.71fffe09994e3p-1, 0x1.afd40275f82b1p-55, 0x1.7600015590e1p-1, -0x1.2fd75b4238341p-56, \
    0x1.7a00012655bd5p-1, 0x1.808e67c242b76p-56, 0x1.7e0003259e9a6p-1, -0x1.208e426f622b7p-57, \
    0x1.81fffedb4b2d2p-1, -0x1.402461ea5c92fp-55, 0x1.860002dfafcc3p-1, 0x1.df7f4a2f29a1fp-57, \
    0x1.89ffff78c6b5p-1, -0x1.e0453094995fdp-55, 0x1.8e00039671566p-1, -0x1.a04f3bec77b45p-55, \
    0x1.91fffe2bf1745p-1, -0x1.7fa34400e203cp-56, 0x1.95fffcc5c9fd1p-1, -0x1.6ff8005a0695dp-56, \
    0x1.9a0003bba4767p-1, 0x1.0f8c4c4ec7e03p-56, 0x1.9dfffe7b92da5p-1, 0x1.e7fd9478c4602p-55, \
    0x1.a1fffd72efdafp-1, -0x1.a0c554dcdae7ep-57, 0x1.a5fffde04ff95p-1, 0x1.67da98ce9b26bp-55, \
    0x1.a9fffca5e8d2bp-1, -0x1.284c9b54c13dep-55, 0x1.adfffddad03eap-1, 0x1.812c8ea602e3cp-58, \
    0x1.b1ffff10d3d4dp-1, -0x1.efaddad27789cp-55, 0x1.b5fffce21165ap-1, 0x1.3cb1719c61237p-58, \
    0x1.b9fffd950e674p-1, 0x1.3f7d94194cep-56, 0x1.be000139ca8afp-1, 0x1.50ac4215d9bcp-56, \
    0x1.c20005b46df99p-1, 0x1.beea653e9c1c9p-57, 0x1.c600040b9f7aep-1, -0x1.c079f274a70d6p-56, \
    0x1.ca0006255fd8ap-1, -0x1.a0b4076e84c1fp-56, 0x1.cdfffd94c095dp-1, 0x1.8f933f99ab5d7p-55, \
    0x1.d1ffff975d6cfp-1, -0x1.82c08665fe1bep-58, 0x1.d5fffa2561c93p-1, -0x1.b04289bd295f3p-56, \
    0x1.d9fff9d228b0cp-1, 0x1.70251340fa236p-55, 0x1.de00065bc7e16p-1, -0x1.5011e16a4d80cp-56, \
    0x1.e200002f64791p-1, 0x1.9802f09ef62ep-55, 0x1.e600057d7a6d8p-1, -0x1.e0b75580cf7fap-56, \
    0x1.ea00027edc00cp-1, -0x1.c848309459811p-55, 0x1.ee0006cf5cb7cp-1, -0x1.f8027951576f4p-55, \
    0x1.f2000782b7dccp-1, -0x1.f81d97274538fp-55, 0x1.f6000260c450ap-1, -0x1.071002727ffdcp-59, \
    0x1.f9fffe88cd533p-1, -0x1.81bdce1fda8bp-58, 0x1.fdfffd50f8689p-1, 0x1.7f91acb918e6ep-55, \
    0x1.0200004292367p+0, 0x1.b7ff365324681p-54, 0x1.05fffe3e3d668p+0, 0x1.6fa08ddae957bp-55, \
    0x1.0a0000a85a757p+0, -0x1.7e2de80d3fb91p-58, 0x1.0e0001a5f3fccp+0, -0x1.1823305c5f014p-54, \
    0x1.11ffff8afbaf5p+0, -0x1.bfabb6680bac2p-55, 0x1.15fffe54d91adp+0, -0x1.d7f121737e7efp-54, \
    0x1.1a00011ac36e1p+0, 0x1.c000a0516f5ffp-54, 0x1.1e00019c84248p+0, -0x1.082fbe4da5dap-54, \
    0x1.220000ffe5e6ep+0, -0x1.8fdd04c9cfb43p-55, 0x1.26000269fd891p+0, 0x1.cfe2a7994d182p-55, \
    0x1.2a00029a6e6dap+0, -0x1.00273715e8bc5p-56, 0x1.2dfffe0293e39p+0, 0x1.b7c39dab2a6f9p-54, \
    0x1.31ffff7dcf082p+0, 0x1.df1336edc5254p-56, 0x1.35ffff05a8b6p+0, -0x1.e03564ccd31ebp-54, \
    0x1.3a0002e0eaeccp+0, 0x1.5f0e74bd3a477p-56, 0x1.3e000043bb236p+0, 0x1.c7dcb149d8833p-54, \
    0x1.4200002d187ffp+0, 0x1.e08afcf2d3d28p-56, 0x1.460000d387cb1p+0, 0x1.20837856599a6p-55, \
    0x1.4a00004569f89p+0, -0x1.9fa5c904fbcd2p-55, 0x1.4e000043543f3p+0, -0x1.81125ed175329p-56, \
    0x1.51fffcc027f0fp+0, 0x1.883d8847754dcp-54, 0x1.55ffffd87b36fp+0, -0x1.709e731d02807p-55, \
    0x1.59ffff21df7bap+0, 0x1.7f79f68727b02p-55, 0x1.5dfffebfc3481p+0, -0x1.180902e30e93ep-54, \
}

namespace detail {

#if defined(__CUDACC__)
static __constant__ double elem_dev_log2_table[128] = TNX_TRAJ_ELEM_LOG2_TABLE_INIT;
static __constant__ double elem_dev_log2_table2[128] = TNX_TRAJ_ELEM_LOG2_TABLE2_INIT;
#endif
static const double elem_host_log2_table[128] = TNX_TRAJ_ELEM_LOG2_TABLE_INIT;
static const double elem_host_log2_table2[128] = TNX_TRAJ_ELEM_LOG2_TABLE2_INIT;

TNX_TRAJ_HD double log2_table(uint32_t i) {
#if defined(__CUDA_ARCH__)
    return elem_dev_log2_table[i];
#else
    return elem_host_log2_table[i];
#endif
}

TNX_TRAJ_HD double log2_table2(uint32_t i) {
#if defined(__CUDA_ARCH__)
    return elem_dev_log2_table2[i];
#else
    return elem_host_log2_table2[i];
#endif
}

// log2 (Arm math/log2.c). The fused build forms r = fma(z, invc, -1) and the products of r with 1/ln2 by an
// exact split (fma(r, InvLn2hi, -t1)); the unfused build forms r = (z - chi - clo) invc and splits r at 32 bits.
template <bool F>
TNX_TRAJ_HD double log2_body(double x) {
    uint64_t ix = bits64(x);
    const uint32_t top = static_cast<uint32_t>(ix >> 48);
    constexpr uint64_t near_lo = 0x3feea4af00000000ull;  // bits of 1 - 0x1.5b51p-5
    constexpr uint64_t near_hi = 0x3ff0b55900000000ull;  // bits of 1 + 0x1.6ab2p-5
    if (ix - near_lo < near_hi - near_lo) {
        // x close to 1.
        if (ix == f64_one) return 0.0;
        const double r = sub(x, 1.0);
        double hi, lo;
        if constexpr (F) {
            hi = mul(r, k::log2_invln2_hi);
            lo = fma1(r, k::log2_invln2_lo, fma1(k::log2_invln2_hi, r, -hi));
        } else {
            const double rhi = from_bits64(bits64(r) & (~0ull << 32));
            const double rlo = sub(r, rhi);
            hi = mul(rhi, k::log2_invln2_hi);
            lo = add(mul(rlo, k::log2_invln2_hi), mul(r, k::log2_invln2_lo));
        }
        const double r2 = mul(r, r);
        const double r4 = mul(r2, r2);
        // p = r2 (B0 + r B1); y = hi + p; lo += hi - y + p
        const double q01 = madd<F>(r, k::log2_b1, k::log2_b0);
        double y;
        if constexpr (F) {
            y = fma1(q01, r2, hi);
            lo = add(fma1(q01, r2, sub(hi, y)), lo);
        } else {
            const double p = mul(r2, q01);
            y = add(hi, p);
            lo = add(lo, add(sub(hi, y), p));
        }
        // lo += r4 (B2 + r B3 + r2 (B4 + r B5) + r4 (B6 + r B7 + r2 (B8 + r B9)))
        const double q23 = madd<F>(r, k::log2_b3, k::log2_b2);
        const double q45 = madd<F>(r, k::log2_b5, k::log2_b4);
        const double q67 = madd<F>(r, k::log2_b7, k::log2_b6);
        const double q89 = madd<F>(r, k::log2_b9, k::log2_b8);
        const double inner = madd<F>(r2, q89, q67);
        const double outer = madd<F>(r4, inner, madd<F>(r2, q45, q23));
        lo = madd<F>(r4, outer, lo);
        return add(y, lo);
    }
    if (top - 0x0010u >= 0x7ff0u - 0x0010u) {
        // x < 0x1p-1022, x negative, inf or NaN.
        if (ix * 2 == 0) return from_bits64(f64_neg_inf);  // log2(+-0) = -inf
        if (ix == f64_pos_inf) return x;
        if ((top & 0x8000u) || (top & 0x7ff0u) == 0x7ff0u) return log_invalid(ix);
        // Subnormal: normalize (the product is exact).
        ix = bits64(mul(x, 0x1p52));
        ix -= 52ull << 52;
    }

    // x = 2^k z with z in [0x1.6p-1, 0x1.6p0); table interval i contains z.
    constexpr uint64_t off = 0x3fe6000000000000ull;
    const uint64_t tmp = ix - off;
    const uint32_t i = static_cast<uint32_t>((tmp >> (52 - k::log2_bits)) % 64u);
    const int kexp = static_cast<int>(static_cast<int64_t>(tmp) >> 52);
    const uint64_t iz = ix - (tmp & (0xfffull << 52));
    const double invc = log2_table(2 * i);
    const double logc = log2_table(2 * i + 1);
    const double z = from_bits64(iz);
    const double kd = static_cast<double>(kexp);

    double r, t1, t2;
    if constexpr (F) {
        r = fma1(z, invc, -1.0);
        t1 = mul(r, k::log2_invln2_hi);
        t2 = fma1(r, k::log2_invln2_lo, fma1(k::log2_invln2_hi, r, -t1));
    } else {
        r = mul(sub(sub(z, log2_table2(2 * i)), log2_table2(2 * i + 1)), invc);
        const double rhi = from_bits64(bits64(r) & (~0ull << 32));
        const double rlo = sub(r, rhi);
        t1 = mul(rhi, k::log2_invln2_hi);
        t2 = add(mul(rlo, k::log2_invln2_hi), mul(r, k::log2_invln2_lo));
    }
    // hi + lo = r/ln2 + log2(c) + k
    const double t3 = add(kd, logc);
    const double hi = add(t3, t1);
    const double lo = add(add(sub(t3, hi), t1), t2);
    // log2(r + 1) = r/ln2 + r^2 poly(r)
    const double r2 = mul(r, r);
    const double r4 = mul(r2, r2);
    // p = A0 + r A1 + r2 (A2 + r A3) + r4 (A4 + r A5)
    const double p = madd<F>(r4, madd<F>(r, k::log2_a5, k::log2_a4),
                             madd<F>(r2, madd<F>(r, k::log2_a3, k::log2_a2), madd<F>(r, k::log2_a1, k::log2_a0)));
    return add(madd<F>(r2, p, lo), hi);
}

}  // namespace detail

TNX_TRAJ_HD double log2_ref(double x, bool fused) {
    return fused ? detail::log2_body<true>(x) : detail::log2_body<false>(x);
}

}  // namespace elem
}  // namespace tnx_traj
