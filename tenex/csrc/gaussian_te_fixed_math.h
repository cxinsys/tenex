// Host-independent elementary functions of the Gaussian TE: log1p, exp and expm1 of float64 from IEEE basic
// operations only (+, -, *, / and comparisons, each correctly rounded) in a fixed order, with no fused multiply-add
// (the CPU extension is compiled with -ffp-contract=off, /fp:strict on Windows) and no C library call, so their bits
// are the same on every host, whatever its C library, library version or instruction set. The C library functions
// (LibraryMath of gaussian_te_common.h, which the CPU paths take only under the private test hook cpu_math="libm" of
// tenex._hooks) give results whose last bits can differ between hosts.
//
// Errors against mpmath at 200 bits (largest over the measured points, in units in the last place of the result):
//   log1p  0.76 on 150,000 points of (-1, 0) (|x| from 2^-60), 0.72 on 50,000 points near -1, 0.74 on 100,000
//          points of (0, 2^40], 0.78 on the 840 float64 within 64 steps of the bounds of its regions (0, +-2^-54,
//          sqrt(2) / 2 - 1, sqrt(2) - 1, -1 + 2^-52, 2^40); 96 to 99.6% correctly rounded.
//   exp    0.51 on 50,000 points of [-1, 1] and on 50,000 of [0, 709.8], 0.73 on 50,000 of [-745.1, 0] (largest with
//          subnormal results, which are rounded twice), 0.50 on the 774 float64 within 64 steps of the bounds of its
//          regions (0, +-ln 2 / 128, the overflow and subnormal thresholds, -745.1); 99.7 to 99.8% correctly rounded.
//   expm1  0.76 on 316,280 points of [-745.1, 709.8] (200,000 of them in (53 ln 2, 38], where 2^m high >= 2^53, and
//          1,280 within 64 steps of the bounds of its regions: +-2^-54, +-ln 2 / 2, -ln 2, 38, 53 ln 2, 1000 ln 2, the
//          overflow and underflow thresholds); 99.3% correctly rounded.
//   Measured on 451,614 points in all for log1p and exp (seeded uniform and log-uniform draws over the ranges).
//
// Constants: values computed with mpmath at 200 bits and rounded to float64, or split in a float64 pair (high +
// low); the coefficients are those of the series of 2 atanh(s) (log1p) and of the Taylor series of exp.
// log1p gives the TE of the pairs (pair_value<FixedMath>, block_value<FixedMath> of gaussian_te_common.h) and the
// log1p of the multivariate series, log1p and exp the analytic p-values and the F tail of the Gaussian surrogate test
// (gaussian_te_bartlett.h), expm1 the R^2 of that test. All are host and device functions: compiled by nvcc
// (--fmad=false) they read a device copy of their tables and give the bits of the host functions.
#pragma once

#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__CUDACC__)
#define GTE_FIXED_MATH_HD __host__ __device__
#else
#define GTE_FIXED_MATH_HD
#endif

namespace gaussian_te {
namespace fixed_math {

// ---------------------------------------------------------------- constants
constexpr double kLn2Over64High = 0x1.62e42fefa0000p-7;   // ln 2 / 64, 36 significant bits
constexpr double kLn2Over64Low = 0x1.cf79abc9e3b3ap-46;
constexpr double kSixtyFourOverLn2 = 0x1.71547652b82fep+6;
constexpr double kExp2Table[64][2] = {   // 2^(j / 64) = high + low
    {0x1.0000000000000p+0, 0x0.0p+0},
    {0x1.02c9a3e778061p+0, -0x1.19083535b085dp-56},
    {0x1.059b0d3158574p+0, 0x1.d73e2a475b465p-55},
    {0x1.0874518759bc8p+0, 0x1.186be4bb284ffp-57},
    {0x1.0b5586cf9890fp+0, 0x1.8a62e4adc610bp-54},
    {0x1.0e3ec32d3d1a2p+0, 0x1.03a1727c57b53p-59},
    {0x1.11301d0125b51p+0, -0x1.6c51039449b3ap-54},
    {0x1.1429aaea92de0p+0, -0x1.32fbf9af1369ep-54},
    {0x1.172b83c7d517bp+0, -0x1.19041b9d78a76p-55},
    {0x1.1a35beb6fcb75p+0, 0x1.e5b4c7b4968e4p-55},
    {0x1.1d4873168b9aap+0, 0x1.e016e00a2643cp-54},
    {0x1.2063b88628cd6p+0, 0x1.dc775814a8495p-55},
    {0x1.2387a6e756238p+0, 0x1.9b07eb6c70573p-54},
    {0x1.26b4565e27cddp+0, 0x1.2bd339940e9d9p-55},
    {0x1.29e9df51fdee1p+0, 0x1.612e8afad1255p-55},
    {0x1.2d285a6e4030bp+0, 0x1.0024754db41d5p-54},
    {0x1.306fe0a31b715p+0, 0x1.6f46ad23182e4p-55},
    {0x1.33c08b26416ffp+0, 0x1.32721843659a6p-54},
    {0x1.371a7373aa9cbp+0, -0x1.63aeabf42eae2p-54},
    {0x1.3a7db34e59ff7p+0, -0x1.5e436d661f5e3p-56},
    {0x1.3dea64c123422p+0, 0x1.ada0911f09ebcp-55},
    {0x1.4160a21f72e2ap+0, -0x1.ef3691c309278p-58},
    {0x1.44e086061892dp+0, 0x1.89b7a04ef80d0p-59},
    {0x1.486a2b5c13cd0p+0, 0x1.3c1a3b69062f0p-56},
    {0x1.4bfdad5362a27p+0, 0x1.d4397afec42e2p-56},
    {0x1.4f9b2769d2ca7p+0, -0x1.4b309d25957e3p-54},
    {0x1.5342b569d4f82p+0, -0x1.07abe1db13cadp-55},
    {0x1.56f4736b527dap+0, 0x1.9bb2c011d93adp-54},
    {0x1.5ab07dd485429p+0, 0x1.6324c054647adp-54},
    {0x1.5e76f15ad2148p+0, 0x1.ba6f93080e65ep-54},
    {0x1.6247eb03a5585p+0, -0x1.383c17e40b497p-54},
    {0x1.6623882552225p+0, -0x1.bb60987591c34p-54},
    {0x1.6a09e667f3bcdp+0, -0x1.bdd3413b26456p-54},
    {0x1.6dfb23c651a2fp+0, -0x1.bbe3a683c88abp-57},
    {0x1.71f75e8ec5f74p+0, -0x1.16e4786887a99p-55},
    {0x1.75feb564267c9p+0, -0x1.0245957316dd3p-54},
    {0x1.7a11473eb0187p+0, -0x1.41577ee04992fp-55},
    {0x1.7e2f336cf4e62p+0, 0x1.05d02ba15797ep-56},
    {0x1.82589994cce13p+0, -0x1.d4c1dd41532d8p-54},
    {0x1.868d99b4492edp+0, -0x1.fc6f89bd4f6bap-54},
    {0x1.8ace5422aa0dbp+0, 0x1.6e9f156864b27p-54},
    {0x1.8f1ae99157736p+0, 0x1.5cc13a2e3976cp-55},
    {0x1.93737b0cdc5e5p+0, -0x1.75fc781b57ebcp-57},
    {0x1.97d829fde4e50p+0, -0x1.d185b7c1b85d1p-54},
    {0x1.9c49182a3f090p+0, 0x1.c7c46b071f2bep-56},
    {0x1.a0c667b5de565p+0, -0x1.359495d1cd533p-54},
    {0x1.a5503b23e255dp+0, -0x1.d2f6edb8d41e1p-54},
    {0x1.a9e6b5579fdbfp+0, 0x1.0fac90ef7fd31p-54},
    {0x1.ae89f995ad3adp+0, 0x1.7a1cd345dcc81p-54},
    {0x1.b33a2b84f15fbp+0, -0x1.2805e3084d708p-57},
    {0x1.b7f76f2fb5e47p+0, -0x1.5584f7e54ac3bp-56},
    {0x1.bcc1e904bc1d2p+0, 0x1.23dd07a2d9e84p-55},
    {0x1.c199bdd85529cp+0, 0x1.11065895048ddp-55},
    {0x1.c67f12e57d14bp+0, 0x1.2884dff483cadp-54},
    {0x1.cb720dcef9069p+0, 0x1.503cbd1e949dbp-56},
    {0x1.d072d4a07897cp+0, -0x1.cbc3743797a9cp-54},
    {0x1.d5818dcfba487p+0, 0x1.2ed02d75b3707p-55},
    {0x1.da9e603db3285p+0, 0x1.c2300696db532p-54},
    {0x1.dfc97337b9b5fp+0, -0x1.1a5cd4f184b5cp-54},
    {0x1.e502ee78b3ff6p+0, 0x1.39e8980a9cc8fp-55},
    {0x1.ea4afa2a490dap+0, -0x1.e9c23179c2893p-54},
    {0x1.efa1bee615a27p+0, 0x1.dc7f486a4b6b0p-54},
    {0x1.f50765b6e4540p+0, 0x1.9d3e12dd8a18bp-54},
    {0x1.fa7c1819e90d8p+0, 0x1.74853f3a5931ep-55},
};
// log(1 + f) = 2 atanh(s), s = f / (2 + f): 2 / (2 i + 1) for i = 1 .. 10 (the series of 2 atanh(s) / s - 2 in s^2)
constexpr double kLog1pSeries[10] = {
    0x1.5555555555555p-1, 0x1.999999999999ap-2, 0x1.2492492492492p-2, 0x1.c71c71c71c71cp-3, 0x1.745d1745d1746p-3,
    0x1.3b13b13b13b14p-3, 0x1.1111111111111p-3, 0x1.e1e1e1e1e1e1ep-4, 0x1.af286bca1af28p-4, 0x1.8618618618618p-4};
constexpr double kLn2High = 0x1.62e42fee00000p-1;    // ln 2 with 32 significant bits (k ln 2 high exact for |k| < 2^21)
constexpr double kLn2Low = 0x1.a39ef35793c76p-33;
constexpr double kSqrt2 = 0x1.6a09e667f3bcdp+0;
constexpr double kSqrtHalfMinusOne = -0x1.2bec333018867p-2;   // sqrt(2) / 2 - 1
constexpr double kSqrt2MinusOne = 0x1.a827999fcef32p-2;       // sqrt(2) - 1
constexpr double kExpOverflow = 0x1.62e42fefa39efp+9;         // above: exp overflows (ln of the largest double)
constexpr double kExpUnderflow = -0x1.74910d52d3052p+9;       // below: exp rounds to 0 (ln 2^-1075)
// 1 / n! for n = 2 .. 6 (exp(r) - 1 on |r| <= ln 2 / 128: truncation below 2^-64)
constexpr double kExpTaylor[5] = {0.5, 0x1.5555555555555p-3, 0x1.5555555555555p-5, 0x1.1111111111111p-7,
                                  0x1.6c16c16c16c17p-10};
// 1 / n! for n = 2 .. 15 (expm1(y) on |y| <= ln 2 / 2: the terms after y^15 / 15! are below 2^-60 |y|)
constexpr double kExpm1Taylor[14] = {
    0x1.0000000000000p-1, 0x1.5555555555555p-3, 0x1.5555555555555p-5, 0x1.1111111111111p-7, 0x1.6c16c16c16c17p-10,
    0x1.a01a01a01a01ap-13, 0x1.a01a01a01a01ap-16, 0x1.71de3a556c734p-19, 0x1.27e4fb7789f5cp-22,
    0x1.ae64567f544e4p-26, 0x1.1eed8eff8d898p-29, 0x1.6124613a86d09p-33, 0x1.93974a8c07c9dp-37,
    0x1.ae7f3e733b81fp-41};
constexpr double kHalfLn2 = 0x1.62e42fefa39efp-2;              // ln 2 / 2 (rounded down): the series of expm1 below

// The tables of log1p and exp for the device: a copy made at compile time (device code cannot read the host arrays).
struct Tables {
    double exp2[64][2];
    double log1p_series[10];
    double exp_taylor[5];
    double expm1_taylor[14];
};
constexpr Tables tables_of() {
    Tables t{};
    for (int j = 0; j < 64; ++j) {
        t.exp2[j][0] = kExp2Table[j][0];
        t.exp2[j][1] = kExp2Table[j][1];
    }
    for (int j = 0; j < 10; ++j) t.log1p_series[j] = kLog1pSeries[j];
    for (int j = 0; j < 5; ++j) t.exp_taylor[j] = kExpTaylor[j];
    for (int j = 0; j < 14; ++j) t.expm1_taylor[j] = kExpm1Taylor[j];
    return t;
}
#if defined(__CUDACC__)
__device__ const Tables kDeviceTables = tables_of();
#endif
GTE_FIXED_MATH_HD inline double log1p_series(int i) {
#if defined(__CUDA_ARCH__)
    return kDeviceTables.log1p_series[i];
#else
    return kLog1pSeries[i];
#endif
}
GTE_FIXED_MATH_HD inline double exp_taylor(int i) {
#if defined(__CUDA_ARCH__)
    return kDeviceTables.exp_taylor[i];
#else
    return kExpTaylor[i];
#endif
}
GTE_FIXED_MATH_HD inline double expm1_taylor(int i) {
#if defined(__CUDA_ARCH__)
    return kDeviceTables.expm1_taylor[i];
#else
    return kExpm1Taylor[i];
#endif
}
GTE_FIXED_MATH_HD inline double exp2_part(int j, int part) {
#if defined(__CUDA_ARCH__)
    return kDeviceTables.exp2[j][part];
#else
    return kExp2Table[j][part];
#endif
}

// ---------------------------------------------------------------- exact building blocks
GTE_FIXED_MATH_HD inline double from_bits(uint64_t b) {
    double d;
    std::memcpy(&d, &b, sizeof d);
    return d;
}

GTE_FIXED_MATH_HD inline uint64_t to_bits(double d) {
    uint64_t b;
    std::memcpy(&b, &d, sizeof b);
    return b;
}

// 2^k, -1022 <= k <= 1023 (exact)
GTE_FIXED_MATH_HD inline double pow2(int k) { return from_bits(uint64_t(int64_t(k) + 1023) << 52); }

// v 2^m, rounded once when the result is subnormal
GTE_FIXED_MATH_HD inline double scale(double v, int m) {
    if (m >= -1022 && m <= 1023) return v * pow2(m);
    if (m > 0) return (v * pow2(m - 64)) * pow2(64);
    return (v * pow2(m + 64)) * pow2(-64);
}

// ---------------------------------------------------------------- log1p
// log(1 + x) for x > -1. With u = 1 + x rounded and its rounding error c / u (fdlibm-style correction), u = m 2^k,
// m in [sqrt(2) / 2, sqrt(2)), f = m - 1 (exact): log(1 + x) = k ln 2 + log(1 + f) + c / u, log(1 + f) = 2 atanh(s) =
// f - (f^2 / 2 - s (f^2 / 2 + R)), s = f / (2 + f), R = sum_{i = 1..10} 2 s^(2i) / (2i + 1) (|s| <= 0.1716,
// truncation below 2^-60). For 1 + x in (sqrt(2) / 2, sqrt(2)), f = x itself (k = 0, c = 0); for |x| < 2^-54 the
// result is x (its sign kept for 0).
GTE_FIXED_MATH_HD inline double log1p(double x) {
    if (!(x > -1.0)) return x == -1.0 ? -std::numeric_limits<double>::infinity()
                                      : (x != x ? x : std::numeric_limits<double>::quiet_NaN());
    if (x == std::numeric_limits<double>::infinity()) return x;
    if ((x < 0.0 ? -x : x) < 0x1p-54) return x;
    double f = x, k = 0.0, c = 0.0;
    if (!(x > kSqrtHalfMinusOne && x < kSqrt2MinusOne)) {
        const bool large = x >= 0x1p53;
        const double u = large ? x : 1.0 + x;                     // normal: u >= 2^-53
        const uint64_t b = to_bits(u);
        const int e = int((b >> 52) & 0x7ff) - 1023;              // u in [2^e, 2^(e + 1))
        const double m = from_bits((b & 0x000fffffffffffffULL) | 0x3ff0000000000000ULL);   // u / 2^e in [1, 2)
        k = double(e);
        if (!large) c = (e > 0 ? 1.0 - (u - x) : x - (u - 1.0)) / u;
        if (m >= kSqrt2) {
            k += 1.0;
            f = 0.5 * m - 1.0;
        } else {
            f = m - 1.0;
        }
    }
    const double s = f / (2.0 + f);
    const double z = s * s;
    double series = log1p_series(9);
    for (int i = 8; i >= 0; --i) series = log1p_series(i) + z * series;
    const double r = z * series;
    const double half_square = (0.5 * f) * f;
    const double low = s * (half_square + r) + (k * kLn2Low + c);
    return k * kLn2High - ((half_square - low) - f);
}

// ---------------------------------------------------------------- exp
// exp(y) = 2^m (high + low), y in [-746, 710]: y = k ln 2 / 64 + r, |r| <= ln 2 / 128 (k ln 2 / 64 in two parts, the
// high one exact), 2^(j / 64) from the table (j = k mod 64, high + low) and exp(r) = 1 + p, p by the Taylor series
// to r^6. Returns m. high + low lies within about 2^-60 of the exact value.
GTE_FIXED_MATH_HD inline int exp_parts(double y, double& high, double& low) {
    const double kd = (y * kSixtyFourOverLn2 + 0x1.8p52) - 0x1.8p52;    // nearest integer (|k| < 2^17)
    const double r_high = y - kd * kLn2Over64High;                      // exact
    const double r = r_high - kd * kLn2Over64Low;
    double t = exp_taylor(4);
    for (int i = 3; i >= 0; --i) t = exp_taylor(i) + r * t;
    const double p = r + (r * r) * t;
    const int64_t k = int64_t(kd);
    const int j = int(k & 63);
    const int m = int((k - j) / 64);
    const double th = exp2_part(j, 0), tl = exp2_part(j, 1);
    high = th;
    low = th * p + (tl + tl * p);
    return m;
}

GTE_FIXED_MATH_HD inline double exp(double y) {
    if (y != y) return y;
    if (y > kExpOverflow) return std::numeric_limits<double>::infinity();
    if (y < kExpUnderflow) return 0.0;
    double high, low;
    const int m = exp_parts(y, high, low);
    return scale(high + low, m);
}

// ---------------------------------------------------------------- expm1
// exp(y) - 1. For |y| <= ln 2 / 2 the Taylor series y + y^2 (1/2! + y/3! + ... + y^13/15!) (Horner from the last
// term), without a cancellation. Above, the parts of exp, e = 2^m high and l = 2^m low (e + l = exp(y)):
//   m >= 53 (e >= 2^53): e + (l - 1), one rounding of the sum (the difference l - 1 rounds far below a unit of e);
//                        exp(y) itself from m = 1000 on, where 2^m high can overflow and 1 is far below a unit
//   e in [1/2, 2^53):    (e - 1) + l, the difference exact
//   e < 1/2:             (e + l) - 1.
// y itself for |y| < 2^-54 (its sign kept for 0), -1 below the threshold where exp rounds to 0 (errors: the head of
// this file).
GTE_FIXED_MATH_HD inline double expm1(double y) {
    if (y != y) return y;
    if (y > kExpOverflow) return std::numeric_limits<double>::infinity();
    if (y < kExpUnderflow) return -1.0;
    const double magnitude = y < 0.0 ? -y : y;
    if (magnitude < 0x1p-54) return y;
    if (magnitude <= kHalfLn2) {
        double t = expm1_taylor(13);
        for (int i = 12; i >= 0; --i) t = expm1_taylor(i) + y * t;
        return y + (y * y) * t;
    }
    double high, low;
    const int m = exp_parts(y, high, low);
    if (m >= 1000) return exp(y);
    const double e = scale(high, m);
    if (m >= 53) return e + (scale(low, m) - 1.0);
    if (e >= 0.5) return (e - 1.0) + scale(low, m);
    return (e + scale(low, m)) - 1.0;
}

}  // namespace fixed_math

// The pair arithmetic of gaussian_te_common.h with these functions (pair_value<FixedMath>, block_value<FixedMath>).
struct FixedMath {
    GTE_FIXED_MATH_HD static double log1p(double x) { return fixed_math::log1p(x); }
};

}  // namespace gaussian_te
