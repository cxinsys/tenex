# Arm Optimized Routines

Upstream: https://github.com/ARM-software/optimized-routines, commit 59afb6fed4275e2fc249df49fce43ee5e75af178.

License: MIT (the project is offered under MIT OR Apache-2.0 WITH LLVM-exception; TENEX uses it under the MIT License).

Files in this directory:

- `LICENSE`: verbatim copy of `arm-optimized-routines-59afb6f/LICENSE` from the upstream source (SHA256 `650afbf29f214451e02241adc42534e82c9d6ae2b38e2444b92b5a1ffcaf9346`)
- `README.md`: this file

Upstream source files followed (SHA256):

- `math/exp.c` `219b5f666c84864e80ef5ef33bc5453b4702ea74fc5cbf997c3dfacdcf5738cf`
- `math/exp_data.c` `a5e84677e7693c7d22195f86faac5fdc6f92bff7ea2e54c0e7888203a78ffc24`
- `math/expf.c` `bf34b67b817ad7382179afd8d52c2afc076965ee9aa01c9b6606a0f9b51a4996`
- `math/exp2f_data.c` `b8974df5886979f7bdd0fd83b0b7453786b9f715d36e593174ab94f0f9438d71`
- `math/log.c` `10e3774a72279c75d3842bc651a9d81e8fe31f9717caac736a603170ed509530`
- `math/log_data.c` `327cf1819870930486eecb5491c68d5887a712b954e5ec82f3f70bfd9e46fdd3`
- `math/powf.c` `5d782f7fa226131c2ad95a23544aedd7a9050608f917c03dcd4180904f560473`
- `math/powf_log2_data.c` `004528bbf2d4f6c6953d526b8c8274014bf96b4d4a71bcbfe74d56b360014a2c`
- `math/pow.c` `4497df6d64e0043c04df2cb308ae2918922b0f53e10f133006fba4e9eb5e8fb7`
- `math/pow_log_data.c` `d28818bd95355e6854766a3818a6ec0866f7afcef592fe1e836d05d3f465392e`

TENEX files that port code from, or reproduce the numerical behavior of, this project:

- `tenex/csrc/pseudotime_common.h`: exp_f32, exp_f64, exp_specialcase and the tables PT_EXP2F_TAB_*, PT_EXP_TAB_* (math/expf.c, math/exp2f_data.c, math/exp.c, math/exp_data.c; the tables are generated from the data files)
- `tenex/csrc/pseudotime.cpp, tenex/csrc/pseudotime_cuda.cu`: callers (expf, exp operators)
- `tenex/csrc/dpt_arnaud/dense/arm_log_data.inc`: table generated from math/log_data.c
- `tenex/csrc/dpt_arnaud/dense/random_state.h`: arm_log (math/log.c)
- `tenex/csrc/trajectory/elementary/elementary.h, elementary_tables.h`: ports of math/exp.c, math/expf.c, math/log.c, math/pow.c (pow(16, y)) and their data tables (math/exp_data.c, math/exp2f_data.c, math/log_data.c, math/pow_log_data.c); the notice is reproduced in both file headers
- `tenex/csrc/trajectory/smoothing_spline/spline_pow16.h`: selects the pow(16, y) of `elementary.h` for the smoothing-spline lambda
- `tenex/csrc/trajectory/monocle3_cells/layout_power.h`: layout_power (math/powf.c, math/powf_log2_data.c, math/exp2f_data.c)
- `tenex/csrc/fdr_select.h`: caller (exp_f64 in the CUDA p-values of the FDR thresholding)

No code of this project is linked or called at run time. The license applies to the derived portions only and does not change the license of TENEX. All third-party notices are collected in `THIRD_PARTY_NOTICES` at the top of the source distribution (installed as `tenex/THIRD_PARTY_NOTICES`).
