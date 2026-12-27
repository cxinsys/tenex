// The pooled group of the exact filter of the pairs with |r| = 1 (gaussian_te_degenerate.candidates) in the field
// F_(p^2) = F_p[w] / (w^2 - nu), nu the smallest quadratic nonresidue mod p: an element is a pair (a, b) of residues
// for a + b w. With several standardized segments the model columns over the pooled samples are integer columns times
// square roots of rationals; their images under a ring homomorphism into F_(p^2) (gaussian_te_degenerate._FieldScales)
// keep every linear dependence, so a determinant that is not 0 in F_(p^2) proves the columns independent, and the
// determinant of a degenerate pair is 0 there. Every value is an exact residue: the results are the same for every
// thread count, and the CUDA kernel of the flags (gaussian_te_cuda.cu) gives the same flags.
#pragma once

#include <torch/extension.h>
#include <ATen/Parallel.h>

#include <cstdint>
#include <vector>

#include "degenerate_field_math.h"

namespace degenerate_field {

// The left null spaces of B target parts W (B x m x q, the parts a and b as int64 residues of p < 2^20) with l = m - q
// rows: (U_a, U_b) (B x l x m, 0 where W has a lower rank) and full (B, bool). Threads over the batches.
inline std::vector<torch::Tensor> null_spaces(torch::Tensor Wa_t, torch::Tensor Wb_t, int64_t p, int64_t nu) {
    TORCH_CHECK(Wa_t.device().is_cpu() && Wb_t.device().is_cpu() && Wa_t.dim() == 3 && Wa_t.sizes() == Wb_t.sizes(),
                "W must be two (B x m x q) CPU tensors");
    TORCH_CHECK(p > 2 && p < (int64_t(1) << 20) && nu > 0 && nu < p, "a prime below 2^20 and its nonresidue");
    auto Wa = Wa_t.to(torch::kInt64).contiguous(), Wb = Wb_t.to(torch::kInt64).contiguous();
    const int64_t B = Wa.size(0), m = Wa.size(1), q = Wa.size(2);
    TORCH_CHECK(q >= 1 && q < m, "W must have fewer columns than rows");
    const int64_t l = m - q;
    auto Ua = torch::zeros({B, l, m}, torch::kInt64), Ub = torch::zeros({B, l, m}, torch::kInt64);
    auto full = torch::zeros({B}, torch::kBool);
    const int64_t* wa = Wa.data_ptr<int64_t>();
    const int64_t* wb = Wb.data_ptr<int64_t>();
    int64_t* ua = Ua.data_ptr<int64_t>();
    int64_t* ub = Ub.data_ptr<int64_t>();
    bool* f = full.data_ptr<bool>();
    at::parallel_for(0, B, 1, [&](int64_t b0, int64_t b1) {
        std::vector<Element> A(static_cast<size_t>(q * m));
        std::vector<int64_t> pivot(static_cast<size_t>(q));
        for (int64_t b = b0; b < b1; ++b)
            f[b] = left_null(wa + b * m * q, wb + b * m * q, m, q, p, nu, A.data(), pivot.data(), ua + b * l * m,
                             ub + b * l * m);
    });
    return {Ua, Ub, full};
}

// The flags of the pooled group for every pair (source s, target t): true when, for every prime where the target part
// of t has full rank (full[k][t]) and the scales of s are defined (usable[k][s]), det(U_t Y_s^T) is 0 in F_(p^2).
// U: for each prime (nt x l x m) parts a and b; Y: for each prime (ns x l x m) parts a and b. Threads over the targets.
inline torch::Tensor pair_flags(std::vector<torch::Tensor> Ua_list, std::vector<torch::Tensor> Ub_list,
                                std::vector<torch::Tensor> full_list, std::vector<torch::Tensor> Ya_list,
                                std::vector<torch::Tensor> Yb_list, std::vector<torch::Tensor> usable_list,
                                std::vector<int64_t> primes, std::vector<int64_t> nus) {
    const size_t K = primes.size();
    TORCH_CHECK(K >= 1 && nus.size() == K && Ua_list.size() == K && Ub_list.size() == K && full_list.size() == K &&
                    Ya_list.size() == K && Yb_list.size() == K && usable_list.size() == K,
                "one of each for each prime");
    std::vector<torch::Tensor> Ua, Ub, Ya, Yb, full, usable;
    for (size_t k = 0; k < K; ++k) {
        TORCH_CHECK(primes[k] > 2 && primes[k] < (int64_t(1) << 20) && nus[k] > 0 && nus[k] < primes[k],
                    "primes below 2^20 and their nonresidues");
        Ua.push_back(Ua_list[k].to(torch::kCPU, torch::kInt64).contiguous());
        Ub.push_back(Ub_list[k].to(torch::kCPU, torch::kInt64).contiguous());
        Ya.push_back(Ya_list[k].to(torch::kCPU, torch::kInt64).contiguous());
        Yb.push_back(Yb_list[k].to(torch::kCPU, torch::kInt64).contiguous());
        full.push_back(full_list[k].to(torch::kCPU, torch::kBool).contiguous());
        usable.push_back(usable_list[k].to(torch::kCPU, torch::kBool).contiguous());
        TORCH_CHECK(Ua[k].dim() == 3 && Ua[k].sizes() == Ub[k].sizes() && Ya[k].dim() == 3 &&
                        Ya[k].sizes() == Yb[k].sizes() && Ua[k].size(1) == Ya[k].size(1) &&
                        Ua[k].size(2) == Ya[k].size(2) && Ua[k].sizes() == Ua[0].sizes() &&
                        Ya[k].sizes() == Ya[0].sizes() && full[k].numel() == Ua[0].size(0) &&
                        usable[k].numel() == Ya[0].size(0), "U (nt x l x m), Y (ns x l x m), full (nt), usable (ns)");
    }
    const int64_t nt = Ua[0].size(0), ns = Ya[0].size(0), l = Ua[0].size(1), m = Ua[0].size(2);
    TORCH_CHECK(l >= 1 && l <= 8 && m < (int64_t(1) << 20), "1 to 8 source columns, m below 2^20");
    auto out = torch::zeros({ns, nt}, torch::kBool);
    bool* o = out.data_ptr<bool>();
    at::parallel_for(0, nt, 1, [&](int64_t t0, int64_t t1) {
        Element M[64];
        for (int64_t t = t0; t < t1; ++t)
            for (int64_t s = 0; s < ns; ++s) {
                bool z = true;
                for (size_t k = 0; k < K && z; ++k) {
                    if (!full[k].data_ptr<bool>()[t] || !usable[k].data_ptr<bool>()[s]) continue;
                    pair_matrix(Ua[k].data_ptr<int64_t>() + t * l * m, Ub[k].data_ptr<int64_t>() + t * l * m,
                                Ya[k].data_ptr<int64_t>() + s * l * m, Yb[k].data_ptr<int64_t>() + s * l * m,
                                int(l), m, primes[k], nus[k], M);
                    z = singular(M, int(l), primes[k], nus[k]);
                }
                o[s * nt + t] = z;
            }
    });
    return out;
}

}  // namespace degenerate_field
