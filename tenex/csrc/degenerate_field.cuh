// The flags of the pooled group of the exact filter on a GPU (degenerate_field.h holds the CPU route and the comment
// of the field): one thread for each pair, the same integer operations as the CPU route (degenerate_field_math.h), so
// the same flags on every device.
#pragma once

#include "degenerate_field_math.h"

namespace degenerate_field {

constexpr int kMaxColumns = 8;

__global__ void pair_flags_kernel(const int64_t* ua0, const int64_t* ub0, const int64_t* ua1, const int64_t* ub1,
                                  const bool* full0, const bool* full1, const int64_t* ya0, const int64_t* yb0,
                                  const int64_t* ya1, const int64_t* yb1, const bool* usable0, const bool* usable1,
                                  int64_t ns, int64_t nt, int l, int64_t m, int64_t p0, int64_t p1, int64_t nu0,
                                  int64_t nu1, int64_t s0, bool* out) {
    const int64_t t = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t s = s0 + int64_t(blockIdx.y) * blockDim.y + threadIdx.y;
    if (t >= nt || s >= ns) return;
    Element M[kMaxColumns * kMaxColumns];
    bool z = true;
    if (full0[t] && usable0[s]) {
        pair_matrix(ua0 + t * l * m, ub0 + t * l * m, ya0 + s * l * m, yb0 + s * l * m, l, m, p0, nu0, M);
        z = singular(M, l, p0, nu0);
    }
    if (z && full1[t] && usable1[s]) {
        pair_matrix(ua1 + t * l * m, ub1 + t * l * m, ya1 + s * l * m, yb1 + s * l * m, l, m, p1, nu1, M);
        z = singular(M, l, p1, nu1);
    }
    out[s * nt + t] = z;
}

__global__ void null_spaces_kernel(const int64_t* wa, const int64_t* wb, int64_t B, int64_t m, int64_t q, int64_t p,
                                   int64_t nu, Element* work, int64_t* pivots, int64_t* ua, int64_t* ub, bool* full) {
    const int64_t b = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const int64_t l = m - q;
    for (int64_t i = 0; i < l * m; ++i) ua[b * l * m + i] = ub[b * l * m + i] = 0;
    full[b] = left_null(wa + b * m * q, wb + b * m * q, m, q, p, nu, work + b * q * m, pivots + b * q,
                        ua + b * l * m, ub + b * l * m);
}

// (U_a, U_b, full) of degenerate_field::null_spaces on the CUDA device of W (B x m x q, parts a and b): one thread for
// each target part, the elimination of the CPU route in a workspace of B x q x m elements (16 bytes each) and B x q
// pivots (8 bytes each).
inline std::vector<torch::Tensor> null_spaces_cuda(torch::Tensor Wa_t, torch::Tensor Wb_t, int64_t p, int64_t nu) {
    TORCH_CHECK(Wa_t.is_cuda() && Wa_t.dim() == 3 && Wa_t.sizes() == Wb_t.sizes() && Wb_t.device() == Wa_t.device(),
                "W must be two (B x m x q) CUDA tensors of one device");
    TORCH_CHECK(p > 2 && p < (int64_t(1) << 20) && nu > 0 && nu < p, "a prime below 2^20 and its nonresidue");
    const auto device = Wa_t.device();
    const c10::cuda::CUDAGuard guard(device);
    auto Wa = Wa_t.to(torch::kInt64).contiguous(), Wb = Wb_t.to(torch::kInt64).contiguous();
    const int64_t B = Wa.size(0), m = Wa.size(1), q = Wa.size(2);
    TORCH_CHECK(q >= 1 && q < m, "W must have fewer columns than rows");
    const int64_t l = m - q;
    auto options = torch::TensorOptions().dtype(torch::kInt64).device(device);
    auto Ua = torch::empty({B, l, m}, options), Ub = torch::empty({B, l, m}, options);
    auto full = torch::empty({B}, torch::TensorOptions().dtype(torch::kBool).device(device));
    if (B == 0) return {Ua, Ub, full};
    auto work = torch::empty({B, q, m, 2}, options);
    auto pivots = torch::empty({B, q}, options);
    const int threads = 128;
    const int64_t blocks = (B + threads - 1) / threads;
    TORCH_CHECK(blocks < (int64_t(1) << 31), "too many target parts for one launch");
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device.index()).stream();
    null_spaces_kernel<<<unsigned(blocks), threads, 0, stream>>>(
        Wa.data_ptr<int64_t>(), Wb.data_ptr<int64_t>(), B, m, q, p, nu,
        reinterpret_cast<Element*>(work.data_ptr<int64_t>()), pivots.data_ptr<int64_t>(), Ua.data_ptr<int64_t>(),
        Ub.data_ptr<int64_t>(), full.data_ptr<bool>());
    const cudaError_t error = cudaGetLastError();
    TORCH_CHECK(error == cudaSuccess, "the pooled null spaces of the exact filter: ", cudaGetErrorString(error));
    return {Ua, Ub, full};
}

// The flags (ns x nt bool) of degenerate_field::pair_flags on the CUDA device of the tensors (two primes): U (nt x l x
// m) and Y (ns x l x m) int64 parts a and b for each prime, full (nt) and usable (ns) bool for each prime.
inline torch::Tensor pair_flags_cuda(std::vector<torch::Tensor> Ua_list, std::vector<torch::Tensor> Ub_list,
                                     std::vector<torch::Tensor> full_list, std::vector<torch::Tensor> Ya_list,
                                     std::vector<torch::Tensor> Yb_list, std::vector<torch::Tensor> usable_list,
                                     std::vector<int64_t> primes, std::vector<int64_t> nus) {
    TORCH_CHECK(primes.size() == 2 && nus.size() == 2 && Ua_list.size() == 2 && Ub_list.size() == 2 &&
                    full_list.size() == 2 && Ya_list.size() == 2 && Yb_list.size() == 2 && usable_list.size() == 2,
                "one of each for each of two primes");
    const auto device = Ua_list[0].device();
    TORCH_CHECK(device.is_cuda(), "CUDA tensors");
    std::vector<torch::Tensor> Ua, Ub, Ya, Yb, full, usable;
    for (int k = 0; k < 2; ++k) {
        TORCH_CHECK(primes[k] > 2 && primes[k] < (int64_t(1) << 20) && nus[k] > 0 && nus[k] < primes[k],
                    "primes below 2^20 and their nonresidues");
        Ua.push_back(Ua_list[k].to(device, torch::kInt64).contiguous());
        Ub.push_back(Ub_list[k].to(device, torch::kInt64).contiguous());
        Ya.push_back(Ya_list[k].to(device, torch::kInt64).contiguous());
        Yb.push_back(Yb_list[k].to(device, torch::kInt64).contiguous());
        full.push_back(full_list[k].to(device, torch::kBool).contiguous());
        usable.push_back(usable_list[k].to(device, torch::kBool).contiguous());
        TORCH_CHECK(Ua[k].dim() == 3 && Ua[k].sizes() == Ub[k].sizes() && Ya[k].dim() == 3 &&
                        Ya[k].sizes() == Yb[k].sizes() && Ua[k].size(1) == Ya[k].size(1) &&
                        Ua[k].size(2) == Ya[k].size(2) && Ua[k].sizes() == Ua[0].sizes() &&
                        Ya[k].sizes() == Ya[0].sizes() && full[k].numel() == Ua[0].size(0) &&
                        usable[k].numel() == Ya[0].size(0), "U (nt x l x m), Y (ns x l x m), full (nt), usable (ns)");
    }
    const int64_t nt = Ua[0].size(0), ns = Ya[0].size(0), m = Ua[0].size(2);
    const int l = int(Ua[0].size(1));
    TORCH_CHECK(l >= 1 && l <= kMaxColumns && m < (int64_t(1) << 20), "1 to 8 source columns, m below 2^20");
    const c10::cuda::CUDAGuard guard(device);
    auto out = torch::empty({ns, nt}, torch::TensorOptions().dtype(torch::kBool).device(device));
    if (ns == 0 || nt == 0) return out;
    const dim3 threads(32, 8);
    const int64_t gx = (nt + 31) / 32;
    TORCH_CHECK(gx < (int64_t(1) << 31), "too many targets for one launch");
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device.index()).stream();
    const int64_t chunk = int64_t(65535) * 8;                 // (the sources of one launch: its grid y)
    for (int64_t s0 = 0; s0 < ns; s0 += chunk) {
        const int64_t gy = (std::min(chunk, ns - s0) + 7) / 8;
        pair_flags_kernel<<<dim3(unsigned(gx), unsigned(gy)), threads, 0, stream>>>(
            Ua[0].data_ptr<int64_t>(), Ub[0].data_ptr<int64_t>(), Ua[1].data_ptr<int64_t>(), Ub[1].data_ptr<int64_t>(),
            full[0].data_ptr<bool>(), full[1].data_ptr<bool>(), Ya[0].data_ptr<int64_t>(), Yb[0].data_ptr<int64_t>(),
            Ya[1].data_ptr<int64_t>(), Yb[1].data_ptr<int64_t>(), usable[0].data_ptr<bool>(),
            usable[1].data_ptr<bool>(), ns, nt, l, m, primes[0], primes[1], nus[0], nus[1], s0,
            out.data_ptr<bool>());
        const cudaError_t error = cudaGetLastError();
        TORCH_CHECK(error == cudaSuccess, "the pooled flags of the exact filter: ", cudaGetErrorString(error));
    }
    return out;
}

}  // namespace degenerate_field
