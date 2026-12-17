// The projections of the exact filter of the pairs with |r| = 1 (tenex/gaussian_te_degenerate.py, candidates) in one
// pass over the input on a GPU. For every variable v of a block, every delta d of the call and both primes p, the
// projection row j of the filter is
//     P[v][p][d][j] = sum over the samples k of R_p[j][k] * res_p(x_v[t_k + d])   (mod p)
// with res_p the residue of the integer of an input value (residue_rows: value * 2^149 = M 2^(E - 1) for float32,
// 2^1074 for float64, the sign as -1 mod p) and R_p the projection rows of the Projector (one group: the pooled
// samples). The smallest and largest input value of the samples at each delta give the columns constant over the
// samples (in the span of the intercept). Every sum is an exact integer: each product is below 2^34, the sums of a
// lane are reduced mod p before the warp and the atomic sums, so the values depend neither on the tiles, the devices
// nor the order of the blocks. The primes are 2^17 - c (c < 256), reduced by folding (2^17 = c mod p).
//
// The input stays on the host (float32 or float64, variables x time, or time x variables when sample_major) and goes
// to the device in tiles through two pinned staging buffers filled by host threads, while the kernels of the previous
// tile run: a tile is a block of whole variable rows (variables x time), or a block of whole sample rows (time x
// variables). Each CUDA block takes one piece: a range of at most `span` times within one segment, whose rows of R it
// keeps in shared memory.

namespace degenerate {

constexpr int kBlockThreads = 256;
constexpr int64_t kPieceSharedBytes = 40 * 1024;   // the rows of R of a piece in shared memory, at most

// a range of times t0 .. t1 within one segment: the times of its samples begin at `first` (start + lead), `count`
// samples from sample index `offset`; the samples that the times reach at every delta are k_lo .. k_hi
struct Piece {
    int64_t t0, t1, first, count, offset, k_lo, k_hi;
};

template <typename T> struct FloatBits;
template <> struct FloatBits<float> {
    using U = uint32_t;
    static constexpr int kMantissa = 23;
    static constexpr uint32_t kExponentMask = 0xFFu;
};
template <> struct FloatBits<double> {
    using U = unsigned long long;
    static constexpr int kMantissa = 52;
    static constexpr uint32_t kExponentMask = 0x7FFu;
};

__device__ __forceinline__ uint32_t to_bits(float v) { return __float_as_uint(v); }
__device__ __forceinline__ unsigned long long to_bits(double v) {
    return static_cast<unsigned long long>(__double_as_longlong(v));
}

// x mod p for p = 2^17 - c: x = h 2^17 + l = h c + l (mod p), folded until below 2^17, then one subtraction
__device__ __forceinline__ uint32_t fold(unsigned long long x, uint32_t p, uint32_t c) {
    while (x >> 17) x = (x >> 17) * c + (x & 0x1FFFFull);
    const uint32_t r = static_cast<uint32_t>(x);
    return r >= p ? r - p : r;
}

// the residues of an input value mod both primes (residue_rows of gaussian_te_degenerate)
template <typename T>
__device__ __forceinline__ void residues(T v, const uint32_t* pow2, int table, uint32_t p0, uint32_t c0, uint32_t p1,
                                         uint32_t c1, uint32_t& r0, uint32_t& r1) {
    using U = typename FloatBits<T>::U;
    const U bits = to_bits(v);
    const uint32_t e = static_cast<uint32_t>(bits >> FloatBits<T>::kMantissa) & FloatBits<T>::kExponentMask;
    const unsigned long long m = static_cast<unsigned long long>(bits & ((U(1) << FloatBits<T>::kMantissa) - 1)) |
                                 (e > 0 ? (1ull << FloatBits<T>::kMantissa) : 0ull);
    const bool negative = (bits >> (sizeof(U) * 8 - 1)) != 0;
    const int shift = e > 0 ? int(e) - 1 : 0;
    const uint32_t a0 = fold(static_cast<unsigned long long>(fold(m, p0, c0)) * __ldg(pow2 + shift), p0, c0);
    const uint32_t a1 = fold(static_cast<unsigned long long>(fold(m, p1, c1)) * __ldg(pow2 + table + shift), p1, c1);
    r0 = negative && a0 ? p0 - a0 : a0;
    r1 = negative && a1 ? p1 - a1 : a1;
}

// a key of a value whose unsigned order is the order of the values (the smallest and largest value of a column)
__device__ __forceinline__ unsigned long long order_key(double v) {
    const unsigned long long b = static_cast<unsigned long long>(__double_as_longlong(v));
    return (b >> 63) ? ~b : (b | (1ull << 63));
}

// The sums of one variable over the times of a piece that one thread (or the lanes of a warp) reads, for a pass of
// kColumns columns (delta d, projection row j) of the nd x m columns of a call: column v of the call is (v / m, v % m).
// The columns of a pass sit in registers (constant indices); a call of more columns takes several passes over the
// same times (their values from the caches). A column with j = 0 keeps the bounds of its delta.
constexpr int kColumns = 8;

struct Pass {
    unsigned long long a0[kColumns], a1[kColumns], low[kColumns], high[kColumns];
    int64_t delta[kColumns];
    int off0[kColumns], off1[kColumns];          // the shared rows of R of prime 0 and 1 (times len)
    bool live[kColumns], bounds[kColumns];

    __device__ __forceinline__ void set(int v0, int nd, int m, const int64_t* deltas, int64_t len) {
#pragma unroll
        for (int c = 0; c < kColumns; ++c) {
            const int v = v0 + c;
            live[c] = v < nd * m;
            const int d = live[c] ? v / m : 0, j = live[c] ? v - d * m : 0;
            delta[c] = __ldg(reinterpret_cast<const long long*>(deltas) + d);
            off0[c] = int(j * len);
            off1[c] = int((m + j) * len);
            bounds[c] = live[c] && j == 0;
            a0[c] = a1[c] = 0ull;
            low[c] = ~0ull;
            high[c] = 0ull;
        }
    }

    // the value x at time t (its residues r0, r1, its order key): every column whose sample t - d lies in the piece
    __device__ __forceinline__ void add(int64_t t, unsigned long long key, uint32_t r0, uint32_t r1, const Piece& pc,
                                        const int32_t* rs) {
#pragma unroll
        for (int c = 0; c < kColumns; ++c) {
            const int64_t s = t - delta[c] - pc.first;                 // the sample of the segment at the delta
            if (!live[c] || s < 0 || s >= pc.count) continue;
            const int kk = int(pc.offset + s - pc.k_lo);
            a0[c] += static_cast<unsigned long long>(r0) * static_cast<uint32_t>(rs[off0[c] + kk]);
            a1[c] += static_cast<unsigned long long>(r1) * static_cast<uint32_t>(rs[off1[c] + kk]);
            low[c] = key < low[c] ? key : low[c];
            high[c] = key > high[c] ? key : high[c];
        }
    }

    // the sums of the 32 lanes of a warp (each reduced mod p first: below 2^17, so 32 of them stay below 2^22)
    __device__ __forceinline__ void warp_reduce(uint32_t p0, uint32_t c0, uint32_t p1, uint32_t c1) {
#pragma unroll
        for (int c = 0; c < kColumns; ++c) {
            if (!live[c]) continue;                    // the same columns in every lane of the warp
            uint32_t v0 = fold(a0[c], p0, c0), v1 = fold(a1[c], p1, c1);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, o);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, o);
            }
            a0[c] = v0;
            a1[c] = v1;
            if (!bounds[c]) continue;
            unsigned long long lo = low[c], hi = high[c];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const unsigned long long l2 = __shfl_xor_sync(0xFFFFFFFFu, lo, o);
                const unsigned long long h2 = __shfl_xor_sync(0xFFFFFFFFu, hi, o);
                lo = l2 < lo ? l2 : lo;
                hi = h2 > hi ? h2 : hi;
            }
            low[c] = lo;
            high[c] = hi;
        }
    }

    // the sums mod p (below 2^17) and the bounds into those of the variable (atomic: exact integers, any order); acc of
    // a variable is (2 primes x nd x m), bounds (nd x 2)
    __device__ __forceinline__ void store(int v0, int nd, int m, unsigned long long* acc, unsigned long long* bounds_of,
                                          uint32_t p0, uint32_t c0, uint32_t p1, uint32_t c1) {
#pragma unroll
        for (int c = 0; c < kColumns; ++c) {
            if (!live[c]) continue;
            const int v = v0 + c;
            atomicAdd(acc + v, static_cast<unsigned long long>(fold(a0[c], p0, c0)));
            atomicAdd(acc + int64_t(nd) * m + v, static_cast<unsigned long long>(fold(a1[c], p1, c1)));
            if (bounds[c]) {
                const int d = v / m;
                if (low[c] != ~0ull) atomicMin(bounds_of + 2 * d, low[c]);
                if (high[c] != 0ull) atomicMax(bounds_of + 2 * d + 1, high[c]);
            }
        }
    }
};

// the rows of R that the samples of a piece reach, into shared memory: rs[(prime m + j) len + (k - k_lo)]
__device__ __forceinline__ void load_rows(const int32_t* R, int64_t n_samples, int m, const Piece& pc, int32_t* rs) {
    const int64_t len = pc.k_hi - pc.k_lo;
    for (int64_t i = threadIdx.x; i < 2 * int64_t(m) * len; i += blockDim.x) {
        const int64_t row = i / len;
        rs[i] = R[row * n_samples + pc.k_lo + (i - row * len)];
    }
    __syncthreads();
}

// variable rows (tile: `rows` rows of `width` values, time u0 at column 0): one warp for each variable of the tile in
// turn, its lanes over the times of the piece
template <typename T>
__global__ void __launch_bounds__(kBlockThreads) project_variable_rows(
        const T* tile, int rows, int64_t width, int64_t u0, const Piece* pieces, const int32_t* R, int64_t n_samples,
        const int64_t* deltas, int nd, int m, const uint32_t* pow2, int table, uint32_t p0, uint32_t c0, uint32_t p1,
        uint32_t c1, unsigned long long* acc, unsigned long long* bounds) {
    extern __shared__ int32_t rs[];
    const Piece pc = pieces[blockIdx.x];
    load_rows(R, n_samples, m, pc, rs);
    const int64_t len = pc.k_hi - pc.k_lo;
    const int lane = threadIdx.x & 31, warps = blockDim.x >> 5;
    for (int r = threadIdx.x >> 5; r < rows; r += warps) {
        const T* x = tile + int64_t(r) * width;
        for (int v0 = 0; v0 < nd * m; v0 += kColumns) {
            Pass pass;
            pass.set(v0, nd, m, deltas, len);
            for (int64_t t = pc.t0 + lane; t < pc.t1; t += 32) {
                const T v = x[t - u0];
                uint32_t r0, r1;
                residues(v, pow2, table, p0, c0, p1, c1, r0, r1);
                pass.add(t, order_key(double(v)), r0, r1, pc, rs);
            }
            pass.warp_reduce(p0, c0, p1, c1);
            if (lane == 0)
                pass.store(v0, nd, m, acc + int64_t(r) * 2 * nd * m, bounds + int64_t(r) * 2 * nd, p0, c0, p1, c1);
        }
    }
}

// sample rows (tile: the times u0 .. of a piece of whole sample rows, `rows` variables each): one thread for each
// variable, over every time of the piece
template <typename T>
__global__ void __launch_bounds__(kBlockThreads) project_sample_rows(
        const T* tile, int rows, int64_t u0, const Piece* pieces, const int32_t* R, int64_t n_samples,
        const int64_t* deltas, int nd, int m, const uint32_t* pow2, int table, uint32_t p0, uint32_t c0, uint32_t p1,
        uint32_t c1, unsigned long long* acc, unsigned long long* bounds) {
    extern __shared__ int32_t rs[];
    const Piece pc = pieces[blockIdx.x];
    load_rows(R, n_samples, m, pc, rs);
    const int64_t len = pc.k_hi - pc.k_lo;
    const int r = blockIdx.y * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    for (int v0 = 0; v0 < nd * m; v0 += kColumns) {
        Pass pass;
        pass.set(v0, nd, m, deltas, len);
        for (int64_t t = pc.t0; t < pc.t1; ++t) {
            const T v = tile[(t - u0) * int64_t(rows) + r];
            uint32_t r0, r1;
            residues(v, pow2, table, p0, c0, p1, c1, r0, r1);
            pass.add(t, order_key(double(v)), r0, r1, pc, rs);
        }
        pass.store(v0, nd, m, acc + int64_t(r) * 2 * nd * m, bounds + int64_t(r) * 2 * nd, p0, c0, p1, c1);
    }
}

// the projections (rows x 2 x nd x m, int64 below p) and the bounds (rows x nd x 2, float64) of the sums
__global__ void finish(const unsigned long long* acc, const unsigned long long* bounds, int64_t rows, int nd, int m,
                       uint32_t p0, uint32_t p1, int64_t* out, double* out_bounds) {
    const int64_t per = 2 * int64_t(nd) * m;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < rows * per; i += int64_t(gridDim.x) * blockDim.x) {
        const int prime = int((i % per) / (int64_t(nd) * m));
        out[i] = static_cast<int64_t>(acc[i] % (prime == 0 ? p0 : p1));
    }
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < rows * 2 * nd;
         i += int64_t(gridDim.x) * blockDim.x) {
        const unsigned long long key = bounds[i];
        const unsigned long long b = (key >> 63) ? (key & ~(1ull << 63)) : ~key;
        out_bounds[i] = __longlong_as_double(static_cast<long long>(b));
    }
}

__global__ void init_bounds(unsigned long long* bounds, int64_t count) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += int64_t(gridDim.x) * blockDim.x)
        bounds[i] = (i % 2 == 0) ? ~0ull : 0ull;
}

template <typename T>
void launch(bool sample_major, const T* tile, int rows, int64_t width, int64_t u0, const Piece* pieces, int64_t n_pieces,
            const int32_t* R, int64_t n_samples, const int64_t* deltas, int nd, int m, const uint32_t* pow2, int table,
            const uint32_t* primes, unsigned long long* acc, unsigned long long* bounds, size_t smem, cudaStream_t stream) {
    for (int64_t first = 0; first < n_pieces; first += 65535) {
        const unsigned count = unsigned(std::min<int64_t>(65535, n_pieces - first));
        if (sample_major)
            project_sample_rows<T><<<dim3(count, unsigned((rows + kBlockThreads - 1) / kBlockThreads)), kBlockThreads,
                                     smem, stream>>>(tile, rows, u0, pieces + first, R, n_samples, deltas, nd, m, pow2,
                                                     table, primes[0], primes[1], primes[2], primes[3], acc, bounds);
        else
            project_variable_rows<T><<<count, kBlockThreads, smem, stream>>>(
                tile, rows, width, u0, pieces + first, R, n_samples, deltas, nd, m, pow2, table, primes[0], primes[1],
                primes[2], primes[3], acc, bounds);
        GTE_CUDA_CHECK(cudaGetLastError());
    }
}

}  // namespace degenerate

// The projections of variables v0 .. v1 (variables x time input) or of every variable over the times u0 .. u1
// (sample_major input) for the exact filter: (P, bounds) on the device, P (variables x 2 x deltas x m, int64 below
// each prime) and bounds (variables x deltas x 2, float64: the smallest and largest value of the samples of the
// times u0 .. u1 at each delta, NaN where there is none). R: (2 m, n_samples) int32 on the device (the rows of the
// projector for each prime); starts, counts, offsets: the segments of the samples (int64, offsets n_segments + 1);
// primes: two primes 2^17 - c. staging_bytes bounds each of the two pinned and the two device tiles; available, the
// device bytes the call may take (the tiles are made smaller to fit it, down to one row of one piece).
std::tuple<torch::Tensor, torch::Tensor> degenerate_projections(
        torch::Tensor data, bool sample_major, int64_t v0, int64_t v1, int64_t u0, int64_t u1, torch::Tensor R,
        torch::Tensor starts_t, torch::Tensor counts_t, torch::Tensor offsets_t, int64_t lead,
        std::vector<int64_t> deltas_v, std::vector<int64_t> primes_v, int64_t staging_threads, int64_t staging_bytes,
        int64_t available) {
    using namespace degenerate;
    TORCH_CHECK(data.device().is_cpu() && data.dim() == 2 && data.is_contiguous() &&
                    (data.scalar_type() == torch::kFloat32 || data.scalar_type() == torch::kFloat64),
                "data must be a contiguous 2-D float32 or float64 CPU tensor");
    TORCH_CHECK(R.is_cuda() && R.scalar_type() == torch::kInt32 && R.dim() == 2 && R.is_contiguous(),
                "R must be a contiguous (2 m, n_samples) int32 CUDA tensor");
    const int64_t n_vars = sample_major ? data.size(1) : data.size(0), time = sample_major ? data.size(0) : data.size(1);
    const int m = int(R.size(0) / 2);
    const int64_t n_samples = R.size(1);
    const int nd = int(deltas_v.size());
    TORCH_CHECK(R.size(0) == 2 * m && m >= 1, "R: projection rows for each of two primes");
    TORCH_CHECK(nd >= 1, "at least one delta");
    TORCH_CHECK(primes_v.size() == 2, "two primes");
    uint32_t primes[4];
    for (int i = 0; i < 2; ++i) {
        const int64_t c = (int64_t(1) << 17) - primes_v[i];
        TORCH_CHECK(c >= 1 && c < 256, "the primes must be 2^17 - c with 1 <= c < 256");
        primes[2 * i] = uint32_t(primes_v[i]);
        primes[2 * i + 1] = uint32_t(c);
    }
    TORCH_CHECK(0 <= v0 && v0 <= v1 && v1 <= n_vars && 0 <= u0 && u0 <= u1 && u1 <= time, "ranges out of bounds");
    TORCH_CHECK(!sample_major || (v0 == 0 && v1 == n_vars), "sample_major: every variable");
    TORCH_CHECK(!sample_major || n_vars <= int64_t(65535) * kBlockThreads, "sample_major: at most ",
                int64_t(65535) * kBlockThreads, " variables");
    auto starts = starts_t.to(torch::kInt64).contiguous(), counts = counts_t.to(torch::kInt64).contiguous(),
         offsets = offsets_t.to(torch::kInt64).contiguous();
    const int64_t n_seg = starts.numel();
    TORCH_CHECK(counts.numel() == n_seg && offsets.numel() == n_seg + 1, "segments: starts, counts, offsets");
    const int64_t* sa = starts.data_ptr<int64_t>();
    const int64_t* sc = counts.data_ptr<int64_t>();
    const int64_t* so = offsets.data_ptr<int64_t>();
    TORCH_CHECK(so[n_seg] == n_samples, "R has ", n_samples, " columns, the segments ", so[n_seg], " samples");
    const int64_t dmin = *std::min_element(deltas_v.begin(), deltas_v.end());
    const int64_t dmax = *std::max_element(deltas_v.begin(), deltas_v.end());
    const c10::DeviceIndex device = R.device().index();
    c10::cuda::CUDAGuard guard(device);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device).stream();
    const bool f32 = data.scalar_type() == torch::kFloat32;
    const int64_t es = f32 ? 4 : 8;
    // pieces of at most `span` times (multiples of span, split at the segments): R rows of span + the delta range
    int64_t span = 1024;
    while (span > 256 && 8 * int64_t(m) * (span + dmax - dmin) > kPieceSharedBytes) span /= 2;
    const size_t smem = size_t(8) * m * (span + dmax - dmin);
    TORCH_CHECK(int64_t(smem) <= kPieceSharedBytes, "the rows of R of a piece take ", smem, " bytes of shared memory, ",
                "more than ", kPieceSharedBytes, " (projection rows ", m, ", deltas ", dmin, " to ", dmax, ")");
    std::vector<Piece> pieces;
    for (int64_t g = 0; g < n_seg; ++g) {
        const int64_t end = g + 1 < n_seg ? sa[g + 1] : time;
        const int64_t a = std::max(u0, sa[g]), b = std::min(u1, end);
        const int64_t first = sa[g] + lead;
        for (int64_t t0 = a; t0 < b;) {
            const int64_t t1 = std::min(b, (t0 / span + 1) * span);
            const int64_t lo = std::max<int64_t>(0, t0 - dmax - first), hi = std::min<int64_t>(sc[g], t1 - dmin - first);
            if (hi > lo) pieces.push_back(Piece{t0, t1, first, sc[g], so[g], so[g] + lo, so[g] + hi});
            t0 = t1;
        }
    }
    const int64_t rows = v1 - v0;
    auto i64 = torch::TensorOptions().dtype(torch::kInt64).device(R.device());
    torch::Tensor out = torch::zeros({rows, 2, nd, m}, i64);
    torch::Tensor out_bounds = torch::empty({rows, nd, 2}, torch::TensorOptions().dtype(torch::kFloat64).device(R.device()));
    if (rows == 0) return {out, out_bounds};
    // the exponent tables of both primes (2^e mod p, e below 256 or 2048)
    const int table = f32 ? 256 : 2048;
    torch::Tensor pow2_h = torch::empty({2 * table}, torch::kInt32);
    for (int i = 0; i < 2; ++i) {
        uint64_t v = 1;
        for (int e = 0; e < table; ++e) {
            pow2_h.data_ptr<int32_t>()[i * table + e] = int32_t(v);
            v = v * 2 % primes[2 * i];
        }
    }
    torch::Tensor pow2 = pow2_h.to(R.device());
    torch::Tensor deltas = torch::tensor(deltas_v, torch::kInt64).to(R.device());
    torch::Tensor pieces_d = torch::empty({int64_t(pieces.size() * sizeof(Piece))}, torch::kUInt8);
    if (!pieces.empty()) std::memcpy(pieces_d.data_ptr(), pieces.data(), pieces.size() * sizeof(Piece));
    pieces_d = pieces_d.to(R.device());
    const Piece* pieces_dev = reinterpret_cast<const Piece*>(pieces_d.data_ptr());
    torch::Tensor acc = torch::zeros({rows, 2, nd, m}, i64);
    torch::Tensor bounds = torch::empty({rows, nd, 2}, i64);
    init_bounds<<<std::max<int64_t>(1, std::min<int64_t>(4096, (rows * nd * 2 + 255) / 256)), 256, 0, stream>>>(
        reinterpret_cast<unsigned long long*>(bounds.data_ptr<int64_t>()), rows * nd * 2);
    GTE_CUDA_CHECK(cudaGetLastError());
    // tiles: whole variable rows of the times u0 .. u1 (a row longer than a tile: times in multiples of span), or whole
    // sample rows (times in multiples of span); two pinned and two device tiles of tile_bytes, within `available`
    const int64_t unit_row = sample_major ? n_vars * es : (u1 - u0) * es;
    int64_t tile_bytes = std::max<int64_t>(staging_bytes, sample_major ? span * unit_row : span * es);
    const int64_t fixed = int64_t(pieces.size() * sizeof(Piece)) + 2 * table * 4 + rows * 2 * nd * (2 * m + 2) * 8 +
                          4 * 512;
    if (available > 0) tile_bytes = std::min<int64_t>(tile_bytes, (available - fixed) / 2);
    const int64_t smallest = sample_major ? span * unit_row : span * es;
    TORCH_CHECK(tile_bytes >= smallest, "the exact filter needs ", 2 * smallest + fixed, " device bytes for its smallest "
                "tiles, and the device has ", available, " bytes for it");
    struct Tile { int64_t r0, r1, c0, c1; };
    std::vector<Tile> tiles;
    if (sample_major) {
        const int64_t per = std::max<int64_t>(1, tile_bytes / (span * unit_row)) * span;    // times of a tile
        for (int64_t c0 = u0; c0 < u1;) {
            const int64_t c1 = std::min(u1, (c0 / per + 1) * per);
            tiles.push_back(Tile{0, n_vars, c0, c1});
            c0 = c1;
        }
    } else if (unit_row <= tile_bytes) {
        const int64_t per = std::max<int64_t>(1, tile_bytes / unit_row);                  // rows of a tile
        for (int64_t r0 = v0; r0 < v1; r0 += per) tiles.push_back(Tile{r0, std::min(v1, r0 + per), u0, u1});
    } else {
        const int64_t per = std::max<int64_t>(1, tile_bytes / (span * es)) * span;           // times of one row
        for (int64_t r0 = v0; r0 < v1; ++r0)
            for (int64_t c0 = u0; c0 < u1;) {
                const int64_t c1 = std::min(u1, (c0 / per + 1) * per);
                tiles.push_back(Tile{r0, r0 + 1, c0, c1});
                c0 = c1;
            }
    }
    int64_t largest = 0;
    for (const Tile& tl : tiles)
        largest = std::max(largest, sample_major ? (tl.c1 - tl.c0) * unit_row : (tl.r1 - tl.r0) * (tl.c1 - tl.c0) * es);
    auto u8 = torch::TensorOptions().dtype(torch::kUInt8);
    torch::Tensor host[2], dev[2];
    const int n_buf = tiles.size() > 1 ? 2 : 1;
    for (int i = 0; i < n_buf; ++i) {
        host[i] = torch::empty({largest}, u8.pinned_memory(true));
        dev[i] = torch::empty({largest}, u8.device(R.device()));
    }
    cudaStream_t copy_stream = c10::cuda::getStreamFromPool(false, device).stream();
    cudaEvent_t copied[2], used[2], ready;
    for (int i = 0; i < 2; ++i) {
        GTE_CUDA_CHECK(cudaEventCreateWithFlags(&copied[i], cudaEventDisableTiming));
        GTE_CUDA_CHECK(cudaEventCreateWithFlags(&used[i], cudaEventDisableTiming));
    }
    GTE_CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    GTE_CUDA_CHECK(cudaEventRecord(ready, stream));                     // the buffers made on the compute stream
    GTE_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, ready, 0));
    const char* src = static_cast<const char*>(data.data_ptr());
    const int64_t threads = std::max<int64_t>(1, staging_threads);
    // the pieces of a tile: those within its times (the pieces are sorted by time within each segment, and the
    // segments by time, so the pieces of a tile are a contiguous run)
    auto piece_range = [&](int64_t c0, int64_t c1) {
        auto lo = std::lower_bound(pieces.begin(), pieces.end(), c0, [](const Piece& p, int64_t t) { return p.t0 < t; });
        auto hi = std::lower_bound(pieces.begin(), pieces.end(), c1, [](const Piece& p, int64_t t) { return p.t0 < t; });
        return std::make_pair(int64_t(lo - pieces.begin()), int64_t(hi - pieces.begin()));
    };
    bool host_used[2] = {false, false};
    for (size_t i = 0; i < tiles.size(); ++i) {
        const Tile tl = tiles[i];
        const int b = int(i % size_t(n_buf));
        if (host_used[b]) GTE_CUDA_CHECK(cudaEventSynchronize(copied[b]));      // the last H2D of this pinned tile
        char* dst = static_cast<char*>(host[b].data_ptr());
        int64_t bytes;
        std::vector<std::pair<int64_t, int64_t>> parts;      // (destination offset, source offset) of copy units
        int64_t unit;                                        // bytes of a copy unit
        if (sample_major) {
            bytes = (tl.c1 - tl.c0) * unit_row;
            unit = bytes;
            parts.push_back({0, tl.c0 * unit_row});
        } else {
            const int64_t row_bytes = (tl.c1 - tl.c0) * es;
            bytes = (tl.r1 - tl.r0) * row_bytes;
            unit = row_bytes;
            for (int64_t r = tl.r0; r < tl.r1; ++r)
                parts.push_back({(r - tl.r0) * row_bytes, (r * time + tl.c0) * es});
        }
        // host threads copy equal byte ranges of the units into the pinned tile
        auto copy_range = [&](int64_t lo, int64_t hi) {
            for (int64_t x = lo; x < hi;) {
                const int64_t part = x / unit, within = x - part * unit;
                const int64_t n = std::min(hi - x, unit - within);
                std::memcpy(dst + parts[size_t(part)].first + within, src + parts[size_t(part)].second + within, size_t(n));
                x += n;
            }
        };
        const int64_t nt = std::max<int64_t>(1, std::min<int64_t>(threads, bytes / (1 << 20)));
        // (through the pool helpers of the package, thread_group.h: joined also when the copy of this thread throws)
        std::vector<std::thread> pool;
        {
            const tenex_threads::JoinOnExit joined_pool(pool);
            for (int64_t t = 1; t < nt; ++t)
                tenex_threads::start(pool, copy_range, bytes * t / nt, bytes * (t + 1) / nt);
            copy_range(0, bytes / nt);
            tenex_threads::join_all(pool);
        }
        host_used[b] = true;
        if (i >= size_t(n_buf)) GTE_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, used[b], 0));   // the kernels of i - 2
        GTE_CUDA_CHECK(cudaMemcpyAsync(dev[b].data_ptr(), dst, size_t(bytes), cudaMemcpyHostToDevice, copy_stream));
        GTE_CUDA_CHECK(cudaEventRecord(copied[b], copy_stream));
        GTE_CUDA_CHECK(cudaStreamWaitEvent(stream, copied[b], 0));
        const auto range = piece_range(tl.c0, tl.c1);
        const int rows_tile = int(sample_major ? n_vars : tl.r1 - tl.r0);
        unsigned long long* acc_tile = reinterpret_cast<unsigned long long*>(acc.data_ptr<int64_t>()) +
                                       (sample_major ? 0 : (tl.r0 - v0) * 2 * nd * m);
        unsigned long long* bounds_tile = reinterpret_cast<unsigned long long*>(bounds.data_ptr<int64_t>()) +
                                          (sample_major ? 0 : (tl.r0 - v0) * 2 * nd);
        if (range.second > range.first) {
            if (f32)
                launch<float>(sample_major, static_cast<const float*>(dev[b].data_ptr()), rows_tile, tl.c1 - tl.c0,
                              tl.c0, pieces_dev + range.first, range.second - range.first, R.data_ptr<int32_t>(),
                              n_samples, deltas.data_ptr<int64_t>(), nd, m,
                              reinterpret_cast<const uint32_t*>(pow2.data_ptr<int32_t>()), table, primes, acc_tile,
                              bounds_tile, smem, stream);
            else
                launch<double>(sample_major, static_cast<const double*>(dev[b].data_ptr()), rows_tile,
                               tl.c1 - tl.c0, tl.c0, pieces_dev + range.first, range.second - range.first,
                               R.data_ptr<int32_t>(), n_samples, deltas.data_ptr<int64_t>(), nd, m,
                               reinterpret_cast<const uint32_t*>(pow2.data_ptr<int32_t>()), table, primes, acc_tile,
                               bounds_tile, smem, stream);
        }
        GTE_CUDA_CHECK(cudaEventRecord(used[b], stream));
    }
    finish<<<std::max<int64_t>(1, std::min<int64_t>(4096, (rows * 2 * nd * m + 255) / 256)), 256, 0, stream>>>(
        reinterpret_cast<const unsigned long long*>(acc.data_ptr<int64_t>()),
        reinterpret_cast<const unsigned long long*>(bounds.data_ptr<int64_t>()), rows, nd, m, primes[0], primes[2],
        out.data_ptr<int64_t>(), out_bounds.data_ptr<double>());
    GTE_CUDA_CHECK(cudaGetLastError());
    // the pinned and device tiles are released after the work of this stream (the caching allocators)
    GTE_CUDA_CHECK(cudaStreamSynchronize(stream));
    GTE_CUDA_CHECK(cudaStreamSynchronize(copy_stream));
    for (int i = 0; i < 2; ++i) {
        cudaEventDestroy(copied[i]);
        cudaEventDestroy(used[i]);
    }
    cudaEventDestroy(ready);
    return {out, out_bounds};
}

// ---------------------------------------------------------------- the steps of the exact filter on a GPU
// The products of the projections (Projector.project and project_many of gaussian_te_degenerate, the parts of the
// surrogate filter), the projections from the CSR by variable (_csr_projections) and the determinant step of the
// pairs (_pair_flags) as kernels of their own, with integer arithmetic only: every value is a residue
// below a prime p < 2^20 (two primes 2^17 - c), every product of two residues is below 2^40 and the sums are kept in
// unsigned 64-bit integers reduced mod p before they could reach 2^63, so every result is the exact residue whatever
// the blocks and the launch shapes. No library picks a kernel for the shapes of a call, and no buffer beyond the
// outputs is made.
namespace degenerate_steps {

constexpr int kTile = 16;

// out[r][c] = (out[r][c] + sum over k of A[r][k] * B[k][c]) mod p (A rows x K, B K x C and out rows x C, int64
// residues below p, any strides; columns c0 .. c0 + gridDim.y * kTile - 1 of this launch)
__global__ void modp_product_add(const int64_t* __restrict__ A, int64_t a_row, int64_t a_col,
                                 const int64_t* __restrict__ B, int64_t b_row, int64_t b_col, int64_t rows, int64_t K,
                                 int64_t C, int64_t c0, unsigned long long p, int64_t* __restrict__ out, int64_t o_row,
                                 int64_t o_col) {
    __shared__ uint32_t as[kTile][kTile + 1];
    __shared__ uint32_t bs[kTile][kTile + 1];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int64_t r = int64_t(blockIdx.x) * kTile + ty;
    const int64_t c = c0 + int64_t(blockIdx.y) * kTile + tx;
    const int64_t cb = c0 + int64_t(blockIdx.y) * kTile + ty;      // (the column that this thread loads of B)
    unsigned long long acc = 0ull;
    for (int64_t k0 = 0; k0 < K; k0 += kTile) {
        const int64_t ka = k0 + tx, kb = k0 + tx;
        as[ty][tx] = (r < rows && ka < K) ? static_cast<uint32_t>(A[r * a_row + ka * a_col]) : 0u;
        bs[tx][ty] = (kb < K && cb < C) ? static_cast<uint32_t>(B[kb * b_row + cb * b_col]) : 0u;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kTile; ++k) acc += static_cast<unsigned long long>(as[ty][k]) * bs[k][tx];
        __syncthreads();
        if (acc >> 62) acc %= p;                       // (a tile adds below 2^44: no sum reaches 2^63)
    }
    if (r < rows && c < C) {
        int64_t* o = out + r * o_row + c * o_col;
        *o = static_cast<int64_t>((static_cast<unsigned long long>(*o) + acc % p) % p);
    }
}

__device__ __forceinline__ int64_t residue(int64_t value, int64_t p) {
    const int64_t r = value % p;
    return r < 0 ? r + p : r;
}

// det(M) mod p of an l x l matrix of residues (l <= 4): the Laplace expansion along the 2 x 2 minors of the first
// two rows, the expansion of determinant_mod of gaussian_te_cpu.cpp
__device__ __forceinline__ int64_t determinant_mod(const int64_t* M, int l, int64_t p) {
    auto minor = [&](int r0, int r1, int a, int b) {
        return residue(M[r0 * l + a] * M[r1 * l + b] - M[r0 * l + b] * M[r1 * l + a], p);
    };
    if (l == 1) return M[0];
    if (l == 2) return minor(0, 1, 0, 1);
    if (l == 3)
        return residue(M[6] * minor(0, 1, 1, 2) - M[7] * minor(0, 1, 0, 2) + M[8] * minor(0, 1, 0, 1), p);
    int64_t out = 0;
    for (int a = 0; a < 4; ++a)
        for (int b = a + 1; b < 4; ++b) {
            int c = -1, d = -1;
            for (int j = 0; j < 4; ++j)
                if (j != a && j != b) {
                    if (c < 0) c = j; else d = j;
                }
            const int64_t term = minor(0, 1, a, b) * minor(2, 3, c, d);
            out += ((a + b) % 2 == 0) ? -term : term;
        }
    return residue(out, p);
}

// det(U_t Y_s^T) mod p of a pair in a group (u, y: l x m residues of the target null space and the source)
__device__ __forceinline__ int64_t pair_determinant(const int64_t* u, const int64_t* y, int l, int64_t m, int64_t p) {
    int64_t M[16];
    for (int a = 0; a < l; ++a)
        for (int b = 0; b < l; ++b) {
            unsigned long long acc = 0ull;
            for (int64_t c = 0; c < m; ++c) {
                acc += static_cast<unsigned long long>(u[a * m + c]) * static_cast<unsigned long long>(y[b * m + c]);
                if (acc >> 62) acc %= static_cast<unsigned long long>(p);
            }
            M[a * l + b] = static_cast<int64_t>(acc % static_cast<unsigned long long>(p));
        }
    return determinant_mod(M, l, p);
}

// the flags of the pairs (source s, target t) of one set (degenerate_pair_flags of gaussian_te_cpu.cpp): a group of
// kind 2 whose determinant is not 0 mod either prime leaves the pair out (flat_free false); for the other pairs the
// sums mod p over the groups of kind 1 decide d_zero (0 mod both primes), false also when a group of kind 1 has every
// source column constant (all_constant, when given: the condition of pair_mask). A group where a source column is
// constant (constant) has determinant 0 and is not read.
__global__ void pair_flags(const int64_t* __restrict__ U0, const int64_t* __restrict__ U1,
                           const int64_t* __restrict__ Y0, const int64_t* __restrict__ Y1,
                           const int8_t* __restrict__ kind, const bool* __restrict__ constant,
                           const bool* __restrict__ all_constant, int64_t ns, int64_t nt, int64_t G, int l,
                           int64_t m, int64_t p0, int64_t p1, int64_t s0, bool* __restrict__ d_zero,
                           bool* __restrict__ flat_free) {
    const int64_t t = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t s = s0 + int64_t(blockIdx.y) * blockDim.y + threadIdx.y;
    if (t >= nt || s >= ns) return;
    const int64_t block = int64_t(l) * m;
    bool free = true;
    for (int64_t g = 0; g < G && free; ++g) {
        if (kind[t * G + g] != 2 || constant[s * G + g]) continue;
        const int64_t ut = (t * G + g) * block, ys = (s * G + g) * block;
        free = pair_determinant(U0 + ut, Y0 + ys, l, m, p0) == 0 && pair_determinant(U1 + ut, Y1 + ys, l, m, p1) == 0;
    }
    flat_free[s * nt + t] = free;
    if (!free) {
        d_zero[s * nt + t] = false;
        return;
    }
    int64_t d0 = 0, d1 = 0;
    bool conflict = false;
    for (int64_t g = 0; g < G; ++g) {
        if (kind[t * G + g] != 1) continue;
        if (all_constant != nullptr && all_constant[s * G + g]) conflict = true;
        if (constant[s * G + g]) continue;
        const int64_t ut = (t * G + g) * block, ys = (s * G + g) * block;
        d0 = (d0 + pair_determinant(U0 + ut, Y0 + ys, l, m, p0)) % p0;
        d1 = (d1 + pair_determinant(U1 + ut, Y1 + ys, l, m, p1)) % p1;
    }
    d_zero[s * nt + t] = d0 == 0 && d1 == 0 && !conflict;
}


// the residues mod p0 and p1 of the integer of a float32 or float64 value (residue_rows of gaussian_te_degenerate): a
// value is an integer M times 2^(E - bias) with its biased exponent E (E >= 1, or E = 1 for subnormals) and M of 24
// (53) bits, so value * 2^bias' = M 2^(E - 1); pow0 and pow1 hold 2^i mod p0 and mod p1
template <typename F>
__device__ __forceinline__ void value_residues(F value, const int64_t* __restrict__ pow0,
                                               const int64_t* __restrict__ pow1, int64_t p0, int64_t p1, int64_t& r0,
                                               int64_t& r1) {
    uint64_t m, e;
    bool negative;
    if constexpr (sizeof(F) == 4) {
        const uint32_t bits = __float_as_uint(value);
        e = (bits >> 23) & 0xFFu;
        m = (bits & 0x7FFFFFu) | (e > 0 ? (1u << 23) : 0u);
        negative = (bits >> 31) != 0;
    } else {
        const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(value));
        e = (bits >> 52) & 0x7FFull;
        m = (bits & 0xFFFFFFFFFFFFFull) | (e > 0 ? (1ull << 52) : 0ull);
        negative = (bits >> 63) != 0;
    }
    const uint64_t shift = e > 0 ? e - 1 : 0;
    const int64_t v0 = int64_t((m % uint64_t(p0)) * uint64_t(pow0[shift]) % uint64_t(p0));
    const int64_t v1 = int64_t((m % uint64_t(p1)) * uint64_t(pow1[shift]) % uint64_t(p1));
    r0 = (negative && v0 != 0) ? p0 - v0 : v0;
    r1 = (negative && v1 != 0) ? p1 - v1 : v1;
}

// the residues of the values of a (rows x cols) array, any strides (value_residues)
template <typename F>
__global__ void residues(const F* __restrict__ x, int64_t rows, int64_t cols, int64_t x_row, int64_t x_col,
                         const int64_t* __restrict__ pow0, const int64_t* __restrict__ pow1, int64_t p0, int64_t p1,
                         int64_t* __restrict__ out0, int64_t* __restrict__ out1) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    const int64_t r = i / cols, c = i % cols;
    value_residues(x[r * x_row + c * x_col], pow0, pow1, p0, p1, out0[i], out1[i]);
}

constexpr int kCsrThreads = 256;       // threads of a block of csr_projections
constexpr int kCsrEntries = 256;       // entries of a row in shared memory at a time

// the segment of time t: the last segment that starts at or before t, the first when none does (the searchsorted of
// _csr_projections)
__device__ __forceinline__ int64_t segment_of(const int64_t* __restrict__ starts, int64_t n_seg, int64_t t) {
    int64_t lo = 0, hi = n_seg;
    while (lo < hi) {
        const int64_t mid = (lo + hi) >> 1;
        if (starts[mid] <= t)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo > 0 ? lo - 1 : 0;
}

// the smallest and largest of two values, NaN when either is NaN (the amin and amax of PyTorch)
__device__ __forceinline__ double low_of(double a, double b) { return (b < a || b != b) ? b : a; }
__device__ __forceinline__ double high_of(double a, double b) { return (b > a || b != b) ? b : a; }

// The projections mod both primes and the constant flags of the variables of a CSR by variable (_csr_projections of
// gaussian_te_degenerate), one block for each variable v (v0 + blockIdx.x): for each delta d and projection row j
//     P_p[d][v][j] = sum over the entries e of row v whose time idx[e] - d is sample k of R_p[j][k] * res_p(val[e])
// (mod p), and v is constant over the samples at d when no entry reaches a sample or when every sample has an entry
// and their smallest and largest values are equal. The block reads the entries of its row in tiles (their times,
// residues and values in shared memory) and takes the nd x m columns (d, j) in passes of at most blockDim.x columns,
// `groups` threads for each column over the entries of a tile; a sum stays in an unsigned 64-bit integer reduced mod p
// before it could reach 2^63 (each product is below 2^34), and the sums of the groups (each below p) are added in a
// fixed order, so every value is exact whatever the launch. seg: (4 x n_seg) the start of each segment, the time of
// its first sample, its samples and the index of its first sample. P (nd x n x m) and constant (nd x n).
template <typename I, typename F>
__global__ void __launch_bounds__(kCsrThreads) csr_projections(
        const int64_t* __restrict__ ptr, const I* __restrict__ idx, int64_t idx_stride, const F* __restrict__ val,
        int64_t val_stride, const int64_t* __restrict__ R0, int64_t r0_row, int64_t r0_col,
        const int64_t* __restrict__ R1, int64_t r1_row, int64_t r1_col, const int64_t* __restrict__ seg, int64_t n_seg,
        const int64_t* __restrict__ deltas, int nd, int m, const int64_t* __restrict__ pow0,
        const int64_t* __restrict__ pow1, int64_t p0, int64_t p1, int64_t total, int64_t n, int64_t v0,
        int64_t* __restrict__ P0, int64_t* __restrict__ P1, bool* __restrict__ constant) {
    __shared__ int64_t times[kCsrEntries];
    __shared__ uint32_t res0[kCsrEntries], res1[kCsrEntries];
    __shared__ double values[kCsrEntries];
    __shared__ unsigned long long sum0[kCsrThreads], sum1[kCsrThreads];
    __shared__ long long hits_of[kCsrThreads];
    __shared__ double lows[kCsrThreads], highs[kCsrThreads];
    const double inf = __longlong_as_double(0x7FF0000000000000ll);
    const int64_t v = v0 + blockIdx.x;
    const int64_t e0 = ptr[v], e1 = ptr[v + 1];
    const int64_t* starts = seg;
    const int64_t* first = seg + n_seg;
    const int64_t* counts = seg + 2 * n_seg;
    const int64_t* offsets = seg + 3 * n_seg;
    const int columns = nd * m;
    const int width = columns < int(blockDim.x) ? columns : int(blockDim.x);       // columns of a pass
    const int groups = int(blockDim.x) / width;                                     // threads of a column
    // (the threads of a column are adjacent: they read adjacent entries of the tile and of the row of R)
    const int col = int(threadIdx.x) / groups, group = int(threadIdx.x) % groups;
    for (int c0 = 0; c0 < columns; c0 += width) {
        const int c = c0 + col;
        const bool live = col < width && c < columns;
        const int d = live ? c / m : 0, j = live ? c - d * m : 0;
        const bool bounds = live && j == 0;            // the column of each delta that keeps its flags
        const int64_t delta = deltas[d];
        unsigned long long a0 = 0ull, a1 = 0ull;
        long long hits = 0;
        double low = inf, high = -inf;
        for (int64_t base = e0; base < e1; base += kCsrEntries) {
            const int count = int(e1 - base < kCsrEntries ? e1 - base : kCsrEntries);
            __syncthreads();                           // (the tile before is read)
            for (int i = threadIdx.x; i < count; i += blockDim.x) {
                const F x = val[(base + i) * val_stride];
                int64_t r0, r1;
                value_residues(x, pow0, pow1, p0, p1, r0, r1);
                times[i] = int64_t(idx[(base + i) * idx_stride]);
                res0[i] = uint32_t(r0);
                res1[i] = uint32_t(r1);
                values[i] = double(x);
            }
            __syncthreads();
            if (!live) continue;
            for (int i = group; i < count; i += groups) {
                const int64_t t = times[i] - delta;
                const int64_t g = segment_of(starts, n_seg, t);
                const int64_t s = t - first[g];
                if (s < 0 || s >= counts[g]) continue;
                const int64_t k = offsets[g] + s;
                a0 += static_cast<unsigned long long>(res0[i]) *
                      static_cast<unsigned long long>(R0[j * r0_row + k * r0_col]);
                a1 += static_cast<unsigned long long>(res1[i]) *
                      static_cast<unsigned long long>(R1[j * r1_row + k * r1_col]);
                if (a0 >> 62) a0 %= static_cast<unsigned long long>(p0);
                if (a1 >> 62) a1 %= static_cast<unsigned long long>(p1);
                if (bounds) {
                    ++hits;
                    low = low_of(low, values[i]);
                    high = high_of(high, values[i]);
                }
            }
        }
        sum0[threadIdx.x] = live ? a0 % static_cast<unsigned long long>(p0) : 0ull;
        sum1[threadIdx.x] = live ? a1 % static_cast<unsigned long long>(p1) : 0ull;
        hits_of[threadIdx.x] = hits;
        lows[threadIdx.x] = low;
        highs[threadIdx.x] = high;
        __syncthreads();
        if (live && group == 0) {
            unsigned long long t0 = 0ull, t1 = 0ull;
            long long h = 0;
            double lo = inf, hi = -inf;
            for (int g = 0; g < groups; ++g) {
                const int at = col * groups + g;
                t0 += sum0[at];
                t1 += sum1[at];
                h += hits_of[at];
                lo = low_of(lo, lows[at]);
                hi = high_of(hi, highs[at]);
            }
            const int64_t o = (int64_t(d) * n + v) * m + j;
            P0[o] = static_cast<int64_t>(t0 % static_cast<unsigned long long>(p0));
            P1[o] = static_cast<int64_t>(t1 % static_cast<unsigned long long>(p1));
            if (bounds) constant[int64_t(d) * n + v] = h == 0 || (h == total && lo == hi);
        }
        __syncthreads();                               // (the sums of this pass are read)
    }
}

__device__ __forceinline__ int64_t inverse_mod(int64_t a, int64_t p) {
    uint64_t result = 1, base = uint64_t(a) % uint64_t(p), e = uint64_t(p - 2);
    while (e) {
        if (e & 1) result = result * base % uint64_t(p);
        base = base * base % uint64_t(p);
        e >>= 1;
    }
    return int64_t(result);
}

// the left null space mod p of W (B x m x q) of each batch (_left_null of gaussian_te_degenerate), one thread for each
// batch: the Gauss-Jordan elimination of A = W^T (q x m, residues, in the workspace A) in the order of _left_null (the
// pivot of column j the first row at or below the rank with an entry other than 0), then for a batch of rank q the
// l vectors of its first l free columns (U, B x l x m; 0 for the other batches) and full
__global__ void left_null(const int64_t* __restrict__ W, int64_t w_b, int64_t w_m, int64_t w_q, int64_t B, int64_t m,
                          int64_t q, int l, int64_t p, int64_t* __restrict__ A, int64_t* __restrict__ pivcol,
                          int64_t* __restrict__ U, bool* __restrict__ full) {
    const int64_t b = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int64_t* a = A + b * q * m;
    int64_t* pc = pivcol + b * q;
    for (int64_t r = 0; r < q; ++r)
        for (int64_t c = 0; c < m; ++c) a[r * m + c] = residue(W[b * w_b + c * w_m + r * w_q], p);
    int64_t rank = 0;
    for (int64_t j = 0; j < m && rank < q; ++j) {
        int64_t piv = -1;
        for (int64_t r = rank; r < q; ++r)
            if (a[r * m + j] != 0) {
                piv = r;
                break;
            }
        if (piv < 0) continue;
        if (piv != rank)
            for (int64_t c = 0; c < m; ++c) {
                const int64_t t = a[rank * m + c];
                a[rank * m + c] = a[piv * m + c];
                a[piv * m + c] = t;
            }
        const int64_t inv = inverse_mod(a[rank * m + j], p);
        for (int64_t c = 0; c < m; ++c) a[rank * m + c] = a[rank * m + c] * inv % p;
        for (int64_t r = 0; r < q; ++r) {
            const int64_t f = r == rank ? 0 : a[r * m + j];
            if (f == 0) continue;
            for (int64_t c = 0; c < m; ++c) a[r * m + c] = residue(a[r * m + c] - f * a[rank * m + c] % p, p);
        }
        pc[rank] = j;
        ++rank;
    }
    int64_t* u = U + b * int64_t(l) * m;
    for (int64_t i = 0; i < int64_t(l) * m; ++i) u[i] = 0;
    full[b] = rank == q;
    if (rank != q) return;
    int found = 0;
    for (int64_t c = 0; c < m && found < l; ++c) {
        bool pivot = false;
        for (int64_t i = 0; i < q; ++i) pivot = pivot || pc[i] == c;
        if (pivot) continue;
        int64_t* row = u + int64_t(found) * m;
        row[c] = 1;
        for (int64_t i = 0; i < q; ++i) row[pc[i]] = residue(-a[i * m + c], p);
        ++found;
    }
}

}  // namespace degenerate_steps

// out = (out + A B) mod p in place, of A (rows x K), B (K x C) and out (rows x C), int64 CUDA tensors of residues
// below p on one device (any strides; out may be a view), with exact integer sums (degenerate_steps::modp_product_add)
void degenerate_product_add(torch::Tensor A, torch::Tensor B, int64_t p, torch::Tensor out) {
    TORCH_CHECK(A.is_cuda() && B.is_cuda() && out.is_cuda() && A.device() == B.device() && A.device() == out.device(),
                "A, B and out must be CUDA tensors of one device");
    TORCH_CHECK(A.scalar_type() == torch::kInt64 && B.scalar_type() == torch::kInt64 &&
                    out.scalar_type() == torch::kInt64 && A.dim() == 2 && B.dim() == 2 && out.dim() == 2 &&
                    A.size(1) == B.size(0) && out.size(0) == A.size(0) && out.size(1) == B.size(1),
                "A (rows x K), B (K x C) and out (rows x C) must be 2-D int64 tensors");
    TORCH_CHECK(p > 1 && p < (int64_t(1) << 20), "a prime below 2^20");
    const c10::cuda::CUDAGuard guard(A.device());
    const int64_t rows = A.size(0), K = A.size(1), C = B.size(1);
    if (rows == 0 || C == 0 || K == 0) return;
    const int64_t kTile = degenerate_steps::kTile;
    const int64_t gx = (rows + kTile - 1) / kTile;
    TORCH_CHECK(gx < (int64_t(1) << 31), "too many rows for one launch");
    const dim3 threads(degenerate_steps::kTile, degenerate_steps::kTile);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(A.device().index()).stream();
    const int64_t chunk = 65535 * kTile;                      // (the columns of one launch: its grid y)
    for (int64_t c0 = 0; c0 < C; c0 += chunk) {
        const int64_t gy = (std::min(chunk, C - c0) + kTile - 1) / kTile;
        degenerate_steps::modp_product_add<<<dim3(unsigned(gx), unsigned(gy)), threads, 0, stream>>>(
            A.data_ptr<int64_t>(), A.stride(0), A.stride(1), B.data_ptr<int64_t>(), B.stride(0), B.stride(1), rows,
            K, C, c0, static_cast<unsigned long long>(p), out.data_ptr<int64_t>(), out.stride(0), out.stride(1));
        GTE_CUDA_CHECK(cudaGetLastError());
    }
}

// (d_zero, flat_free) (ns x nt bool) of one set of pairs on a GPU (degenerate_steps::pair_flags): U and Y one
// (nt x G x l x m) and one (ns x G x l x m) int64 tensor for each of the two primes, kind (nt x G) int8, constant
// (ns x G) bool, all_constant (ns x G) bool or an empty tensor, all on one CUDA device
std::vector<torch::Tensor> degenerate_pair_flags(std::vector<torch::Tensor> U_list, std::vector<torch::Tensor> Y_list,
                                                 torch::Tensor kind_t, torch::Tensor constant_t,
                                                 torch::Tensor all_constant_t, std::vector<int64_t> primes) {
    TORCH_CHECK(U_list.size() == 2 && Y_list.size() == 2 && primes.size() == 2, "one U, one Y and one prime each");
    std::vector<torch::Tensor> U, Y;
    for (int k = 0; k < 2; ++k) {
        TORCH_CHECK(U_list[k].is_cuda() && Y_list[k].is_cuda() && U_list[k].dim() == 4 && Y_list[k].dim() == 4 &&
                        U_list[k].size(1) == Y_list[k].size(1) && U_list[k].size(2) == Y_list[k].size(2) &&
                        U_list[k].size(3) == Y_list[k].size(3) && U_list[k].sizes() == U_list[0].sizes() &&
                        Y_list[k].sizes() == Y_list[0].sizes(),
                    "U and Y must be (targets x G x l x m) and (sources x G x l x m) CUDA tensors");
        TORCH_CHECK(primes[k] > 1 && primes[k] < (int64_t(1) << 20), "primes below 2^20");
        U.push_back(U_list[k].to(torch::kInt64).contiguous());
        Y.push_back(Y_list[k].to(torch::kInt64).contiguous());
    }
    const c10::cuda::CUDAGuard guard(U[0].device());
    const int64_t nt = U[0].size(0), ns = Y[0].size(0), G = U[0].size(1), m = U[0].size(3);
    const int l = int(U[0].size(2));
    TORCH_CHECK(l >= 1 && l <= 4, "1 to 4 source lags");
    auto kind = kind_t.to(U[0].device(), torch::kInt8).contiguous();
    auto constant = constant_t.to(U[0].device(), torch::kBool).contiguous();
    TORCH_CHECK(kind.dim() == 2 && kind.size(0) == nt && kind.size(1) == G, "kind must be (targets x G)");
    TORCH_CHECK(constant.dim() == 2 && constant.size(0) == ns && constant.size(1) == G, "constant must be (sources x G)");
    torch::Tensor all_constant;
    if (all_constant_t.numel() > 0) {
        all_constant = all_constant_t.to(U[0].device(), torch::kBool).contiguous();
        TORCH_CHECK(all_constant.dim() == 2 && all_constant.size(0) == ns && all_constant.size(1) == G,
                    "all_constant must be (sources x G)");
    }
    auto options = torch::TensorOptions().dtype(torch::kBool).device(U[0].device());
    auto d_zero = torch::empty({ns, nt}, options), flat_free = torch::empty({ns, nt}, options);
    if (ns == 0 || nt == 0) return {d_zero, flat_free};
    const dim3 threads(32, 8);
    const int64_t gx = (nt + 31) / 32;
    TORCH_CHECK(gx < (int64_t(1) << 31), "too many targets for one launch");
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(U[0].device().index()).stream();
    const int64_t chunk = int64_t(65535) * 8;                 // (the sources of one launch: its grid y)
    for (int64_t s0 = 0; s0 < ns; s0 += chunk) {
        const int64_t gy = (std::min(chunk, ns - s0) + 7) / 8;
        degenerate_steps::pair_flags<<<dim3(unsigned(gx), unsigned(gy)), threads, 0, stream>>>(
            U[0].data_ptr<int64_t>(), U[1].data_ptr<int64_t>(), Y[0].data_ptr<int64_t>(), Y[1].data_ptr<int64_t>(),
            kind.data_ptr<int8_t>(), constant.data_ptr<bool>(),
            all_constant.defined() ? all_constant.data_ptr<bool>() : nullptr, ns, nt, G, l, m, primes[0], primes[1],
            s0, d_zero.data_ptr<bool>(), flat_free.data_ptr<bool>());
        GTE_CUDA_CHECK(cudaGetLastError());
    }
    return {d_zero, flat_free};
}

// the residues mod the two primes of the integers of the values of rows (2-D float32 or float64 CUDA tensor, any
// strides): two int64 tensors of its shape (degenerate_steps::residues); pow0 and pow1 the tables of 2^i mod each prime
std::vector<torch::Tensor> degenerate_residues(torch::Tensor rows, torch::Tensor pow0, torch::Tensor pow1,
                                               std::vector<int64_t> primes) {
    TORCH_CHECK(rows.is_cuda() && rows.dim() == 2 &&
                    (rows.scalar_type() == torch::kFloat32 || rows.scalar_type() == torch::kFloat64),
                "rows must be a 2-D float32 or float64 CUDA tensor");
    TORCH_CHECK(primes.size() == 2 && primes[0] > 1 && primes[0] < (int64_t(1) << 20) && primes[1] > 1 &&
                    primes[1] < (int64_t(1) << 20), "two primes below 2^20");
    const int64_t size = rows.scalar_type() == torch::kFloat32 ? 256 : 2048;
    TORCH_CHECK(pow0.is_cuda() && pow1.is_cuda() && pow0.scalar_type() == torch::kInt64 &&
                    pow1.scalar_type() == torch::kInt64 && pow0.numel() >= size && pow1.numel() >= size &&
                    pow0.is_contiguous() && pow1.is_contiguous(), "the tables of the powers of two");
    const c10::cuda::CUDAGuard guard(rows.device());
    const int64_t R = rows.size(0), C = rows.size(1);
    auto options = torch::TensorOptions().dtype(torch::kInt64).device(rows.device());
    auto out0 = torch::empty({R, C}, options), out1 = torch::empty({R, C}, options);
    const int64_t n = R * C;
    if (n == 0) return {out0, out1};
    const int threads = 256;
    const int64_t blocks = (n + threads - 1) / threads;
    TORCH_CHECK(blocks < (int64_t(1) << 31), "too many values for one launch");
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(rows.device().index()).stream();
    if (rows.scalar_type() == torch::kFloat32)
        degenerate_steps::residues<float><<<unsigned(blocks), threads, 0, stream>>>(
            rows.data_ptr<float>(), R, C, rows.stride(0), rows.stride(1), pow0.data_ptr<int64_t>(),
            pow1.data_ptr<int64_t>(), primes[0], primes[1], out0.data_ptr<int64_t>(), out1.data_ptr<int64_t>());
    else
        degenerate_steps::residues<double><<<unsigned(blocks), threads, 0, stream>>>(
            rows.data_ptr<double>(), R, C, rows.stride(0), rows.stride(1), pow0.data_ptr<int64_t>(),
            pow1.data_ptr<int64_t>(), primes[0], primes[1], out0.data_ptr<int64_t>(), out1.data_ptr<int64_t>());
    GTE_CUDA_CHECK(cudaGetLastError());
    return {out0, out1};
}

// one launch of degenerate_steps::csr_projections for the variables v0 .. v0 + blocks - 1 (degenerate_csr_projections)
template <typename I, typename F>
void degenerate_csr_launch(unsigned blocks, cudaStream_t stream, const torch::Tensor& ptr, const torch::Tensor& idx,
                           const torch::Tensor& val, const torch::Tensor& R0, const torch::Tensor& R1,
                           const torch::Tensor& seg, const torch::Tensor& deltas, const torch::Tensor& pow0,
                           const torch::Tensor& pow1, const std::vector<int64_t>& primes, int64_t total, int64_t v0,
                           torch::Tensor& P0, torch::Tensor& P1, torch::Tensor& constant) {
    degenerate_steps::csr_projections<I, F><<<blocks, degenerate_steps::kCsrThreads, 0, stream>>>(
        ptr.data_ptr<int64_t>(), idx.data_ptr<I>(), idx.stride(0), val.data_ptr<F>(), val.stride(0),
        R0.data_ptr<int64_t>(), R0.stride(0), R0.stride(1), R1.data_ptr<int64_t>(), R1.stride(0), R1.stride(1),
        seg.data_ptr<int64_t>(), seg.size(1), deltas.data_ptr<int64_t>(), int(deltas.numel()), int(R0.size(0)),
        pow0.data_ptr<int64_t>(), pow1.data_ptr<int64_t>(), primes[0], primes[1], total, ptr.numel() - 1, v0,
        P0.data_ptr<int64_t>(), P1.data_ptr<int64_t>(), constant.data_ptr<bool>());
}

// (P0, P1, constant): the projections mod the two primes and the constant flags of the variables of a CSR by variable
// at each delta (degenerate_steps::csr_projections; _csr_projections of gaussian_te_degenerate). ptr (n + 1, int64),
// idx (int32 or int64, any stride) and val (float32 or float64, any stride) are the CSR on one CUDA device; R0 and R1
// (m x samples, int64 residues, any strides) the projection rows of each prime; seg (4 x segments, int64) the start
// of each segment, the time of its first sample, its samples and the index of its first sample; deltas (nd, int64);
// pow0 and pow1 the tables of 2^i mod each prime; total the samples of the call. P0 and P1 are (nd x n x m) int64
// residues and constant (nd x n) bool, the only tensors made.
std::vector<torch::Tensor> degenerate_csr_projections(torch::Tensor ptr, torch::Tensor idx, torch::Tensor val,
                                                      torch::Tensor R0, torch::Tensor R1, torch::Tensor seg,
                                                      torch::Tensor deltas, torch::Tensor pow0, torch::Tensor pow1,
                                                      std::vector<int64_t> primes, int64_t total) {
    TORCH_CHECK(val.is_cuda() && val.dim() == 1 &&
                    (val.scalar_type() == torch::kFloat32 || val.scalar_type() == torch::kFloat64),
                "val must be a 1-D float32 or float64 CUDA tensor");
    const auto device = val.device();
    TORCH_CHECK(idx.device() == device && idx.dim() == 1 && idx.numel() == val.numel() &&
                    (idx.scalar_type() == torch::kInt32 || idx.scalar_type() == torch::kInt64),
                "idx must be a 1-D int32 or int64 tensor of the entries of val, on its device");
    TORCH_CHECK(ptr.device() == device && ptr.dim() == 1 && ptr.numel() >= 1 && ptr.scalar_type() == torch::kInt64 &&
                    ptr.is_contiguous(), "ptr must be a contiguous 1-D int64 tensor on the device of val");
    TORCH_CHECK(R0.device() == device && R1.device() == device && R0.dim() == 2 && R1.dim() == 2 &&
                    R0.scalar_type() == torch::kInt64 && R1.scalar_type() == torch::kInt64 && R0.sizes() == R1.sizes(),
                "R0 and R1 must be (m x samples) int64 tensors of one shape on the device of val");
    TORCH_CHECK(seg.device() == device && seg.dim() == 2 && seg.size(0) == 4 && seg.size(1) >= 1 &&
                    seg.scalar_type() == torch::kInt64 && seg.is_contiguous(),
                "seg must be a contiguous (4 x segments) int64 tensor on the device of val");
    TORCH_CHECK(deltas.device() == device && deltas.dim() == 1 && deltas.scalar_type() == torch::kInt64 &&
                    deltas.is_contiguous(), "deltas must be a contiguous 1-D int64 tensor on the device of val");
    TORCH_CHECK(primes.size() == 2 && primes[0] > 1 && primes[0] < (int64_t(1) << 20) && primes[1] > 1 &&
                    primes[1] < (int64_t(1) << 20), "two primes below 2^20");
    const int64_t size = val.scalar_type() == torch::kFloat32 ? 256 : 2048;
    TORCH_CHECK(pow0.device() == device && pow1.device() == device && pow0.scalar_type() == torch::kInt64 &&
                    pow1.scalar_type() == torch::kInt64 && pow0.numel() >= size && pow1.numel() >= size &&
                    pow0.is_contiguous() && pow1.is_contiguous(), "the tables of the powers of two");
    const int64_t n = ptr.numel() - 1, m = R0.size(0), nd = deltas.numel();
    TORCH_CHECK(m >= 1 && nd * m < (int64_t(1) << 31), "1 to 2^31 - 1 columns (deltas x projection rows)");
    const c10::cuda::CUDAGuard guard(device);
    auto options = torch::TensorOptions().dtype(torch::kInt64).device(device);
    auto P0 = torch::empty({nd, n, m}, options), P1 = torch::empty({nd, n, m}, options);
    auto constant = torch::empty({nd, n}, torch::TensorOptions().dtype(torch::kBool).device(device));
    if (n == 0 || nd == 0) return {P0, P1, constant};
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device.index()).stream();
    const bool i32 = idx.scalar_type() == torch::kInt32, f32 = val.scalar_type() == torch::kFloat32;
    const int64_t chunk = (int64_t(1) << 31) - 1;             // (the variables of one launch: its grid x)
    for (int64_t v0 = 0; v0 < n; v0 += chunk) {
        const unsigned blocks = unsigned(std::min(chunk, n - v0));
        if (i32 && f32)
            degenerate_csr_launch<int32_t, float>(blocks, stream, ptr, idx, val, R0, R1, seg, deltas, pow0, pow1,
                                                  primes, total, v0, P0, P1, constant);
        else if (i32)
            degenerate_csr_launch<int32_t, double>(blocks, stream, ptr, idx, val, R0, R1, seg, deltas, pow0, pow1,
                                                   primes, total, v0, P0, P1, constant);
        else if (f32)
            degenerate_csr_launch<int64_t, float>(blocks, stream, ptr, idx, val, R0, R1, seg, deltas, pow0, pow1,
                                                  primes, total, v0, P0, P1, constant);
        else
            degenerate_csr_launch<int64_t, double>(blocks, stream, ptr, idx, val, R0, R1, seg, deltas, pow0, pow1,
                                                   primes, total, v0, P0, P1, constant);
        GTE_CUDA_CHECK(cudaGetLastError());
    }
    return {P0, P1, constant};
}

// (U, full) of the left null spaces mod p of W (B x m x q, int64 CUDA residues, any strides), l = m - q vectors for
// each batch of rank q (degenerate_steps::left_null); the workspace of the elimination is B x q x m int64
std::vector<torch::Tensor> degenerate_left_null(torch::Tensor W, int64_t l, int64_t p) {
    TORCH_CHECK(W.is_cuda() && W.dim() == 3 && W.scalar_type() == torch::kInt64, "W must be a 3-D int64 CUDA tensor");
    TORCH_CHECK(p > 1 && p < (int64_t(1) << 20), "a prime below 2^20");
    const int64_t B = W.size(0), m = W.size(1), q = W.size(2);
    TORCH_CHECK(l >= 0 && l <= m - q, "l at most m - q");
    const c10::cuda::CUDAGuard guard(W.device());
    auto options = torch::TensorOptions().dtype(torch::kInt64).device(W.device());
    auto U = torch::empty({B, l, m}, options);
    auto full = torch::empty({B}, torch::TensorOptions().dtype(torch::kBool).device(W.device()));
    if (B == 0) return {U, full};
    auto A = torch::empty({B, q, m}, options);
    auto pivcol = torch::empty({B, std::max<int64_t>(q, 1)}, options);
    const int threads = 128;
    const int64_t blocks = (B + threads - 1) / threads;
    TORCH_CHECK(blocks < (int64_t(1) << 31), "too many batches for one launch");
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(W.device().index()).stream();
    degenerate_steps::left_null<<<unsigned(blocks), threads, 0, stream>>>(
        W.data_ptr<int64_t>(), W.stride(0), W.stride(1), W.stride(2), B, m, q, int(l), p, A.data_ptr<int64_t>(),
        pivcol.data_ptr<int64_t>(), U.data_ptr<int64_t>(), full.data_ptr<bool>());
    GTE_CUDA_CHECK(cudaGetLastError());
    return {U, full};
}
