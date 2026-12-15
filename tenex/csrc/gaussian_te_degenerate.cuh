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
