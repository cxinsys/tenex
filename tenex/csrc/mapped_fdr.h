// Disk-backed analytic FDR. Python owns the mappings and plans the host memory
// of each pass (tenex._storage). A sort forms runs in memory and merges them
// through buffers of a planned size. The passes read and write the files of
// the workspace in order (the sort records carry their keys; no pass reads the
// scores at random positions), one buffer at a time. On Linux they go through
// the descriptor of each file without read-ahead, write each buffer back to
// the file before the next one, and drop the pages they are done with from the
// file cache, so that a pass takes its buffers and little more; elsewhere they
// copy through the mapping and flush it.
#pragma once

#include <torch/extension.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <tuple>
#include <type_traits>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace mapped_fdr {

template <class T>
T* buffer(const torch::Tensor& a, int dims) {
    TORCH_CHECK(a.device().is_cpu() && a.is_contiguous() && a.dim() == dims,
                "expected a contiguous CPU buffer of rank ", dims);
    return a.data_ptr<T>();
}

// A file of the workspace: the start of its mapping (offset 0 of the file) and
// its descriptor (tenex._storage.Workspace.array; -1 for memory that is no such
// file, which the passes then only copy).
struct File {
    const void* base;
    int64_t fd;
};

inline File file_of(const torch::Tensor& a, int64_t fd) {
#if defined(__linux__)
    // (no read-ahead for the reads through the descriptor: a read takes the bytes it asks for)
    if (fd >= 0) posix_fadvise(int(fd), 0, 0, POSIX_FADV_RANDOM);
#endif
    return File{a.data_ptr(), fd};
}

// The file of an array that starts `offset` bytes into a file of the workspace.
inline File file_at(const torch::Tensor& a, int64_t fd, int64_t offset) {
    File file = file_of(a, fd);
    file.base = static_cast<const char*>(file.base) - offset;
    return file;
}

inline int64_t offset_of(const File& file, const void* data) {
    return static_cast<const char*>(data) - static_cast<const char*>(file.base);
}

// The pages of a file of the workspace that a pass is done with, after it read or
// wrote [data, data + bytes) in order: unmapped from this process (a shared
// mapping keeps their data in the file; Python may have written them through
// it) and dropped from the file cache (Linux). The cache drops the folios that
// a range holds whole, so the range reaches back over 512 pages before it (a
// folio of the file cache is at most that: a PMD on x86-64 and on arm64 with
// 4 KiB pages), and a folio that a range leaves goes with a later one.
inline void drop(const File& file, const void* data, int64_t bytes) {
#if defined(__linux__)
    if (file.fd < 0 || bytes <= 0) return;
    static const uintptr_t page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
    const int64_t end = offset_of(file, data) + bytes, start = std::max<int64_t>(0, end - bytes - 512 * int64_t(page));
    const uintptr_t first = (reinterpret_cast<uintptr_t>(file.base) + uintptr_t(start)) & ~(page - 1);
    const uintptr_t last = reinterpret_cast<uintptr_t>(file.base) + uintptr_t(end);
    madvise(reinterpret_cast<void*>(first), last - first, MADV_DONTNEED);
    posix_fadvise(int(file.fd), start, end - start, POSIX_FADV_DONTNEED);
#else
    (void)file;
    (void)data;
    (void)bytes;
#endif
}

// Copies `bytes` of the file at `from` (a pointer into its mapping) to `to`.
inline void read_file(const File& file, void* to, const void* from, int64_t bytes) {
    if (bytes <= 0) return;
#if defined(__linux__)
    if (file.fd >= 0) {
        int64_t done = 0;
        while (done < bytes) {
            const ssize_t got = pread(int(file.fd), static_cast<char*>(to) + done, size_t(bytes - done),
                                      offset_of(file, from) + done);
            if (got < 0 && errno == EINTR) continue;
            TORCH_CHECK(got > 0, "reading a file of storage='mmap' failed: ", got < 0 ? std::strerror(errno) : "EOF");
            done += got;
        }
        drop(file, from, bytes);
        return;
    }
#endif
    std::memcpy(to, from, size_t(bytes));
}

// Copies `bytes` from `from` into the file at `to` (a pointer into its mapping)
// and writes them back to the file: through the descriptor and its data range on
// Linux (no journal commit of the file system), then dropped from the file cache;
// elsewhere through the mapping, flushed.
inline void write_file(const File& file, void* to, const void* from, int64_t bytes) {
    if (bytes <= 0) return;
#if defined(__linux__)
    if (file.fd >= 0) {
        const int64_t offset = offset_of(file, to);
        int64_t done = 0;
        while (done < bytes) {
            const ssize_t put = pwrite(int(file.fd), static_cast<const char*>(from) + done, size_t(bytes - done),
                                       offset + done);
            if (put < 0 && errno == EINTR) continue;
            TORCH_CHECK(put > 0, "writing a file of storage='mmap' failed: ", std::strerror(errno));
            done += put;
        }
        TORCH_CHECK(sync_file_range(int(file.fd), offset, bytes, SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WRITE |
                                    SYNC_FILE_RANGE_WAIT_AFTER) == 0, "sync_file_range failed: ", std::strerror(errno));
        drop(file, to, bytes);
        return;
    }
#endif
    std::memcpy(to, from, size_t(bytes));
    if (file.fd < 0) return;
#ifdef _WIN32
    TORCH_CHECK(FlushViewOfFile(to, static_cast<SIZE_T>(bytes)), "FlushViewOfFile failed");
#else
    static const uintptr_t page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
    const uintptr_t begin = reinterpret_cast<uintptr_t>(to) & ~(page - 1);
    const uintptr_t end = reinterpret_cast<uintptr_t>(to) + static_cast<uintptr_t>(bytes);
    TORCH_CHECK(msync(reinterpret_cast<void*>(begin), end - begin, MS_SYNC) == 0,
                "msync failed: ", std::strerror(errno));
#endif
}

// The pages of [data, data + bytes) of an input that a pass has read (the scores,
// in memory or mapped): the first ones to reclaim (Linux 5.4 and later; this
// changes no data).
inline void cool(const void* data, int64_t bytes) {
#if defined(__linux__)
#ifndef MADV_COLD
#define MADV_COLD 20
#endif
    if (bytes <= 0) return;
    static const uintptr_t page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
    const uintptr_t begin = reinterpret_cast<uintptr_t>(data) & ~(page - 1);
    const uintptr_t end = reinterpret_cast<uintptr_t>(data) + static_cast<uintptr_t>(bytes);
    madvise(reinterpret_cast<void*>(begin), end - begin, MADV_COLD);
#else
    (void)data;
    (void)bytes;
#endif
}

// Gives the freed heap of the C library back to the system (GNU C library), so
// that a step after a large freed allocation takes no memory beside it.
inline void release_heap() {
#if defined(__GLIBC__)
    malloc_trim(0);
#endif
}

// Gives the freed heap back when a pass returns (declared first in the pass, so
// that it goes last, after the memory of the pass).
struct HeapRelease {
    ~HeapRelease() { release_heap(); }
};

// Writes in order into an array of a file of the workspace through a buffer of
// `window` bytes (write_file).
template <class T>
struct Writer {
    File file;
    T* data;
    int64_t at = 0, flushed = 0;
    std::vector<T> buffer;
    Writer(File f, T* d, int64_t window) : file(f), data(d) {
        buffer.reserve(size_t(std::max<int64_t>(1, window / int64_t(sizeof(T)))));
    }
    void put(const T& value) {
        buffer.push_back(value);
        ++at;
        if (buffer.size() == buffer.capacity()) sync();
    }
    void sync() {
        write_file(file, data + flushed, buffer.data(), int64_t(buffer.size()) * int64_t(sizeof(T)));
        flushed = at;
        buffer.clear();
    }
};

// Reads in order from an array of a file of the workspace through a buffer of
// `window` bytes (read_file).
template <class T>
struct Reader {
    File file;
    const T* data;
    int64_t end, first = 0, filled = 0;
    std::vector<T> buffer;
    Reader(File f, const T* d, int64_t count, int64_t window)
        : file(f), data(d), end(count),
          buffer(size_t(std::max<int64_t>(1, std::min(count, window / int64_t(sizeof(T)))))) {}
    const T& operator[](int64_t i) {
        if (i < first || i >= first + filled) {
            first = i;
            filled = std::min(int64_t(buffer.size()), end - i);
            read_file(file, buffer.data(), data + i, filled * int64_t(sizeof(T)));
        }
        return buffer[size_t(i - first)];
    }
};

// The records of the sorts: the TE and index of an edge (BH), with its p-value
// (top-k), and the (source, target) key of a kept edge of the DPI trim.
#pragma pack(push, 1)
struct Edge {
    float te;
    int64_t index;
};
struct Ranked {
    float te;
    double p;
    int64_t index;
};
struct Keyed {
    int64_t key;
    float te;
};
#pragma pack(pop)
static_assert(sizeof(Edge) == 12 && sizeof(Ranked) == 20 && sizeof(Keyed) == 12, "packed sort records");

// Decreasing TE with NaN last (the in-memory selector), 0 when equal.
inline int te_order(float a, float b) {
    if (a > b) return -1;
    if (a < b) return 1;
    const bool na = std::isnan(a), nb = std::isnan(b);
    return na == nb ? 0 : na ? 1 : -1;
}
// Increasing p-values, -0 before +0, so that the sorted values are unique.
struct ValueLess {
    bool operator()(double a, double b) const { return a < b || (a == b && std::signbit(a) && !std::signbit(b)); }
};
// The order of the edges: TE, then (top-k) the p-value, then the index.
struct EdgeLess {
    bool operator()(const Edge& a, const Edge& b) const {
        const int c = te_order(a.te, b.te);
        return c ? c < 0 : a.index < b.index;
    }
};
struct RankedLess {
    bool operator()(const Ranked& a, const Ranked& b) const {
        const int c = te_order(a.te, b.te);
        if (c) return c < 0;
        if (a.p != b.p) return a.p < b.p;
        return a.index < b.index;
    }
};
struct KeyedLess {
    bool operator()(const Keyed& a, const Keyed& b) const { return a.key < b.key; }
};

// The plan of a sort (tenex._storage.Workspace.sort_plan): the records of a run,
// the most runs of a merge and the bytes of each merge buffer.
struct Plan {
    int64_t run, fan, window;
};

// Merges the runs first..last of `bounds` in src into the same range of dst, with
// a buffer of `per` records for each run and one for the output.
template <class R, class Less>
void merge(const File& file, const R* src, R* dst, const std::vector<int64_t>& bounds, size_t first, size_t last,
           int64_t per, R* buffers, Less less) {
    struct Stream {
        int64_t next, end;
        R* data;
        int64_t at, filled;
    };
    const size_t ways = last - first;
    std::vector<Stream> streams(ways);
    auto refill = [&](Stream& s) {
        s.filled = std::min(per, s.end - s.next);
        read_file(file, s.data, src + s.next, s.filled * int64_t(sizeof(R)));
        s.next += s.filled;
        s.at = 0;
    };
    std::vector<int> heap;
    for (size_t i = 0; i < ways; ++i) {
        streams[i] = Stream{bounds[first + i], bounds[first + i + 1], buffers + int64_t(i) * per, 0, 0};
        refill(streams[i]);
        if (streams[i].filled) heap.push_back(int(i));
    }
    auto later = [&](int x, int y) { return less(streams[y].data[streams[y].at], streams[x].data[streams[x].at]); };
    std::make_heap(heap.begin(), heap.end(), later);
    R* out = buffers + int64_t(ways) * per;
    int64_t pos = bounds[first], held = 0;
    auto drain = [&]() {
        write_file(file, dst + pos, out, held * int64_t(sizeof(R)));
        pos += held;
        held = 0;
    };
    while (!heap.empty()) {
        std::pop_heap(heap.begin(), heap.end(), later);
        Stream& s = streams[heap.back()];
        out[held++] = s.data[s.at];
        if (held == per) drain();
        if (++s.at == s.filled) {
            if (s.next == s.end) {
                heap.pop_back();
                continue;
            }
            refill(s);
        }
        std::push_heap(heap.begin(), heap.end(), later);
    }
    if (held) drain();
}

// Sorts `count` records: produce(out, start, items) writes the records start ..
// start + items - 1 to out. Runs of plan.run records are sorted in memory and
// written to `a`, plan.window bytes at a time, each write flushed; then merges
// of up to plan.fan runs alternate between a and b. Returns the array that
// holds the sorted records. The order is total, so the result does not depend
// on the plan.
template <class R, class Less, class Produce>
R* sort(const File& file, R* a, R* b, int64_t count, const Plan& plan, Less less, Produce produce) {
    TORCH_CHECK(plan.run > 0 && plan.fan >= 2 && plan.window > 0, "invalid sort plan");
    const int64_t per = std::max<int64_t>(1, plan.window / int64_t(sizeof(R)));
    const int64_t run = std::min(plan.run, count), runs = run ? (count + run - 1) / run : 0;
    const size_t fan = size_t(std::max<int64_t>(2, std::min<int64_t>(plan.fan, runs)));
    // (one allocation for the runs and then the buffers of the merges, so that the merges take no memory beside
    // what the runs gave back)
    std::vector<R> memory(size_t(std::max<int64_t>(run, runs > 1 ? per * int64_t(fan + 1) : 0)));
    std::vector<int64_t> bounds{0};
    for (int64_t start = 0; start < count; start += plan.run) {
        const int64_t items = std::min(plan.run, count - start);
        produce(memory.data(), start, items);
        std::sort(memory.begin(), memory.begin() + items, less);
        for (int64_t i = 0; i < items; i += per) {
            const int64_t part = std::min(per, items - i);
            write_file(file, a + start + i, memory.data() + i, part * int64_t(sizeof(R)));
        }
        bounds.push_back(start + items);
    }
    if (bounds.size() <= 2) return a;
    R* src = a;
    R* dst = b;
    while (bounds.size() > 2) {
        std::vector<int64_t> next{0};
        for (size_t g = 0; g + 1 < bounds.size(); g += fan) {
            const size_t last = std::min(bounds.size() - 1, g + fan);
            merge(file, src, dst, bounds, g, last, per, memory.data(), less);
            next.push_back(bounds[last]);
        }
        bounds.swap(next);
        std::swap(src, dst);
    }
    return src;
}

// The rows of a score array in order: read from its file one row at a time when
// the array lies in a file of the workspace (file.fd >= 0), else read in place,
// their pages cooled (cool) every `window` bytes.
template <class T>
struct RowSource {
    File file;
    const T* data;
    int64_t n, window, at = -1, cooled = 0;
    std::vector<T> buffer;
    RowSource(File f, const T* d, int64_t columns, int64_t w) : file(f), data(d), n(columns), window(w) {
        if (file.fd >= 0 && data) buffer.resize(size_t(n));
    }
    const T* row(int64_t r) {
        if (!data) return nullptr;
        if (file.fd < 0) {
            if ((r - cooled) * n * int64_t(sizeof(T)) >= window) {
                cool(data + cooled * n, (r - cooled) * n * int64_t(sizeof(T)));
                cooled = r;
            }
            return data + r * n;
        }
        if (r != at) {
            read_file(file, buffer.data(), data + r * n, n * int64_t(sizeof(T)));
            at = r;
        }
        return buffer.data();
    }
};

// The tested pairs of the score rows in order: take(index, p, te) for each pair
// off the diagonal from the cursor on, until it returns true `items` times.
struct Cursor {
    const int64_t* src;
    int64_t n, s;
    RowSource<double> p;
    RowSource<float> te;
    int64_t r = 0, j = 0;
    template <class Take>
    void next(int64_t items, Take take) {
        for (int64_t put = 0; put < items;) {
            TORCH_CHECK(r < s, "inconsistent tested pair count");
            const double* pr = p.row(r);
            const float* tr = te.row(r);
            for (; j < n && put < items; ++j)
                if (j != src[r] && take(r * n + j, pr[j], tr ? tr[j] : 0.0f)) ++put;
            if (j == n) {
                j = 0;
                ++r;
            }
        }
    }
    template <class Take>
    void rest(Take take) {
        for (; r < s; ++r, j = 0) {
            const double* pr = p.row(r);
            const float* tr = te.row(r);
            for (; j < n; ++j)
                TORCH_CHECK(j == src[r] || !take(r * n + j, pr[j], tr ? tr[j] : 0.0f), "inconsistent tested pair count");
        }
    }
};

inline void check_sources(const int64_t* src, int64_t s, int64_t n) {
    for (int64_t r = 0; r < s; ++r) TORCH_CHECK(src[r] >= 0 && src[r] < n, "invalid source index");
}

// The cutoff of the selection from the `capacity` candidates (every tested pair
// for top-k, else p <= alpha; all tested pairs count in m): the k-th smallest
// p-value or the Benjamini-Hochberg cutoff, the count of p-values below it and
// the count at or below it. (-1, 0, 0) when nothing is selected.
std::tuple<double, int64_t, int64_t> cutoff(torch::Tensor pv, int64_t p_fd, int64_t p_offset, torch::Tensor sources,
                                            torch::Tensor scratch, int64_t scratch_fd, double alpha, int64_t k,
                                            int64_t run, int64_t fan, int64_t window) {
    const HeapRelease released;
    const auto* p = buffer<double>(pv, 2);
    const auto* src = buffer<int64_t>(sources, 1);
    const int64_t s = pv.size(0), n = pv.size(1), capacity = scratch.size(1);
    TORCH_CHECK(sources.numel() == s && scratch.size(0) == 2 && scratch.scalar_type() == torch::kFloat64 && n > 0 &&
                k >= 0 && k <= capacity, "invalid BH buffers");
    check_sources(src, s, n);
    auto* values = buffer<double>(scratch, 2);
    const File file = file_of(scratch, scratch_fd);
    Cursor at{src, n, s, RowSource<double>(file_at(pv, p_fd, p_offset), p, n, window),
              RowSource<float>(File{nullptr, -1}, nullptr, n, window)};
    auto take = [&](int64_t, double v, float) { return k || v <= alpha; };
    const double* sorted = sort(file, values, values + capacity, capacity, Plan{run, fan, window}, ValueLess{},
                                [&](double* out, int64_t, int64_t items) {
                                    at.next(items, [&](int64_t index, double v, float t) {
                                        if (!take(index, v, t)) return false;
                                        *out++ = v;
                                        return true;
                                    });
                                });
    at.rest(take);
    if (!capacity) return {-1.0, 0, 0};
    if (k) {
        const double threshold = sorted[k - 1];
        const int64_t left = std::lower_bound(sorted, sorted + capacity, threshold) - sorted;
        const int64_t through = std::upper_bound(sorted, sorted + capacity, threshold) - sorted;
        return {threshold, left, through};
    }
    const double m = static_cast<double>(s * (n - 1));
    int64_t last = 0;
    double value = -1.0;
    Reader<double> read(file, sorted, capacity, window);
    for (int64_t i = 1; i <= capacity; ++i) {
        const double v = read[i - 1];
        if (v <= (static_cast<double>(i) / m) * alpha) {
            last = i;
            value = v;
        }
    }
    if (!last) return {-1.0, 0, 0};
    return {value, last, last};
}

template <class R, class Less, class Make>
std::tuple<int64_t, int64_t> order_records(Cursor& at, const File& file, int64_t count, double threshold, int64_t k,
                                           int64_t left, const Plan& plan, Less less, Make make) {
    R* a = static_cast<R*>(const_cast<void*>(file.base));
    auto take = [&](int64_t, double v, float) { return v <= threshold; };
    R* sorted = sort(file, a, a + count, count, plan, less, [&](R* out, int64_t, int64_t items) {
        at.next(items, [&](int64_t index, double v, float t) {
            if (!take(index, v, t)) return false;
            *out++ = make(index, v, t);
            return true;
        });
    });
    at.rest(take);
    int64_t selected = count;
    if constexpr (std::is_same_v<R, Ranked>) {
        // The p-values below the cutoff and the first k - left edges at it.
        Writer<R> kept(file, sorted, plan.window);
        Reader<R> read(file, sorted, count, plan.window);
        int64_t ties = 0;
        for (int64_t i = 0; i < count; ++i) {
            const R e = read[i];
            if (e.p < threshold || (e.p == threshold && ties++ < k - left)) kept.put(e);
        }
        kept.sync();
        selected = kept.at;
        TORCH_CHECK(selected == k, "inconsistent top-k cutoff");
    }
    return {sorted == a ? 0 : 1, selected};
}

// The edges at or below the cutoff in their final order (decreasing TE, then
// the p-value for top-k, then the index) in one half of `scratch` (2 x count
// records of 20 bytes for top-k, else 12). Returns that half and the count of
// the selected edges.
std::tuple<int64_t, int64_t> order(torch::Tensor pv, int64_t p_fd, int64_t p_offset, torch::Tensor scores,
                                   int64_t te_fd, int64_t te_offset, torch::Tensor sources, torch::Tensor scratch,
                                   int64_t scratch_fd, double threshold, int64_t k, int64_t left, int64_t count,
                                   int64_t run, int64_t fan, int64_t window) {
    const HeapRelease released;
    const auto* p = buffer<double>(pv, 2);
    const auto* te = buffer<float>(scores, 2);
    const auto* src = buffer<int64_t>(sources, 1);
    const int64_t s = pv.size(0), n = pv.size(1);
    const int64_t record = k ? int64_t(sizeof(Ranked)) : int64_t(sizeof(Edge));
    TORCH_CHECK(scores.sizes() == pv.sizes() && sources.numel() == s && n > 0 && scratch.size(0) == 2 &&
                scratch.scalar_type() == torch::kUInt8 && scratch.size(1) == count * record &&
                k >= 0 && k <= count && left >= 0 && (!k || left < k), "invalid edge buffers");
    check_sources(src, s, n);
    buffer<uint8_t>(scratch, 2);
    const File file = file_of(scratch, scratch_fd);
    const Plan plan{run, fan, window};
    Cursor at{src, n, s, RowSource<double>(file_at(pv, p_fd, p_offset), p, n, window),
              RowSource<float>(file_at(scores, te_fd, te_offset), te, n, window)};
    if (k)
        return order_records<Ranked>(at, file, count, threshold, k, left, plan, RankedLess{},
                                     [&](int64_t index, double v, float t) { return Ranked{t, v, index}; });
    return order_records<Edge>(at, file, count, threshold, k, left, plan, EdgeLess{},
                               [&](int64_t index, double, float t) { return Edge{t, index}; });
}

// The GRN of the ordered edges of `half` of scratch: their (source, target)
// pairs and TE.
void edges(torch::Tensor scratch, int64_t scratch_fd, int64_t half, bool ranked, int64_t count,
           torch::Tensor sources, int64_t n, torch::Tensor pairs, int64_t pairs_fd, torch::Tensor values,
           int64_t values_fd, int64_t window) {
    const HeapRelease released;
    const auto* src = buffer<int64_t>(sources, 1);
    const int64_t record = ranked ? int64_t(sizeof(Ranked)) : int64_t(sizeof(Edge));
    TORCH_CHECK(scratch.size(0) == 2 && scratch.scalar_type() == torch::kUInt8 && count >= 0 &&
                scratch.size(1) >= count * record && (half == 0 || half == 1) && n > 0 &&
                pairs.size(0) >= count && pairs.size(1) == 2 && values.size(0) >= count, "invalid GRN buffers");
    const File file = file_of(scratch, scratch_fd);
    const uint8_t* base = buffer<uint8_t>(scratch, 2) + half * scratch.size(1);
    Reader<Ranked> ranks(file, reinterpret_cast<const Ranked*>(base), ranked ? count : 0, window / 2);
    Reader<Edge> plain(file, reinterpret_cast<const Edge*>(base), ranked ? 0 : count, window / 2);
    Writer<int64_t> to(file_of(pairs, pairs_fd), buffer<int64_t>(pairs, 2), window / 3);
    Writer<float> weight(file_of(values, values_fd), buffer<float>(values, 1), window / 6);
    for (int64_t i = 0; i < count; ++i) {
        int64_t index;
        float te;
        if (ranked) {
            const Ranked& e = ranks[i];
            index = e.index;
            te = e.te;
        } else {
            const Edge& e = plain[i];
            index = e.index;
            te = e.te;
        }
        TORCH_CHECK(index >= 0 && index / n < sources.numel(), "invalid edge index");
        to.put(src[index / n]);
        to.put(index % n);
        weight.put(te);
    }
    to.sync();
    weight.sync();
}

// The DPI trim of the GRN (pairs, values) in TE order, with the same strict
// float32 comparison and row exclusions as _trim_native_any. The edges of each
// source row stay in memory in TE order, and the selected edges are looked up
// in a dense s x n table of their TE (NaN elsewhere) or, when `dense` is false,
// in the edges of each row sorted by target. The lookup refers to the original
// network throughout, so an edge removed here can still mediate another edge.
// The kept edges, sorted by (source, target) when any row can mediate, go to
// (out_pairs, out_values). Returns their count.
int64_t trim(torch::Tensor pairs, int64_t pairs_fd, torch::Tensor values, int64_t values_fd, torch::Tensor sources,
             int64_t n, torch::Tensor scratch, int64_t scratch_fd, torch::Tensor out_pairs, int64_t out_pairs_fd,
             torch::Tensor out_values, int64_t out_values_fd, double threshold, bool dense, int64_t run,
             int64_t fan, int64_t window) {
    const HeapRelease released;
    const auto* src = buffer<int64_t>(sources, 1);
    const int64_t count = pairs.size(0), s = sources.numel();
    TORCH_CHECK(pairs.size(1) == 2 && values.size(0) == count && scratch.size(0) == 2 &&
                scratch.scalar_type() == torch::kUInt8 && scratch.size(1) == count * int64_t(sizeof(Keyed)) &&
                out_pairs.size(0) >= count && out_pairs.size(1) == 2 && out_values.size(0) >= count && n > 0 &&
                n <= std::numeric_limits<int32_t>::max(), "invalid DPI buffers");
    check_sources(src, s, n);
    if (!count) return 0;
    // (each pass reads the GRN in order: pairs and TE, one window each)
    const File in_pairs = file_of(pairs, pairs_fd), in_values = file_of(values, values_fd);
    const auto* pair_data = buffer<int64_t>(pairs, 2);
    const auto* weight_data = buffer<float>(values, 1);
    struct Pass {
        Reader<int64_t> pairs;
        Reader<float> weights;
        int64_t source(int64_t i) { return pairs[2 * i]; }
        int64_t target(int64_t i) { return pairs[2 * i + 1]; }
        float te(int64_t i) { return weights[i]; }
    };
    auto pass = [&]() { return Pass{Reader<int64_t>(in_pairs, pair_data, 2 * count, window / 2),
                                    Reader<float>(in_values, weight_data, count, window / 4)}; };
    struct Out {
        int32_t target;
        float te;
    };
    std::vector<int64_t> row(n, -1), mediator, begin(s + 1, 0), cursor(s);
    std::vector<uint8_t> flags(s, 0);
    for (int64_t r = 0; r < s; ++r) row[src[r]] = r;
    {
        Pass in = pass();
        for (int64_t i = 0; i < count; ++i) {
            const int64_t g = in.source(i), t = in.target(i);
            TORCH_CHECK(g >= 0 && g < n && row[g] >= 0 && t >= 0 && t < n, "invalid edge");
            const int64_t r = row[g];
            const float v = in.te(i);
            ++begin[r + 1];
            if (v > 0) flags[r] |= 1;
            if (std::isnan(v)) flags[r] |= 2;
            if (std::isinf(v)) flags[r] |= v > 0 ? 4 : 8;
        }
    }
    mediator = row;
    bool any = false;
    for (int64_t r = 0; r < s; ++r) {
        begin[r + 1] += begin[r];
        cursor[r] = begin[r];
        if (!(flags[r] & 1) || (flags[r] & 2) || (flags[r] & 12) == 12) mediator[src[r]] = -1;
        else any = true;
    }
    std::vector<Out> outgoing(any ? count : 0), lookup;
    std::vector<float> table;
    if (any) {
        Pass in = pass();
        for (int64_t i = 0; i < count; ++i) {
            const int64_t r = row[in.source(i)];
            outgoing[cursor[r]++] = Out{int32_t(in.target(i)), in.te(i)};
        }
        if (dense) {
            table.assign(size_t(s) * size_t(n), std::numeric_limits<float>::quiet_NaN());
            for (int64_t r = 0; r < s; ++r)
                for (int64_t h = begin[r]; h < begin[r + 1]; ++h) table[r * n + outgoing[h].target] = outgoing[h].te;
        } else {
            lookup = outgoing;
            for (int64_t r = 0; r < s; ++r)
                std::sort(lookup.begin() + begin[r], lookup.begin() + begin[r + 1],
                          [](const Out& a, const Out& b) { return a.target < b.target; });
        }
    }
    // The TE of the selected edge (r, target), NaN when it is not selected.
    auto selected = [&](int64_t r, int64_t target) {
        if (dense) return table[r * n + target];
        auto first = lookup.begin() + begin[r], last = lookup.begin() + begin[r + 1];
        auto it = std::lower_bound(first, last, target, [](const Out& a, int64_t t) { return a.target < t; });
        return it != last && it->target == target ? it->te : std::numeric_limits<float>::quiet_NaN();
    };
    const float t = static_cast<float>(threshold);
    auto* keyed = reinterpret_cast<Keyed*>(buffer<uint8_t>(scratch, 2));
    const File keyed_file = file_of(scratch, scratch_fd), out_pairs_file = file_of(out_pairs, out_pairs_fd),
               out_values_file = file_of(out_values, out_values_fd);
    Writer<Keyed> kept(keyed_file, keyed, window / 4);
    Writer<int64_t> direct(out_pairs_file, buffer<int64_t>(out_pairs, 2), window / 6);
    Writer<float> direct_te(out_values_file, buffer<float>(out_values, 1), window / 12);
    {
        Pass in = pass();
        for (int64_t i = 0; i < count; ++i) {
            const int64_t g = in.source(i), target = in.target(i), r = row[g];
            const float v = in.te(i);
            if (!(v >= t)) continue;
            bool remove = false;
            for (int64_t h = begin[r]; any && h < begin[r + 1]; ++h) {
                const Out& b = outgoing[h];
                if (!(b.te + t > v)) break;
                const int64_t k = mediator[b.target];
                if (k < 0) continue;
                const float c = selected(k, target);
                if (c + t > v) {
                    remove = true;
                    break;
                }
            }
            if (remove) continue;
            if (any) {
                kept.put(Keyed{g * n + target, v});
            } else {
                direct.put(g);
                direct.put(target);
                direct_te.put(v);
            }
        }
    }
    if (!any) {
        direct.sync();
        direct_te.sync();
        return direct_te.at;
    }
    kept.sync();
    const int64_t total = kept.at;
    // (the memory of the lookup goes back before the sort)
    std::vector<Out>().swap(outgoing);
    std::vector<Out>().swap(lookup);
    std::vector<float>().swap(table);
    release_heap();
    Keyed* sorted = sort(keyed_file, keyed, keyed + count, total, Plan{run, fan, window}, KeyedLess{},
                         [&](Keyed* out, int64_t start, int64_t items) {
                             read_file(keyed_file, out, keyed + start, items * int64_t(sizeof(Keyed)));
                         });
    Reader<Keyed> read(keyed_file, sorted, total, window / 2);
    Writer<int64_t> to(out_pairs_file, buffer<int64_t>(out_pairs, 2), window / 3);
    Writer<float> to_te(out_values_file, buffer<float>(out_values, 1), window / 6);
    for (int64_t i = 0; i < total; ++i) {
        const Keyed& e = read[i];
        to.put(e.key / n);
        to.put(e.key % n);
        to_te.put(e.te);
    }
    to.sync();
    to_te.sync();
    return total;
}

}  // namespace mapped_fdr
