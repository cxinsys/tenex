#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#include "apple_device.h"
#include <algorithm>
#include <stdexcept>
#include <mutex>
#include <map>
#include <future>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <arm_neon.h>

namespace apple_te {
uint64_t physical_memory_budget() { return [NSProcessInfo processInfo].physicalMemory / 2; }
static void check(bool ok, const char *step, NSError *error = nil) {
    if (!ok)
        throw std::runtime_error(std::string(step) + (error ? error.localizedDescription.UTF8String : ""));
}

struct Metal {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    std::mutex lock;
    std::map<std::string, id<MTLComputePipelineState>> states;
    id<MTLComputePipelineState> pipeline(const std::string &file, const std::string &name, unsigned bins,
                                         unsigned rows, unsigned group) {
        std::lock_guard<std::mutex> guard(lock);
        std::string defines = "#define TENEX_NATIVE_APPLE 1\n#define B " + std::to_string(bins) + "u\n#define ROWS " + std::to_string(rows) +
                              "u\n#define GROUP " + std::to_string(group) + "u\n";
        auto key = file + "\n" + name + "\n" + defines;
        auto entry = states.find(key);
        if (entry != states.end())
            return entry->second;
        NSError *err = nil;
        NSString *text = [NSString stringWithContentsOfFile:@(file.c_str())
                                                   encoding:NSUTF8StringEncoding
                                                      error:&err];
        check(text != nil, "Metal source: ", err);
        auto options = [MTLCompileOptions new];
        options.fastMathEnabled = NO;
        auto lib = [device newLibraryWithSource:[@(defines.c_str()) stringByAppendingString:text]
                                        options:options
                                          error:&err];
        check(lib != nil, "Metal compile: ", err);
        auto fn = [lib newFunctionWithName:@(name.c_str())];
        check(fn != nil, "Metal entry missing");
        auto state = [device newComputePipelineStateWithFunction:fn error:&err];
        check(state != nil, "Metal pipeline: ", err);
        check(state.threadExecutionWidth == 32 && state.maxTotalThreadsPerThreadgroup >= group,
              "Metal group size");
        if (states.size() >= 64)
            states.erase(states.begin());
        states.emplace(key, state);
        return state;
    }
};

Buffer shared_words(size_t words, const std::function<void(uint32_t *)> &fill) {
    @autoreleasepool {
        auto device = MTLCreateSystemDefaultDevice();
        check(device.hasUnifiedMemory && words && words <= device.maxBufferLength / 4, "invalid shared buffer");
        auto buffer = [device newBufferWithLength:words * 4 options:MTLResourceStorageModeShared];
        check(buffer != nil, "Metal input allocation");
        fill(static_cast<uint32_t *>(buffer.contents));
        return {buffer.contents, words * 4,
                std::shared_ptr<void>((__bridge void *)buffer, [buffer](void *) { (void)buffer; })};
    }
}

void dispatch(const std::string &root, const std::string &name, unsigned bins, unsigned rows, unsigned group,
              unsigned n, unsigned length, unsigned lag, const std::vector<Buffer> &inputs, unsigned stride,
              unsigned start, unsigned count, const Reader &consume,
              std::shared_ptr<float> *dense_result) {
    @autoreleasepool {
        static Metal gpu;
        check(gpu.device && gpu.device.hasUnifiedMemory, "Apple GPU required");
        auto state = gpu.pipeline(root + "/csrc/" + name + ".metal", name, bins, rows, group);
        static auto queue = [gpu.device newCommandQueue];
        check(queue != nil, "Metal command queue");
        NSMutableArray<id<MTLBuffer>> *uploads = [NSMutableArray array];
        for (const auto &src : inputs) {
            id<MTLBuffer> buf = src.metal ? (__bridge id<MTLBuffer>)src.metal.get()
                                          : [gpu.device newBufferWithBytes:src.data
                                               length:src.bytes
                                              options:MTLResourceStorageModeShared];
            check(buf != nil, "Metal upload");
            [uploads addObject:buf];
        }
        const bool single = (name == "binary" && rows == 1) || name == "point_counts";
        // Each returned tensor owns a distinct shared allocation, including during concurrent calls.
        id<MTLBuffer> matrix = nil;
        const size_t bytes = size_t(n) * n * sizeof(float);
        if (dense_result && (name == "binary" || name == "histogram" || name == "compact") && !start && count == n * (n - 1) && bytes <= gpu.device.maxBufferLength) {
            matrix = [gpu.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            check(matrix != nil, "Metal shared output allocation");
            {
                auto ptr = static_cast<float *>(matrix.contents);
                for (size_t i = 0; i < n; ++i)
                    ptr[i * (n + 1)] = 0;
            }
        }
        // Bound command duration even when the result lives in one shared matrix.
        check(!dense_result || matrix != nil, "Metal matrix exceeds device limits");
        unsigned batch = matrix ? std::min(count, single ? (1u << 22) : (1u << 18)) :
            std::min(count, stride ? std::max(1u, (1u << 23) / stride) : (single ? 1u << 22 : 1u << 18));
        // Keep the same upper bound on work per command when packing results.
        if (name == "point_counts")
            batch = std::min(batch, (1u << 23) / 3);
        // A POINT lane reuses a source word across consecutive target rows.
        // Keep every batch boundary on a complete tile except the final tail.
        const bool tiled = name == "point_counts" && rows > 1;
        if (tiled) {
            check(n && start % n == 0 && count == n * n - start && rows == 4, "invalid POINT tile");
            if (batch < count) batch -= batch % (rows * n);
            check(batch > 0, "empty POINT batch");
        }
        id<MTLBuffer> buffers[2];
        for (int i = 0; i < (batch < count ? 2 : 1); ++i) {
            buffers[i] = matrix ? matrix : [gpu.device newBufferWithLength:size_t(batch) * std::max(1u, stride) * 4
                                                 options:MTLResourceStorageModeShared];
            check(buffers[i] != nil, "Metal output allocation");
        }
        id<MTLCommandBuffer> prev = nil;
        unsigned last = 0, size = 0, slot = 0;
        auto finish = [&](unsigned index) {
            [prev waitUntilCompleted];
            check(prev.status == MTLCommandBufferStatusCompleted, "Metal execution: ", prev.error);
            if (matrix) {
                // ARC retains the captured MTLBuffer until the last tensor view is destroyed.
                dense_result->reset(static_cast<float *>(matrix.contents), [matrix](float *) { (void)matrix; });
            } else
                consume(buffers[index].contents, last, size);
        };
        for (unsigned p = 0; p < count;) {
            @autoreleasepool {
                unsigned offset = start + p, take = std::min(batch, count - p), listed = matrix ? (name == "binary" ? 2u : 4u) : 0u;
                auto cmd = [queue commandBuffer];
                auto enc = [cmd computeCommandEncoder];
                check(enc != nil, "Metal encoder");
                [enc setComputePipelineState:state];
                [enc setBuffer:(matrix ? matrix : buffers[slot]) offset:0 atIndex:0];
                [enc setBuffer:uploads[0] offset:0 atIndex:1];
                uint64_t unused = 0;
                [enc setBytes:&unused length:8 atIndex:2];
                unsigned args[] = {n, length, lag, offset, listed, stride};
                for (unsigned k = 0; k < (stride ? 6u : 5u); ++k)
                    [enc setBytes:&args[k] length:4 atIndex:k + 3];
                for (unsigned k = 1; k < inputs.size(); ++k)
                    [enc setBuffer:uploads[k] offset:0 atIndex:(stride ? 8 : 7) + k];
                unsigned threads = tiled ? ((take / n + rows - 1) / rows) * n : take;
                if (single)
                    [enc dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
                else
                    [enc dispatchThreadgroups:MTLSizeMake(take, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
                [enc endEncoding];
                [cmd commit];
                if (prev)
                    finish(slot ^ 1);
                prev = cmd;
                last = offset;
                size = take;
                slot ^= 1;
                p += take;
            }
        }
        if (prev)
            finish(slot ^ 1);
    }
}

bool metal_available() {
    @autoreleasepool {
        return MTLCreateSystemDefaultDevice().hasUnifiedMemory;
    }
}
bool neural_engine_available() {
    @autoreleasepool {
        if (@available(macOS 15.0, *)) {
            for (id device in MLAllComputeDevices())
                if ([device isKindOfClass:[MLNeuralEngineComputeDevice class]])
                    return true;
        }
        return false;
    }
}

static MLModel *load_count_model(const std::string &root) API_AVAILABLE(macos(15.0)) {
    NSError *err = nil;
    auto url = [NSURL fileURLWithPath:@((root + "/assets/Counts.mlpackage").c_str())];
    auto compiled = [MLModel compileModelAtURL:url error:&err];
    check(compiled != nil, "Core ML compile: ", err);
    auto config = [MLModelConfiguration new];
    config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    auto model = [MLModel modelWithContentsOfURL:compiled configuration:config error:&err];
    check(model != nil, "Core ML load: ", err);
    return model;
}

void coreml(const std::string &root, const uint8_t *x, int n, int time, int lag, int targets,
            const Product &consume, bool shared_inputs) {
    @autoreleasepool {
        if (@available(macOS 15.0, *)) {
            static MLModel *model = load_count_model(root);
            constexpr int tile = 1024, width = 512;
            auto array = [shared_inputs]() -> MLMultiArray * {
                // Use a surface only when the FP16 row layout matches our dense tile.
                if (shared_inputs) {
                    CVPixelBufferRef pb = nullptr;
                    NSDictionary *attrs = @{(id)kCVPixelBufferIOSurfacePropertiesKey : @{},
                                            (id)kCVPixelBufferMetalCompatibilityKey : @YES};
                    if (CVPixelBufferCreate(nullptr, width, tile, kCVPixelFormatType_OneComponent16Half,
                                            (__bridge CFDictionaryRef)attrs, &pb) == kCVReturnSuccess) {
                        MLMultiArray *a = nil;
                        if (CVPixelBufferGetBytesPerRow(pb) == width * sizeof(__fp16) && CVPixelBufferGetIOSurface(pb)) {
                            a = [[MLMultiArray alloc] initWithPixelBuffer:pb shape:@[@1, @(tile), @(width)]];
                            if (!a.pixelBuffer || CVPixelBufferGetIOSurface(a.pixelBuffer) != CVPixelBufferGetIOSurface(pb))
                                a = nil;
                        }
                        CVPixelBufferRelease(pb);
                        if (a) return a;
                    }
                }
                NSError *err = nil;
                auto a = [[MLMultiArray alloc] initWithShape:@[ @1, @1024, @512 ]
                                                    dataType:MLMultiArrayDataTypeFloat16
                                                       error:&err];
                check(a != nil, "Core ML input: ", err);
                check(a.strides[2].intValue == 1 && a.strides[1].intValue == 512, "Core ML input strides");
                return a;
            };
            // Release CPU write access before submitting any synchronous prediction.
            struct TileWrite {
                CVPixelBufferRef pixel;
                __fp16 *data;
                TileWrite(MLMultiArray *a) : pixel(a.pixelBuffer) {
                    if (pixel)
                        check(CVPixelBufferLockBaseAddress(pixel, 0) == kCVReturnSuccess, "Core ML input lock");
                    data = static_cast<__fp16 *>(pixel ? CVPixelBufferGetBaseAddress(pixel) : a.dataPointer);
                }
                TileWrite(const TileWrite &) = delete;
                ~TileWrite() {
                    if (pixel) CVPixelBufferUnlockBaseAddress(pixel, 0);
                }
            };
            auto y = array();
            MLMultiArray *mask[3] = {array(), array(), array()};
            std::future<void> previous;
            for (int i = 0; i < targets; i += tile) {
                int h = std::min(tile, targets - i);
                std::vector<int32_t> totals(h * 4);
                for (int j = 0; j < n; j += tile) {
                    int w = std::min(tile, n - j);
                    std::vector<int32_t> planes(3 * h * w), source(w);
                    for (int q = 0; q < time - lag; q += width) {
                        int len = std::min(width, time - lag - q);
                        if (j == 0 || time - lag > width) {
                            TileWrite maps[3] = {mask[0], mask[1], mask[2]};
                            for (auto &m : maps)
                                std::memset(m.data, 0, tile * width * sizeof(__fp16));
                            for (int r = 0; r < h; ++r) {
                                auto row = x + size_t(i + r) * time + q;
                                for (int k = 0; k < len; ++k) {
                                    int state = 2 * row[k + lag] + row[k];
                                    if (!j)
                                        ++totals[4 * r + state];
                                    if (state < 3)
                                        maps[state].data[r * width + k] = 1;
                                }
                            }
                        }
                        {
                            TileWrite input(y);
                            auto past = input.data;
                            std::memset(past, 0, tile * width * 2);
                            for (int r = 0; r < w; ++r) {
                                auto row = x + size_t(j + r) * time + q;
                                for (int k = 0; k < len; ++k) {
                                    past[r * width + k] = row[k];
                                    source[r] += row[k];
                                }
                            }
                        }
                        for (int key = 0; key < 3; ++key)
                            @autoreleasepool {
                                NSError *err = nil;
                                auto input = [[MLDictionaryFeatureProvider alloc]
                                    initWithDictionary:@{@"x" : mask[key], @"y" : y}
                                                 error:&err];
                                check(input != nil, "Core ML features: ", err);
                                auto output = [model predictionFromFeatures:input error:&err];
                                auto counts = [output featureValueForName:@"counts"].multiArrayValue;
                                check(counts && counts.dataType == MLMultiArrayDataTypeFloat16 &&
                                          [counts.shape isEqualToArray:@[ @1, @1024, @1024 ]],
                                      "Core ML predictions: ", err);
                                auto data = static_cast<const __fp16 *>(counts.dataPointer);
                                int stride = counts.strides[1].intValue, step = counts.strides[2].intValue;
                                for (int r = 0; r < h; ++r)
                                    for (int c = 0; c < w; ++c)
                                        planes[(key * h + r) * w + c] += int(data[r * stride + c * step]);
                            }
                    }
                    if (previous.valid())
                        previous.get();
                    previous = std::async(std::launch::async, [i, j, h, w, planes = std::move(planes), totals,
                                                               source = std::move(source), &consume] {
                        consume(i, j, h, w, planes.data(), totals.data(), source.data());
                    });
                }
            }
            if (previous.valid())
                previous.get();
        } else
            throw std::runtime_error("Core ML requires macOS 15 or later");
    }
}

// Fixed-capacity tiles. The first target block is the largest. Later
// blocks, including a short tail, reuse these allocations without growing.
struct MomentTiles {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> state;
    id<MTLBuffer> x = nil, y = nil, z = nil;
    const double *source = nullptr;
    bool direct = false, all_products = false;
    int nr = 0, nc = 0, source_rows = 0, samples = 0, loaded = -1;
    uint64_t room;

    MomentPlan::Views prepare(int rows, int cols, int n, int history, bool reuse_current) {
        check(rows > 0 && cols > 0 && n > 0 && room >= 8*(2ull*n+1),
              "Metal Gaussian moments need room for two rows and their product");
        source_rows = nr = rows;
        nc = cols;
        samples = n;
        // Bound elements before multiplying by n to avoid overflow.
        const auto max_cells = std::max(1, (1 << 27)/n);
        while (int64_t(nr)*nc > max_cells ||
               (uint64_t(nr)+nc)*n + uint64_t(nr)*nc > room/8) {
            if (nr >= nc) nr -= nr/2;
            else nc -= nc/2;
        }
        auto allocate = [&](size_t size) {
            return [device newBufferWithLength:size*sizeof(double) options:MTLResourceStorageModeShared];
        };
        // Move the existing host panels into shared storage only if they fit
        // under the same device budget. The shader uses 32-bit element indices.
        const bool full = nr == rows && nc == cols;
        const size_t nx = size_t(nr)*n, ny = size_t(nc)*n, nz = size_t(nr)*nc;
        const size_t extra_y = ny * (history - int(reuse_current)), extra_z = nz * history;
        size_t remaining = room/8 - nx - ny - nz;
        direct = full && extra_y <= remaining && ny + extra_y <= UINT32_MAX;
        if (direct) remaining -= extra_y;
        all_products = full && extra_z <= remaining && nz + extra_z <= UINT32_MAX;
        x = allocate(nx);
        y = allocate(ny + (direct ? extra_y : 0));
        z = allocate(nz + (all_products ? extra_z : 0));
        check(x && y && z, "Metal Gaussian workspace allocation");
        MomentPlan::Views views;
        if (nr != rows) return views;
        // The host gathers and centers in this allocation before the first commit.
        loaded = 0;
        views.source = static_cast<double *>(x.contents);
        if (nc == cols) {
            if (direct) {
                views.future = static_cast<double *>(y.contents);
                if (extra_y) views.past = views.future + ny;
            }
            views.last_product = static_cast<double *>(z.contents);
            if (all_products) views.past_products = views.last_product + nz;
        }
        return views;
    }

    void run(const double *a, const double *b, double *out, int rows, int cols, int n, int source_row) {
        if (!source) source = a;
        check(nr != rows || a == x.contents, "Unexpected Metal source storage");
        check(source == a && source_rows == rows && samples == n, "Gaussian source changed within one fit");
        const unsigned zero = 0;
        const bool from_source = direct && source_row >= 0;
        const bool symmetric = from_source || (a == b && rows == cols && nr == rows && nc == cols);
        // Select a panel in the shared source or target allocation. The
        // final short block packs its history rows with its own stride.
        const unsigned first = from_source ? unsigned(source_row) :
            direct ? unsigned((b - static_cast<const double *>(y.contents)) / n) : 0u;
        const unsigned offset = all_products ? unsigned(out - static_cast<double *>(z.contents)) : 0u;
        const unsigned layout[] = {direct, symmetric, first, offset};
        for (int64_t j = 0; j < cols; j += nc) {
            const unsigned w = std::min<int64_t>(nc, cols-j);
            auto *dst = static_cast<double *>(y.contents);
            // Transpose in cache-sized panels, directly into GPU-visible memory.
            for (unsigned c0 = 0; !direct && c0 < w; c0 += 32)
                for (int64_t q0 = 0; q0 < n; q0 += 32)
                    for (unsigned c = c0; c < std::min(w, c0+32); ++c)
                        for (int64_t q = q0; q < std::min<int64_t>(n, q0+32); ++q)
                            dst[q*w+c] = b[(j+c)*n+q];
            for (int64_t i = 0; i < rows; i += nr) @autoreleasepool {
                const auto h = std::min<int64_t>(nr, rows-i);
                if (loaded != i) {
                    std::memcpy(x.contents, a+i*n, h*n*sizeof(double));
                    loaded = int(i);
                }
                auto cmd = [queue commandBuffer];
                auto enc = [cmd computeCommandEncoder];
                check(enc != nil, "Metal Gaussian encoder");
                [enc setComputePipelineState:state];
                [enc setBuffer:x offset:0 atIndex:0];
                [enc setBuffer:(from_source ? x : y) offset:0 atIndex:1];
                [enc setBuffer:z offset:0 atIndex:2];
                [enc setBytes:&n length:4 atIndex:3];
                [enc setBytes:&w length:4 atIndex:4];
                [enc setBytes:&rows length:4 atIndex:5];
                [enc setBytes:&zero length:4 atIndex:6];
                [enc setBytes:layout length:sizeof(layout) atIndex:7];
                [enc dispatchThreads:MTLSizeMake(h*w, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                check(cmd.status == MTLCommandBufferStatusCompleted, "Metal Gaussian execution: ", cmd.error);
                if (all_products || out == z.contents) {
                    // Normalize directly in the slot consumed by the solver.
                    for (int64_t t = 0; t < h*w; ++t) out[t] /= n;
                    continue;
                }
                const auto *values = static_cast<const double *>(z.contents);
                for (int64_t r = 0; r < h; ++r)
                    for (unsigned c = 0; c < w; ++c)
                        out[(i+r)*cols+j+c] = values[r*w+c]/n;
            }
        }
    }
};

MomentPlan make_moment_plan(const std::string &root, uint64_t room) {
    @autoreleasepool {
        static Metal gpu;
        static auto queue = [gpu.device newCommandQueue];
        check(queue != nil, "Metal Gaussian queue");
        auto work = std::make_shared<MomentTiles>();
        work->device = gpu.device;
        work->queue = queue;
        work->state = gpu.pipeline(root + "/csrc/moments.metal", "moments", 0, 1, 128);
        work->room = std::min<uint64_t>(room, gpu.device.maxBufferLength);
        return {
            [work](int rows, int cols, int n, int history, bool reuse_current) {
                @autoreleasepool { return work->prepare(rows, cols, n, history, reuse_current); }
            },
            [work](const double *a, const double *b, double *out, int rows, int cols, int n, int source_row) {
                @autoreleasepool { work->run(a,b,out,rows,cols,n,source_row); }
            }
        };
    }
}

void moments_gpu(const std::string &root, const double *a, const double *b, double *out, int rows, int cols,
                 int samples, bool mean, int cells, size_t row_stride, size_t col_stride, const Buffer *activity, unsigned live) {
    @autoreleasepool {
        static Metal gpu;
        auto state = gpu.pipeline(root + "/csrc/moments.metal", "moments", 0, activity ? 2 : 0, 32);
        static auto queue = [gpu.device newCommandQueue];
        const int cell_rows = rows;
        rows *= cells;
        if (!row_stride) row_stride = cols;
        const int batch = std::min(rows, std::max(1, (1 << 27) / samples / cols));
        auto alloc = [&](size_t count) {
            return [gpu.device newBufferWithLength:count * sizeof(double) options:MTLResourceStorageModeShared];
        };
        if (activity) check(rows == batch && cells == 1 && live > 0 && live <= size_t(rows)*cols,
                            "invalid compact Gaussian dispatch");
        auto y = alloc(size_t(cells) * cols * samples);
        auto x = alloc(size_t(batch) * samples);
        auto z = alloc(size_t(batch) * cols);
        check(queue && x && y && z, "Metal moments allocation");
        if (activity) std::memset(z.contents, 0, size_t(rows)*cols*sizeof(double));
        auto transposed = static_cast<double *>(y.contents);
        for (int cell = 0; cell < cells; ++cell)
            for (int c0 = 0; c0 < cols; c0 += 32)
                for (int k0 = 0; k0 < samples; k0 += 32)
                    for (int c = c0; c < std::min(c0 + 32, cols); ++c)
                        for (int k = k0; k < std::min(k0 + 32, samples); ++k)
                            transposed[(size_t(cell)*samples+k)*cols+c] = b[(size_t(cell)*cols+c)*samples+k];
        for (int i = 0; i < rows; i += batch)
            @autoreleasepool {
                int h = std::min(rows - i, batch);
                std::memcpy(x.contents, a + size_t(i) * samples, size_t(h) * samples * sizeof(double));
                auto command = [queue commandBuffer];
                auto encoder = [command computeCommandEncoder];
                check(encoder != nil, "Metal moments encoder");
                [encoder setComputePipelineState:state];
                [encoder setBuffer:x offset:0 atIndex:0];
                [encoder setBuffer:y offset:0 atIndex:1];
                [encoder setBuffer:z offset:0 atIndex:2];
                [encoder setBytes:&samples length:4 atIndex:3];
                [encoder setBytes:&cols length:4 atIndex:4];
                [encoder setBytes:&cell_rows length:4 atIndex:5];
                [encoder setBytes:&i length:4 atIndex:6];
                if (activity)
                    [encoder setBuffer:(__bridge id<MTLBuffer>)activity->metal.get() offset:0 atIndex:7];
                [encoder dispatchThreads:MTLSizeMake(activity ? live : size_t(h) * cols, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [encoder endEncoding];
                [command commit];
                [command waitUntilCompleted];
                check(command.status == MTLCommandBufferStatusCompleted, "Metal moments: ", command.error);
                auto values = static_cast<const double *>(z.contents);
                for (int r = 0; r < h; ++r)
                    for (int c = 0; c < cols; ++c) {
                        const double v = values[size_t(r)*cols+c];
                        out[size_t(i+r)*row_stride + size_t(c)*col_stride] = mean ? v / samples : v;
                    }
            }
    }
}

// A bit per output, grouped in the same 4x4 panels as the NEON kernel.
// Cells have independent planes so a partial panel cannot cross a cell.
struct OverlapMask {
    int width = 0, plane = 0;
    bool complete = false;
    std::vector<uint16_t> bits;
    void reset(int cells, int rows, int cols) {
        width = (cols + 3) / 4;
        plane = width * ((rows + 3) / 4);
        bits.assign(cells * plane, 0);
        complete = false;
    }
    Buffer compact(int cols, unsigned &live) const {
        live = 0;
        for (auto word : bits) live += __builtin_popcount(word);
        if (!live) return {};
        return shared_words(live, [&](uint32_t *indices) {
            for (int i = 0; i < plane; ++i) {
                unsigned word = bits[i];
                while (word) {
                    const auto bit = __builtin_ctz(word);
                    const auto r = (i / width) * 4 + bit / 4;
                    const auto c = (i % width) * 4 + bit % 4;
                    *indices++ = r*cols + c;
                    word &= word-1;
                }
            }
        });
    }
    static unsigned bit(int i, int j) { return 1u << ((i % 4) * 4 + j % 4); }
    uint16_t &panel(int cell, int i, int j) {
        return bits[cell*plane + (i/4)*width + j/4];
    }
    bool has(int cell, int i, int j) const {
        return complete || (bits[cell*plane + (i/4)*width + j/4] & bit(i,j));
    }
};

// A block of at most 512 binary products sums exactly in FP16. Zero overlap
// certifies a zero dot product. Keep all nonzero sums in original FP64 order.
static void overlap(const std::string &root, const double *a, const double *b, int rows, int cols, int samples,
                    OverlapMask &active, int cells = 1) {
    @autoreleasepool {
        if (@available(macOS 15.0, *)) {
            static MLModel *model = load_count_model(root);
            auto mask = [] {
                NSError *err = nil;
                auto m = [[MLMultiArray alloc] initWithShape:@[ @1, @1024, @512 ]
                                                    dataType:MLMultiArrayDataTypeFloat16
                                                       error:&err];
                check(m && m.strides[1].intValue == 512 && m.strides[2].intValue == 1, "Gaussian mask", err);
                return m;
            };
            active.reset(cells, rows / cells, cols / cells);
            auto x = mask(), y = mask();
            for (int q = 0; q < samples; q += 512)
                @autoreleasepool {
                    auto fill = [&](MLMultiArray *m, const double *src, int n) {
                        auto dst = static_cast<__fp16 *>(m.dataPointer);
                        if (!q) std::fill(dst + n*512, dst + 1024*512, 0);
                        const int len = std::min(512, samples - q);
                        for (int i = 0; i < n; ++i) {
                            auto *row = dst + i*512;
                            for (int k = 0; k < len; ++k)
                                row[k] = src[size_t(i) * samples + q + k] != 0.;
                            std::fill(row + len, row + 512, 0);
                        }
                    };
                    fill(x, a, rows);
                    fill(y, b, cols);
                    NSError *err = nil;
                    auto inputs = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x" : x, @"y" : y}
                                                                                    error:&err];
                    check(inputs != nil, "Gaussian Core ML inputs", err);
                    auto result = [model predictionFromFeatures:inputs error:&err];
                    auto z = [result featureValueForName:@"counts"].multiArrayValue;
                    check(z && z.dataType == MLMultiArrayDataTypeFloat16 &&
                              [z.shape isEqualToArray:@[ @1, @1024, @1024 ]],
                          "Gaussian Core ML output", err);
                    auto p = static_cast<const __fp16 *>(z.dataPointer);
                    int stride = z.strides[1].intValue, step = z.strides[2].intValue;
                    // Only the diagonal cell blocks participate in the regressions.
                    bool complete = true;
                    const int h = rows / cells, w = cols / cells;
                    for (int i = 0; i < rows; ++i) {
                        const auto *row = p + i * stride + (i / h) * w * step;
                        for (int j = 0; j < w; ++j) {
                            auto &panel = active.panel(i/h, i%h, j);
                            const auto bit = OverlapMask::bit(i%h, j);
                            if (row[j*step] != 0) panel |= bit;
                            complete &= (panel & bit) != 0;
                        }
                    }
                    active.complete = complete;
                    if (complete) break;
                }
        } else
            throw std::runtime_error("Core ML requires macOS 15+");
    }
}

// Accumulate independent output columns in NEON lanes. All sums retain
// sample order and separate multiplication and addition roundings.
static void host_panel(const double *x, const double *y, double *out, int h, int w, int n,
                       size_t rs, size_t cs, bool mean, OverlapMask *active) {
    int c = 0;
    for (; c + 4 <= w && h >= 4; c += 4) {
        const double *b = y + size_t(c)*n;
        for (int r = 0; r < h; r += 4) {
            const int count = std::min(4, h-r);
            const double *a = x + size_t(r)*n;
            const unsigned mask = active ? active->panel(0,r,c) : 0xffffu;
            if (count == 4 && __builtin_popcount(mask) >= 8) {
                float64x2_t sums[4][2] = {};
                for (int k = 0; k < n; ++k) {
                    const float64x2_t lo = {b[k], b[n+k]};
                    const float64x2_t hi = {b[2*n+k], b[3*n+k]};
                    for (int j = 0; j < 4; ++j) {
                        const double v = a[j*n+k];
                        sums[j][0] = vaddq_f64(sums[j][0], vmulq_n_f64(lo, v));
                        sums[j][1] = vaddq_f64(sums[j][1], vmulq_n_f64(hi, v));
                    }
                }
                for (int j = 0; j < 4; ++j)
                    for (int t = 0; t < 4; ++t) {
                        const double v = sums[j][t/2][t%2];
                        out[(r+j)*rs+(c+t)*cs] = (mask & OverlapMask::bit(j,t)) ? (mean ? v/n : v) : 0.;
                    }
            } else {
                for (int j = 0; j < count; ++j)
                    for (int t = 0; t < 4; ++t) {
                        double v = 0;
                        if (mask & OverlapMask::bit(j,t))
                            for (int k = 0; k < n; ++k) v += a[j*n+k] * b[t*n+k];
                        out[(r+j)*rs+(c+t)*cs] = mean ? v/n : v;
                    }
            }
        }
    }
    for (int r = 0; r < h; ++r)
        for (int j = c; j < w; ++j) {
            double v = 0;
            if (!active || active->has(0,r,j))
                for (int k = 0; k < n; ++k) v += x[size_t(r)*n+k] * y[size_t(j)*n+k];
            out[r*rs+j*cs] = mean ? v/n : v;
        }
}

// Routing only. No output is omitted on the strength of a sample.
// Jitter the probes within strata to avoid aliasing periodic row patterns.
static bool sparse_support(const double *a, const double *b, int rows, int cols, int samples) {
    constexpr int probes = 16;
    constexpr int max_hits = probes * probes * 3 / 16;
    if (cols < 128 || double(rows) * cols * samples < (1 << 25)) return false;
    uint32_t state = 0x6a09e667;
    auto pick = [&](int i, int n) {
        state = 1664525u * state + 1013904223u;
        return size_t(uint64_t(i * 256 + (state >> 24)) * n / (probes * 256));
    };
    int hits = 0;
    for (int i = 0; i < probes; ++i) {
        const auto *x = a + pick(i, rows)*samples;
        for (int j = 0; j < probes; ++j) {
            const auto *y = b + pick(j, cols)*samples;
            for (int k = 0; k < samples; ++k)
                if (x[k] != 0 && y[k] != 0) {
                    if (++hits > max_hits) return false;
                    break;
                }
        }
    }
    return true;
}

// Every requested lane owns an initial range. Subsequent claims are
// disjoint and sized for the lane, so a slow worker cannot hold up a queue
// of preassigned shards. Small products keep a single range per lane.
template<class Run>
static void distribute(int total, int ml, int gpu, bool dynamic, Run run) {
    const int cpu = total - ml - gpu;
    auto chunk = [dynamic](int count) {
        return dynamic && count ? std::max(1, count / 3) : count;
    };
    const int m = chunk(ml), g = chunk(gpu), c = chunk(cpu);
    std::atomic<int64_t> next{int64_t(m) + g + c};
    auto worker = [&](int first, int step, bool screen, bool metal) {
        for (int64_t i = first; i < total; i = next.fetch_add(step, std::memory_order_relaxed))
            run(int(i), int(std::min<int64_t>(total, i + step)), screen, metal);
    };
    std::future<void> model, device;
    if (g) device = std::async(std::launch::async, worker, m, g, false, true);
    if (m) model = std::async(std::launch::async, worker, 0, m, true, false);
    if (c) worker(m + g, c, false, false);
    if (device.valid()) device.get();
    if (model.valid()) model.get();
}

// One persistent Metal consumer per product. A single pending slot bounds
// shared index storage and provides backpressure to the Core ML producer.
class ScreenedQueue {
    std::mutex lock;
    std::condition_variable ready;
    std::function<void()> pending;
    bool closed = false;
    std::exception_ptr error;
    std::future<void> consumer;

    void drain() {
        try {
            for (;;) {
                std::function<void()> job;
                {
                    std::unique_lock<std::mutex> guard(lock);
                    ready.wait(guard, [&] { return closed || pending; });
                    if (!pending) return;
                    job.swap(pending);
                }
                ready.notify_one();
                job();
            }
        } catch (...) {
            std::lock_guard<std::mutex> guard(lock);
            error = std::current_exception();
            ready.notify_one();
        }
    }
    void close() {
        std::lock_guard<std::mutex> guard(lock);
        closed = true;
        ready.notify_one();
    }
public:
    void submit(std::function<void()> job) {
        if (!consumer.valid()) consumer = std::async(std::launch::async, [this] { drain(); });
        std::unique_lock<std::mutex> guard(lock);
        ready.wait(guard, [&] { return !pending || error; });
        if (error) std::rethrow_exception(error);
        pending.swap(job);
        ready.notify_one();
    }
    void finish() {
        close();
        if (consumer.valid()) consumer.get();
        if (error) std::rethrow_exception(error);
    }
    ~ScreenedQueue() {
        close();
        if (consumer.valid()) consumer.wait();
    }
};

static void screened_products(const std::string &root, const double *a, const double *b,
                              double *out, int rows, int cols, int samples,
                              size_t rs, size_t cs, bool mean, bool cpu) {
    const int tile = std::min(1024, std::max(1, (1 << 25) / samples));
    const int height = std::min(tile, std::max(1, (1 << 26) / samples / std::min(tile, cols)));
    // A Core ML prediction uses a fixed 1024 x 512 input. Reserve
    // whole screening tiles before allowing CPU workers to take more.
    const bool share = cpu && rows / height >= 5;
    const int limit = cpu && !share ? rows / 2 : rows;
    const int host_start = share ? height : limit;
    const int host_rows = share ? std::max(1, height / 2) : rows - host_start;
    std::atomic<int64_t> next{host_start + host_rows};
    std::future<void> host;
    if (cpu) host = std::async(std::launch::async, [&] {
        for (int64_t i = host_start; i < rows; i = next.fetch_add(host_rows)) {
            const int h = std::min<int64_t>(host_rows, rows-i);
            host_panel(a + i*samples, b, out+i*rs, h, cols, samples, rs, cs, mean, nullptr);
        }
    });
    ScreenedQueue queue;
    for (int64_t i = 0; i < limit; i = share ? next.fetch_add(height) : i + height) {
        const int h = std::min<int64_t>(height, limit-i);
        for (int j = 0; j < cols; j += tile) {
            const int w = std::min(cols-j, tile);
            const auto *x = a + i*samples, *y = b + size_t(j)*samples;
            auto *dst = out + i*rs + j*cs;
            OverlapMask mask;
            overlap(root, x, y, h, w, samples, mask);
            unsigned live = 0;
            Buffer ids = mask.complete ? Buffer{} : mask.compact(w, live);
            if (!live && !mask.complete) {
                for (int r = 0; r < h; ++r)
                    for (int c = 0; c < w; ++c) dst[r*rs+c*cs] = 0;
                continue;
            }
            auto consume = [=, &root] {
                moments_gpu(root, x, y, dst, h, w, samples, mean, 1, rs, cs, live ? &ids : nullptr, live);
            };
            if (limit <= height && cols <= tile) consume();
            else queue.submit(consume);
        }
    }
    queue.finish();
    if (host.valid()) host.get();
}

void grouped_cross(const std::string &root, const std::vector<std::string> &devices, const double *a, const double *b,
                   double *out, int rows, int cols, int samples, bool mean, int cells) {
    auto has = [&](const char *name) { return std::find(devices.begin(), devices.end(), name) != devices.end(); };
    bool gpu = has("metal"), ml = has("coreml"), cpu = has("cpu");
    int parts = int(gpu) + ml + cpu;
    check(parts >= 2 && parts == int(devices.size()) && rows > 0 && cols > 0 && samples > 0,
          "invalid Gaussian group");
    check(!gpu || metal_available(), "Metal unavailable");
    check(!ml || neural_engine_available(), "Core ML requires macOS 15+ and a Neural Engine");
    // For small regressions batch independent cells. Only matching cell
    // blocks contribute to the fit. Keep the output in original cell order.
    if (cells > 1) {
        check(cells >= parts && rows <= 1024 && cols <= 1024, "invalid Gaussian cell batch");
        int nml = ml ? cells / parts : 0, ngpu = gpu ? (cells - nml) / (1 + int(cpu)) : 0;
        auto work = [&](int first, int end, bool screen, bool metal) {
            if (metal) {
                moments_gpu(root, a + size_t(first) * rows * samples, b + size_t(first) * cols * samples,
                            out + size_t(first) * rows * cols, rows, cols, samples, false, end - first);
                return;
            }
            int step = 1024 / std::max(rows, cols);
            for (int f = first; f < end; f += step) {
                int count = std::min(end - f, step);
                OverlapMask active;
                if (screen) {
                    overlap(root, a + size_t(f) * rows * samples, b + size_t(f) * cols * samples, count * rows,
                            count * cols, samples, active, count);
                }
                for (int cell = f; cell < f + count; ++cell)
                    for (int r = 0; r < rows; ++r)
                        for (int c = 0; c < cols; ++c) {
                            double v = 0;
                            if (!screen || active.has(cell-f,r,c))
                                for (int k = 0; k < samples; ++k)
                                    v += a[(size_t(cell) * rows + r) * samples + k] *
                                         b[(size_t(cell) * cols + c) * samples + k];
                            out[(size_t(cell) * rows + r) * cols + c] = v;
                        }
            }
        };
        const int model_batch = 1024 / std::max(rows, cols);
        const bool dynamic = cells >= 6*parts && (gpu || cells >= 6*model_batch) &&
                             double(cells)*rows*cols*samples >= (1 << 25);
        distribute(cells, nml, ngpu, dynamic, work);
        return;
    }
    // Split on the larger dimension so single-source regressions still use every requested worker.
    bool flip = cols > rows;
    if (flip) {
        std::swap(a, b);
        std::swap(rows, cols);
    }
    check(rows >= parts, "Gaussian product needs at least one row per requested backend");
    int nml = ml ? rows / parts : 0, ngpu = gpu ? (rows - nml) / (1 + int(cpu)) : 0;
    // Metal emulates binary64, while the host computes native 4x4 panels.
    // Leave tiny products evenly divided. Larger grids amortize dispatch.
    if (gpu && double(rows)*cols*samples >= (1 << 22)) {
        const int pool = cpu ? rows - nml : rows;
        const int divisor = !cpu || double(rows)*cols*samples >= (1 << 27) ? 4 : 6;
        ngpu = std::clamp((pool + divisor/2) / divisor, 1, pool - 1);
        if (!cpu) nml = rows - ngpu;
    }
    auto work = [&](int first, int end, bool screen, bool metal) {
        int tile = std::min(1024, std::max(1, (1 << 25) / samples));
        for (int i = first; i < end; i += tile)
            for (int j = 0; j < cols; j += tile) {
                int h = std::min(tile, end - i), w = std::min(tile, cols - j);
                auto x = a + size_t(i) * samples, y = b + size_t(j) * samples;
                OverlapMask active;
                if (screen) {
                    overlap(root, x, y, h, w, samples, active);
                }
                const size_t rs = flip ? 1 : cols, cs = flip ? rows : 1;
                auto *dst = out + i*rs + j*cs;
                if (metal)
                    moments_gpu(root, x, y, dst, h, w, samples, mean, 1, rs, cs);
                else {
                    const bool dense = !screen || active.complete;
                    host_panel(x, y, dst, h, w, samples, rs, cs, mean, dense ? nullptr : &active);
                }
            }
    };
    // Core ML screens support, Metal reduces surviving pairs, and
    // the CPU may claim independent rows from the same range.
    if (gpu && ml && sparse_support(a, b, rows, cols, samples)) {
        screened_products(root, a, b, out, rows, cols, samples,
                          flip ? 1 : cols, flip ? rows : 1, mean, cpu);
        return;
    }
    // Repeated predictions on partially filled masks cost more than
    // balancing small two-device products. Keep those on one range each.
    const bool enough_tiles = !ml || (gpu && cpu) || nml >= 1024;
    const bool dynamic = enough_tiles && rows >= 96 &&
                         double(rows)*cols*samples >= (ml ? (1 << 28) : (1 << 27));
    distribute(rows, nml, ngpu, dynamic, work);
}
} // namespace apple_te
