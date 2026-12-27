// Objective-C++ is confined to the Metal API boundary. No Python calls
// and no shader source compilation during inference.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <torch/mps.h>
#include "metal_hte.h"
#include "tenex_metallib.inc"
#include <cstring>
#include <exception>
#include <string>

namespace tenex_metal {
namespace {
struct Params {
    uint32_t n, samples, lag, observations;
    uint32_t source, target, width, stride;
    uint64_t offset;
    uint32_t segmented, padding;
};
static_assert(sizeof(Params) == 48);

void fail(const char* what, NSError* error) {
    throw std::runtime_error(std::string("TENEX Metal ") + what + ": " +
                             (error ? error.localizedDescription.UTF8String : "resource unavailable"));
}

struct Runtime {
    id<MTLDevice> device;
    id<MTLComputePipelineState> local, large, pack, binary;

    Runtime() {
        device = MTLCreateSystemDefaultDevice();
        if (!device || !device.hasUnifiedMemory)
            throw std::runtime_error("TENEX Metal requires an Apple GPU with unified memory");
        NSError* error = nil;
        auto blob = dispatch_data_create(metallib, sizeof(metallib), nullptr, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        id<MTLLibrary> library = [device newLibraryWithData:blob error:&error];
        if (!library) fail("library load", error);
        auto pipeline = [&](NSString* name) {
            id<MTLFunction> function = [library newFunctionWithName:name];
            if (!function) fail("missing function", nil);
            NSError* problem = nil;
            auto state = [device newComputePipelineStateWithFunction:function error:&problem];
            if (!state) fail("pipeline creation", problem);
            return state;
        };
        local = pipeline(@"hte_local");
        large = pipeline(@"hte_large");
        pack = pipeline(@"hte_pack");
        binary = pipeline(@"hte_binary");
        if (local.threadExecutionWidth != 32 || large.threadExecutionWidth != 32 ||
            binary.threadExecutionWidth != 32 || binary.maxTotalThreadsPerThreadgroup < 32 ||
            pack.maxTotalThreadsPerThreadgroup < 32 || local.maxTotalThreadsPerThreadgroup < 128 ||
            large.maxTotalThreadsPerThreadgroup < 128 ||
            local.staticThreadgroupMemoryLength + 4096 * sizeof(uint32_t) > device.maxThreadgroupMemoryLength)
            throw std::runtime_error("TENEX Metal threadgroup requirements exceed this device's limits");
    }

    id<MTLBuffer> buffer(size_t size, MTLResourceOptions options) const {
        if (!size || size > device.maxBufferLength)
            throw std::invalid_argument("TENEX Metal buffer size exceeds the device limit");
        auto result = [device newBufferWithLength:size options:options];
        if (!result) fail("allocation", nil);
        return result;
    }
    id<MTLBuffer> upload(const void* data, size_t bytes) const {
        auto result = buffer(bytes, MTLResourceStorageModeShared);
        std::memcpy(result.contents, data, bytes);
        return result;
    }
};

const Runtime& runtime() {
    static const Runtime rt;
    return rt;
}

id<MTLBuffer> handle(const Shared& data) {
    return (__bridge id<MTLBuffer>)data.buffer.get();
}
} // namespace

Shared allocate(size_t bytes) {
    @autoreleasepool {
        auto buffer = runtime().buffer(bytes, MTLResourceStorageModeShared);
        auto owner = std::shared_ptr<void>((__bridge_retained void*)buffer,
                                           [](void* p) { (void)CFBridgingRelease(p); });
        return {std::move(owner), static_cast<uint8_t*>(buffer.contents)};
    }
}

void run(const Inputs& in, const int32_t* counts, const uint8_t* selected, void* output) {
    @autoreleasepool {
        const auto& rt = runtime();
        id<MTLBuffer> scores = (__bridge id<MTLBuffer>)output;
        if (!scores || scores.device.registryID != rt.device.registryID ||
            scores.length < size_t(in.n) * in.n * sizeof(float))
            throw std::runtime_error("Invalid MPS output buffer for TENEX Metal");
        const Plan work = plan(counts, in.n, selected,
                               std::min<size_t>(rt.device.maxBufferLength, rt.device.recommendedMaxWorkingSetSize / 32));
        if (work.launches.empty()) return; // caller allocated a zero matrix
        auto sizes = rt.upload(counts, sizeof(int32_t) * in.n);
        auto rows = rt.upload(work.rows.data(), work.rows.size() * sizeof(uint32_t));
        auto corr = rt.upload(in.correction.data(), in.n * sizeof(int64_t));
        auto past = in.past.empty() ? rows : rt.upload(in.past.data(), in.past.size() * sizeof(uint32_t));
        const uint32_t words = (in.observations + 31) / 32;
        id<MTLBuffer> scratch = nil, ab = nil;
        if (work.binary) {
            scratch = rt.buffer(size_t(in.n) * words * 8, MTLResourceStorageModePrivate);
            ab = rt.upload(in.binary_ab.data(), size_t(in.n) * 4 * sizeof(uint32_t));
        } else if (work.scratch_bytes) {
            scratch = rt.buffer(work.scratch_bytes, MTLResourceStorageModePrivate);
        }
        // Encode on PyTorch's serial queue, after the MPS output initialization.
        // The single final wait keeps every shared allocation live and reports
        // command errors before the result is handed to the caller.
        __block std::exception_ptr failure;
        dispatch_sync(torch::mps::get_dispatch_queue(), ^{
            @autoreleasepool {
                try {
                    id<MTLCommandBuffer> command = torch::mps::get_command_buffer();
                    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
                    if (!encoder) fail("command encoding", nil);
                    [encoder setBuffer:scores offset:0 atIndex:0];
                    [encoder setBuffer:handle(in.bins) offset:0 atIndex:1];
                    [encoder setBuffer:sizes offset:0 atIndex:2];
                    [encoder setBuffer:rows offset:0 atIndex:3];
                    [encoder setBuffer:handle(in.terms) offset:0 atIndex:4];
                    [encoder setBuffer:corr offset:0 atIndex:5];
                    [encoder setBuffer:past offset:0 atIndex:6];
                    if (scratch) [encoder setBuffer:scratch offset:0 atIndex:8];
                    Params p = {in.n, in.samples, in.lag, in.observations, 0, 0, 0, words, 0, !in.past.empty(), 0};
                    if (work.binary) {
                        [encoder setComputePipelineState:rt.pack];
                        [encoder setBytes:&p length:sizeof(p) atIndex:7];
                        [encoder dispatchThreads:MTLSizeMake(words, in.n, 1)
                           threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        [encoder setBuffer:ab offset:0 atIndex:9];
                    }
                    for (const auto& d : work.launches) {
                        p.source = d.source;
                        p.target = d.target;
                        p.width = d.width;
                        p.stride = work.binary ? words : d.stride;
                        auto state = work.binary ? rt.binary : (d.local ? rt.local : rt.large);
                        [encoder setComputePipelineState:state];
                        if (d.local && !work.binary)
                            [encoder setThreadgroupMemoryLength:d.local * sizeof(uint32_t) atIndex:0];
                        for (p.offset = 0; p.offset < d.pairs; p.offset += d.batch) {
                            const auto groups = std::min<uint64_t>(d.batch, d.pairs - p.offset);
                            [encoder setBytes:&p length:sizeof(p) atIndex:7];
                            [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                                    threadsPerThreadgroup:MTLSizeMake(work.binary ? 32 : 128, 1, 1)];
                        }
                    }
                    [encoder endEncoding];
                    torch::mps::synchronize();
                    if (command.status == MTLCommandBufferStatusError) fail("execution", command.error);
                } catch (...) {
                    failure = std::current_exception();
                }
            }
        });
        if (failure) std::rethrow_exception(failure);
    }
}
} // namespace tenex_metal
