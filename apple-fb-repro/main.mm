//Host driver for the Metal codegen repro. Runs causal flash attention with
//random Q/K/V and checks the one invariant that needs no CPU reference:
//with a causal mask, query row 0 attends only to key 0, so output row 0 of
//every head must equal V row 0 (softmax over a single element is 1.0).
//PASS with the -O0-compiled metallib, FAIL with default optimization.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>

static uint16_t f2bf(float f) { uint32_t b; memcpy(&b, &f, 4); return (uint16_t)((b + 0x8000) >> 16); }
static float bf2f(uint16_t h) { uint32_t b = (uint32_t)h << 16; float f; memcpy(&f, &b, 4); return f; }

struct AttentionParams { uint32_t M, N, D, NH; };

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <metallib>\n", argv[0]); return 2; }
    const uint32_t M = 256, N = 384, D = 64, NH = N / D;
    const uint32_t TILE = 64;

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&err];
    if (!lib) { fprintf(stderr, "lib: %s\n", err.localizedDescription.UTF8String); return 2; }
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"flashAttentionForward"] error:&err];
    if (!pso) { fprintf(stderr, "pso: %s\n", err.localizedDescription.UTF8String); return 2; }

    size_t elems = (size_t)M * N;
    id<MTLBuffer> q = [dev newBufferWithLength:elems*2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> k = [dev newBufferWithLength:elems*2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> v = [dev newBufferWithLength:elems*2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> out = [dev newBufferWithLength:elems*2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> l = [dev newBufferWithLength:(size_t)M*NH*4 options:MTLResourceStorageModeShared];
    AttentionParams p{M, N, D, NH};

    srand(7);
    auto fill = [&](id<MTLBuffer> b) {
        auto* d = (uint16_t*)b.contents;
        for (size_t i = 0; i < elems; ++i) d[i] = f2bf(((float)rand()/RAND_MAX - 0.5f) * 2.0f);
    };
    fill(q); fill(k); fill(v);

    id<MTLCommandQueue> queue = [dev newCommandQueue];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setThreadgroupMemoryLength:TILE*D*4 atIndex:0];
    [enc setThreadgroupMemoryLength:TILE*TILE*2 atIndex:1];
    [enc setThreadgroupMemoryLength:TILE*4 atIndex:2];
    [enc setThreadgroupMemoryLength:TILE*4 atIndex:3];
    [enc setBuffer:q offset:0 atIndex:0];
    [enc setBuffer:k offset:0 atIndex:1];
    [enc setBuffer:v offset:0 atIndex:2];
    [enc setBuffer:out offset:0 atIndex:3];
    [enc setBuffer:l offset:0 atIndex:4];
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((M/TILE)*NH, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusError) { fprintf(stderr, "cmdbuf error\n"); return 2; }

    //check: out[0, h*D + c] must equal v[0, h*D + c] for every head
    auto* ob = (uint16_t*)out.contents;
    auto* vb = (uint16_t*)v.contents;
    float maxdiff = 0;
    for (uint32_t c = 0; c < N; ++c) maxdiff = fmaxf(maxdiff, fabsf(bf2f(ob[c]) - bf2f(vb[c])));
    printf("max |out_row0 - V_row0| = %f  ->  %s\n", maxdiff,
           maxdiff < 0.05f ? "PASS (causal mask applied)" : "FAIL (causal mask dropped)");
    return maxdiff < 0.05f ? 0 : 1;
}
