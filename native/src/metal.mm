// Metal GPU backend (Apple Silicon). Mirrors the perceptual-space, edge-aware
// pipeline of cpu.cpp / perceptual.py. Shaders are compiled at runtime
// (newLibraryWithSource) since the offline `metal` compiler isn't required.
//
// Flow: white (CPU, from linear) -> GPU forward+opponent + detail band ->
// sigma (CPU, strided sample of the band in shared memory) -> GPU guided filters
// + recombine/inverse. Unified memory = no host<->device copies.
//
// This first cut uses the exact guided filter (Params.subsample is ignored on
// GPU); the GPU is fast enough that subsampling isn't needed to beat the target.
// CUDA will follow the same kernel structure.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "rdn/denoise.hpp"

namespace rdn {

namespace {

static const char* kShaderSrc = R"METAL(
#include <metal_stdlib>
using namespace metal;

constant float S3 = 1.7320508075688772f;
constant float S2 = 1.4142135623730951f;
constant float S6 = 2.449489742783178f;

kernel void forward_opponent(device const float* in [[buffer(0)]],
                             device float* y  [[buffer(1)]],
                             device float* c1 [[buffer(2)]],
                             device float* c2 [[buffer(3)]],
                             constant float& white     [[buffer(4)]],
                             constant float& inv_gamma [[buffer(5)]],
                             constant int& C [[buffer(6)]],
                             uint gid [[thread_position_in_grid]]) {
    int c = C;
    float r  = pow(max(in[gid*c+0], 0.0f) / white, inv_gamma);
    float g  = pow(max(in[gid*c+1], 0.0f) / white, inv_gamma);
    float bl = pow(max(in[gid*c+2], 0.0f) / white, inv_gamma);
    y[gid]  = (r + g + bl) / S3;
    c1[gid] = (r - bl) / S2;
    c2[gid] = (r - 2.0f*g + bl) / S6;
}

kernel void boxsum_h(device const float* x [[buffer(0)]],
                     device float* out [[buffer(1)]],
                     constant int& H [[buffer(2)]],
                     constant int& W [[buffer(3)]],
                     constant int& r [[buffer(4)]],
                     uint2 gid [[thread_position_in_grid]]) {
    int j = gid.x, i = gid.y;
    if (i >= H || j >= W) return;
    int lo = max(j - r, 0), hi = min(j + r, W - 1);
    float s = 0.0f;
    for (int k = lo; k <= hi; ++k) s += x[i*W + k];
    out[i*W + j] = s;
}

kernel void boxmean_v(device const float* hsum [[buffer(0)]],
                      device float* out [[buffer(1)]],
                      constant int& H [[buffer(2)]],
                      constant int& W [[buffer(3)]],
                      constant int& r [[buffer(4)]],
                      uint2 gid [[thread_position_in_grid]]) {
    int j = gid.x, i = gid.y;
    if (i >= H || j >= W) return;
    int rlo = max(i - r, 0), rhi = min(i + r, H - 1);
    float s = 0.0f;
    for (int k = rlo; k <= rhi; ++k) s += hsum[k*W + j];
    int clo = max(j - r, 0), chi = min(j + r, W - 1);
    int cnt = (rhi - rlo + 1) * (chi - clo + 1);
    out[i*W + j] = s / (float)cnt;
}

kernel void mul_sq_cross(device const float* I [[buffer(0)]],
                         device const float* P [[buffer(1)]],
                         device float* II [[buffer(2)]],
                         device float* IP [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
    float v = I[gid];
    II[gid] = v * v;
    IP[gid] = v * P[gid];
}

kernel void ab_stats(device const float* mI [[buffer(0)]],
                     device const float* mP [[buffer(1)]],
                     device const float* cI [[buffer(2)]],
                     device const float* cIP [[buffer(3)]],
                     device float* a [[buffer(4)]],
                     device float* b [[buffer(5)]],
                     constant float& eps [[buffer(6)]],
                     uint gid [[thread_position_in_grid]]) {
    float var = cI[gid] - mI[gid]*mI[gid];
    float cov = cIP[gid] - mI[gid]*mP[gid];
    float ak = cov / (var + eps);
    a[gid] = ak;
    b[gid] = mP[gid] - ak*mI[gid];
}

kernel void apply_ab(device const float* ma [[buffer(0)]],
                     device const float* mb [[buffer(1)]],
                     device const float* I [[buffer(2)]],
                     device float* out [[buffer(3)]],
                     uint gid [[thread_position_in_grid]]) {
    out[gid] = ma[gid]*I[gid] + mb[gid];
}

kernel void sub(device const float* a [[buffer(0)]],
                device const float* b [[buffer(1)]],
                device float* out [[buffer(2)]],
                uint gid [[thread_position_in_grid]]) {
    out[gid] = a[gid] - b[gid];
}

kernel void recombine_inverse(device const float* yd  [[buffer(0)]],
                              device const float* c1d [[buffer(1)]],
                              device const float* c2d [[buffer(2)]],
                              device const float* in  [[buffer(3)]],
                              device float* out [[buffer(4)]],
                              constant float& white [[buffer(5)]],
                              constant float& gamma [[buffer(6)]],
                              constant int& C [[buffer(7)]],
                              uint gid [[thread_position_in_grid]]) {
    float Y = yd[gid], A = c1d[gid], B = c2d[gid];
    float r  = Y/S3 + A/S2 + B/S6;
    float g  = Y/S3 - 2.0f*B/S6;
    float bl = Y/S3 - A/S2 + B/S6;
    int c = C;
    out[gid*c+0] = pow(max(r,  0.0f), gamma) * white;
    out[gid*c+1] = pow(max(g,  0.0f), gamma) * white;
    out[gid*c+2] = pow(max(bl, 0.0f), gamma) * white;
    for (int e = 3; e < c; ++e) out[gid*c+e] = in[gid*c+e];  // passthrough extras
}
)METAL";

struct Ctx {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;
    id<MTLComputePipelineState> forward_opponent = nil;
    id<MTLComputePipelineState> boxsum_h = nil;
    id<MTLComputePipelineState> boxmean_v = nil;
    id<MTLComputePipelineState> mul_sq_cross = nil;
    id<MTLComputePipelineState> ab_stats = nil;
    id<MTLComputePipelineState> apply_ab = nil;
    id<MTLComputePipelineState> sub = nil;
    id<MTLComputePipelineState> recombine_inverse = nil;
    bool ok = false;

    // Reusable buffer pool (reallocated only when the image size changes), so
    // steady-state calls do no per-frame allocation.
    size_t poolN = 0;
    int poolC = 0;
    id<MTLBuffer> bIn, bY, bC1, bC2, bYd, bC1d, bC2d, bOut;
    id<MTLBuffer> tHS, tA, tB, tII, tIP, tmI, tmP, tcI, tcIP, tma, tmb, tband;
};

void ensure_pool(Ctx& c, size_t N, int C) {
    if (c.poolN == N && c.poolC == C) return;
    auto buf = [&](size_t nfloat) {
        return [c.device newBufferWithLength:nfloat * sizeof(float)
                                    options:MTLResourceStorageModeShared];
    };
    c.bIn = buf(N * C);
    c.bOut = buf(N * C);
    c.bY = buf(N); c.bC1 = buf(N); c.bC2 = buf(N);
    c.bYd = buf(N); c.bC1d = buf(N); c.bC2d = buf(N);
    c.tHS = buf(N); c.tA = buf(N); c.tB = buf(N);
    c.tII = buf(N); c.tIP = buf(N);
    c.tmI = buf(N); c.tmP = buf(N); c.tcI = buf(N); c.tcIP = buf(N);
    c.tma = buf(N); c.tmb = buf(N); c.tband = buf(N);
    c.poolN = N;
    c.poolC = C;
}

id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name) {
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) throw std::runtime_error(std::string("metal: missing kernel ") + name);
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) throw std::runtime_error(std::string("metal: pipeline ") + name + " failed");
    return pso;
}

Ctx& ctx() {
    static Ctx c;
    static bool tried = false;
    if (tried) return c;
    tried = true;
    @autoreleasepool {
        c.device = MTLCreateSystemDefaultDevice();
        if (!c.device) return c;
        c.queue = [c.device newCommandQueue];
        NSError* err = nil;
        c.lib = [c.device newLibraryWithSource:[NSString stringWithUTF8String:kShaderSrc]
                                       options:nil
                                         error:&err];
        if (!c.lib) return c;
        try {
            c.forward_opponent = make_pso(c.device, c.lib, "forward_opponent");
            c.boxsum_h = make_pso(c.device, c.lib, "boxsum_h");
            c.boxmean_v = make_pso(c.device, c.lib, "boxmean_v");
            c.mul_sq_cross = make_pso(c.device, c.lib, "mul_sq_cross");
            c.ab_stats = make_pso(c.device, c.lib, "ab_stats");
            c.apply_ab = make_pso(c.device, c.lib, "apply_ab");
            c.sub = make_pso(c.device, c.lib, "sub");
            c.recombine_inverse = make_pso(c.device, c.lib, "recombine_inverse");
        } catch (...) {
            return c;
        }
        c.ok = true;
    }
    return c;
}

}  // namespace

bool metal_available() { return ctx().ok; }

void denoise_metal(const float* in, float* out, int H, int W, int C, const Params& p) {
    Ctx& c = ctx();
    if (!c.ok) throw std::runtime_error("metal: device/pipeline unavailable");
    if (C < 3) {  // grayscale path not ported; CPU is exact and cheap here
        denoise_cpu(in, out, H, W, C, p);
        return;
    }

    const size_t N = (size_t)H * W;
    const float gamma = p.gamma;
    const float inv_gamma = 1.0f / gamma;

    // --- white on CPU from the linear input (strided ~64k sample) ---
    float white = p.white;
    if (!(white > 0.0f)) {
        int step = (int)std::lround(std::sqrt((double)N / 65536.0));
        if (step < 1) step = 1;
        std::vector<float> lm;
        for (int i = 0; i < H; i += step)
            for (int j = 0; j < W; j += step) {
                size_t k = (size_t)i * W + j;
                lm.push_back((in[k * C + 0] + in[k * C + 1] + in[k * C + 2]) / 3.0f);
            }
        size_t lo = (size_t)std::floor(0.995 * (lm.size() - 1));
        std::nth_element(lm.begin(), lm.begin() + lo, lm.end());
        white = lm[lo] + 1e-8f;
    }

    ensure_pool(c, N, C);
    id<MTLBuffer> bIn = c.bIn, bY = c.bY, bC1 = c.bC1, bC2 = c.bC2;
    id<MTLBuffer> bYd = c.bYd, bC1d = c.bC1d, bC2d = c.bC2d, bOut = c.bOut;
    id<MTLBuffer> tHS = c.tHS, tA = c.tA, tB = c.tB, tII = c.tII, tIP = c.tIP;
    id<MTLBuffer> tmI = c.tmI, tmP = c.tmP, tcI = c.tcI, tcIP = c.tcIP;
    id<MTLBuffer> tma = c.tma, tmb = c.tmb, tband = c.tband;

    @autoreleasepool {
        std::memcpy([bIn contents], in, N * C * sizeof(float));

        const MTLSize tg1 = MTLSizeMake(256, 1, 1);
        const MTLSize grid1 = MTLSizeMake(N, 1, 1);
        const MTLSize tg2 = MTLSizeMake(16, 16, 1);
        const MTLSize grid2 = MTLSizeMake(W, H, 1);

        // helper: one encoder per dispatch (encoders in a command buffer run in
        // order -> correct data dependencies without manual barriers).
        auto disp1 = [&](id<MTLCommandBuffer> cb, id<MTLComputePipelineState> pso,
                         NSArray* bufs, NSArray* offs,
                         std::vector<std::pair<const void*, size_t>> consts) {
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pso];
            for (NSUInteger i = 0; i < bufs.count; ++i)
                [e setBuffer:bufs[i] offset:0 atIndex:i];
            NSUInteger idx = bufs.count;
            for (auto& cst : consts) [e setBytes:cst.first length:cst.second atIndex:idx++];
            [e dispatchThreads:grid1 threadsPerThreadgroup:tg1];
            [e endEncoding];
        };
        auto disp2 = [&](id<MTLCommandBuffer> cb, id<MTLComputePipelineState> pso,
                         id<MTLBuffer> a, id<MTLBuffer> b, int r) {
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pso];
            [e setBuffer:a offset:0 atIndex:0];
            [e setBuffer:b offset:0 atIndex:1];
            [e setBytes:&H length:sizeof(int) atIndex:2];
            [e setBytes:&W length:sizeof(int) atIndex:3];
            [e setBytes:&r length:sizeof(int) atIndex:4];
            [e dispatchThreads:grid2 threadsPerThreadgroup:tg2];
            [e endEncoding];
        };
        // box mean = boxsum_h then boxmean_v (via tHS scratch)
        auto box_mean = [&](id<MTLCommandBuffer> cb, id<MTLBuffer> src, id<MTLBuffer> dst, int r) {
            disp2(cb, c.boxsum_h, src, tHS, r);
            disp2(cb, c.boxmean_v, tHS, dst, r);
        };
        auto guided = [&](id<MTLCommandBuffer> cb, id<MTLBuffer> I, id<MTLBuffer> P,
                          id<MTLBuffer> dst, int r, float eps) {
            disp1(cb, c.mul_sq_cross, @[ I, P, tII, tIP ], nil, {});
            box_mean(cb, I, tmI, r);
            box_mean(cb, P, tmP, r);
            box_mean(cb, tII, tcI, r);
            box_mean(cb, tIP, tcIP, r);
            disp1(cb, c.ab_stats, @[ tmI, tmP, tcI, tcIP, tA, tB ], nil,
                  {{&eps, sizeof(float)}});
            box_mean(cb, tA, tma, r);
            box_mean(cb, tB, tmb, r);
            disp1(cb, c.apply_ab, @[ tma, tmb, I, dst ], nil, {});
        };

        // CB1: forward+opponent, then detail band of luma (y - box(y,1))
        id<MTLCommandBuffer> cb1 = [c.queue commandBuffer];
        disp1(cb1, c.forward_opponent, @[ bIn, bY, bC1, bC2 ], nil,
              {{&white, sizeof(float)}, {&inv_gamma, sizeof(float)}, {&C, sizeof(int)}});
        box_mean(cb1, bY, tmI, 1);                 // reuse tmI as smooth(y)
        disp1(cb1, c.sub, @[ bY, tmI, tband ], nil, {});
        [cb1 commit];
        [cb1 waitUntilCompleted];

        // sigma = 1.4826 * MAD of the band over a strided sample (shared memory)
        const float* band = (const float*)[tband contents];
        int step = (int)std::lround(std::sqrt((double)N / 65536.0));
        if (step < 1) step = 1;
        std::vector<float> samp;
        for (int i = 0; i < H; i += step)
            for (int j = 0; j < W; j += step) samp.push_back(band[(size_t)i * W + j]);
        auto med = [](std::vector<float>& v) {
            size_t m = v.size() / 2;
            std::nth_element(v.begin(), v.begin() + m, v.end());
            return (double)v[m];
        };
        double m0 = med(samp);
        for (auto& v : samp) v = (float)std::fabs((double)v - m0);
        double sig = 1.4826 * med(samp) + 1e-12;
        float lum_eps = (float)std::pow(std::max(p.luminance, 0.0f) / 50.0 * sig, 2.0) + 1e-12f;
        float col_eps = (float)std::pow(std::max(p.color, 0.0f) / 50.0 * 3.0 * sig, 2.0) + 1e-12f;

        // CB2: guided luma (self) + luma-guided chroma, then recombine+inverse
        id<MTLCommandBuffer> cb2 = [c.queue commandBuffer];
        guided(cb2, bY, bY, bYd, p.lum_radius, lum_eps);
        guided(cb2, bYd, bC1, bC1d, p.color_radius, col_eps);
        guided(cb2, bYd, bC2, bC2d, p.color_radius, col_eps);
        disp1(cb2, c.recombine_inverse, @[ bYd, bC1d, bC2d, bIn, bOut ], nil,
              {{&white, sizeof(float)}, {&gamma, sizeof(float)}, {&C, sizeof(int)}});
        [cb2 commit];
        [cb2 waitUntilCompleted];

        std::memcpy(out, [bOut contents], N * C * sizeof(float));
    }
}

}  // namespace rdn
