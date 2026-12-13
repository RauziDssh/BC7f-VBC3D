#include "CommonBench.h"

#include <cuda_runtime.h>
#include <nanovdb/NanoVDB.h>
#include <nanovdb/math/SampleFromVoxels.h>
#include <nanovdb/tools/cuda/PointsToGrid.cuh>

#include <cstdio>
#include <cmath>
#include <algorithm>
#include <sstream>
#include <iomanip>
#include <stdexcept>

namespace extbench {

#define NVDB_CUDA_CHECK(call) do { \
    cudaError_t _err = (call); \
    if (_err != cudaSuccess) { \
        std::ostringstream oss; \
        oss << "CUDA error " << cudaGetErrorString(_err) << " at " << __FILE__ << ":" << __LINE__; \
        throw std::runtime_error(oss.str()); \
    } \
} while (0)

namespace {

struct CameraBasisNvdb {
    float3 pos, right, up, forward;
    float tanHalfFovY;
    float aspectRatio;
};

CameraBasisNvdb BuildCamNvdb(const BenchConfig& cfg) {
    CameraBasisNvdb cb{};
    float cp = std::cos(cfg.camPitch);
    float sp = std::sin(cfg.camPitch);
    float cy = std::cos(cfg.camYaw);
    float sy = std::sin(cfg.camYaw);

    cb.pos = make_float3(cfg.camDistance * cp * sy,
                         cfg.camDistance * sp,
                         cfg.camDistance * cp * cy);

    float fx = -cb.pos.x, fy = -cb.pos.y, fz = -cb.pos.z;
    float fl = std::sqrt(fx * fx + fy * fy + fz * fz);
    cb.forward = make_float3(fx / fl, fy / fl, fz / fl);

    float rx = -cb.forward.z, ry = 0.0f, rz = cb.forward.x;
    float rl = std::sqrt(rx * rx + ry * ry + rz * rz);
    cb.right = make_float3(rx / rl, ry / rl, rz / rl);

    cb.up = make_float3(
        cb.right.y * cb.forward.z - cb.right.z * cb.forward.y,
        cb.right.z * cb.forward.x - cb.right.x * cb.forward.z,
        cb.right.x * cb.forward.y - cb.right.y * cb.forward.x);

    constexpr float kDegToRad = 3.14159265358979323846f / 180.0f;
    cb.tanHalfFovY = std::tan(cfg.camFovYDeg * 0.5f * kDegToRad);
    cb.aspectRatio = static_cast<float>(cfg.renderWidth) / static_cast<float>(cfg.renderHeight);
    return cb;
}

__device__ __forceinline__ float clamp01_nv(float x) {
    return fminf(fmaxf(x, 0.0f), 1.0f);
}

__device__ __forceinline__ bool IntersectAABBNvdb(
    float3 ro, float3 rd, float3 bmin, float3 bmax, float& tEnter, float& tExit)
{
    float3 safeDir = make_float3(
        fabsf(rd.x) > 1e-7f ? rd.x : (rd.x >= 0.0f ? 1e-7f : -1e-7f),
        fabsf(rd.y) > 1e-7f ? rd.y : (rd.y >= 0.0f ? 1e-7f : -1e-7f),
        fabsf(rd.z) > 1e-7f ? rd.z : (rd.z >= 0.0f ? 1e-7f : -1e-7f));
    float3 inv = make_float3(1.0f / safeDir.x, 1.0f / safeDir.y, 1.0f / safeDir.z);
    float3 t0 = make_float3((bmin.x - ro.x) * inv.x, (bmin.y - ro.y) * inv.y, (bmin.z - ro.z) * inv.z);
    float3 t1 = make_float3((bmax.x - ro.x) * inv.x, (bmax.y - ro.y) * inv.y, (bmax.z - ro.z) * inv.z);
    float3 tMin = make_float3(fminf(t0.x, t1.x), fminf(t0.y, t1.y), fminf(t0.z, t1.z));
    float3 tMax = make_float3(fmaxf(t0.x, t1.x), fmaxf(t0.y, t1.y), fmaxf(t0.z, t1.z));

    tEnter = fmaxf(fmaxf(tMin.x, tMin.y), fmaxf(tMin.z, 0.0f));
    tExit  = fminf(fminf(tMax.x, tMax.y), tMax.z);
    return tExit > tEnter;
}

// Fast GPU compaction of active voxels (alpha > 0) using warp-aggregated atomics
__global__ void ExtractActiveCoordsKernel(
    const uint8_t* rgba8,
    uint32_t W, uint32_t H, uint32_t D,
    nanovdb::Coord* outCoords,
    uint32_t* outCount)
{
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t z = blockIdx.z * blockDim.z + threadIdx.z;
    bool active = false;
    if (x < W && y < H && z < D) {
        uint64_t idx = (static_cast<uint64_t>(z) * H + y) * W + x;
        active = (rgba8[idx * 4 + 3] > 0);
    }

    uint32_t mask = __ballot_sync(0xFFFFFFFFu, active);
    if (mask == 0u) return;

    uint32_t lane = threadIdx.x & 31u;
    uint32_t count = __popc(mask);
    uint32_t prefix = __popc(mask & ((1u << lane) - 1u));
    uint32_t base = 0;
    if (lane == 0) {
        base = atomicAdd(outCount, count);
    }
    base = __shfl_sync(0xFFFFFFFFu, base, 0);
    if (active) {
        outCoords[base + prefix] = nanovdb::Coord(static_cast<int32_t>(x), static_cast<int32_t>(y), static_cast<int32_t>(z));
    }
}

// Populate NanoLeaf<Rgba8> directly on GPU from dense RGBA8 buffer
__global__ void PopulateRgba8LeafsKernel(
    nanovdb::NanoGrid<nanovdb::math::Rgba8>* grid,
    const uint8_t* rgba8,
    uint32_t W, uint32_t H, uint32_t D)
{
    uint32_t leafIdx = blockIdx.x;
    uint32_t leafCount = grid->tree().nodeCount(0);
    if (leafIdx >= leafCount) return;

    auto& leaf = grid->tree().getFirstLeaf()[leafIdx];
    auto* data = leaf.data();
    for (uint32_t n = threadIdx.x; n < 512u; n += blockDim.x) {
        nanovdb::Coord c = leaf.offsetToGlobalCoord(n);
        if (c.x() >= 0 && c.y() >= 0 && c.z() >= 0 &&
            static_cast<uint32_t>(c.x()) < W && static_cast<uint32_t>(c.y()) < H && static_cast<uint32_t>(c.z()) < D)
        {
            uint64_t idx = (static_cast<uint64_t>(c.z()) * H + c.y()) * W + c.x();
            uint8_t a = rgba8[idx * 4 + 3];
            if (a > 0) {
                data->mValues[n] = nanovdb::math::Rgba8(
                    rgba8[idx * 4 + 0], rgba8[idx * 4 + 1], rgba8[idx * 4 + 2], a);
            } else {
                data->mValues[n] = nanovdb::math::Rgba8(uint8_t(0), uint8_t(0), uint8_t(0), uint8_t(0));
            }
        } else {
            data->mValues[n] = nanovdb::math::Rgba8(uint8_t(0), uint8_t(0), uint8_t(0), uint8_t(0));
        }
    }
}

// Populate NanoLeaf<float> directly on GPU from dense density plane
__global__ void PopulateFloatLeafsKernel(
    nanovdb::NanoGrid<float>* grid,
    const float* density,
    uint32_t W, uint32_t H, uint32_t D)
{
    uint32_t leafIdx = blockIdx.x;
    uint32_t leafCount = grid->tree().nodeCount(0);
    if (leafIdx >= leafCount) return;

    auto& leaf = grid->tree().getFirstLeaf()[leafIdx];
    auto* data = leaf.data();
    for (uint32_t n = threadIdx.x; n < 512u; n += blockDim.x) {
        nanovdb::Coord c = leaf.offsetToGlobalCoord(n);
        float v = 0.0f;
        if (c.x() >= 0 && c.y() >= 0 && c.z() >= 0 &&
            static_cast<uint32_t>(c.x()) < W && static_cast<uint32_t>(c.y()) < H && static_cast<uint32_t>(c.z()) < D)
        {
            uint64_t idx = (static_cast<uint64_t>(c.z()) * H + c.y()) * W + c.x();
            v = density[idx];
        }
        data->mValues[n] = v;
    }
}

// Populate NanoLeaf<Fp4 / Fp8 / Fp16> with per-leaf min/max quantization natively on GPU!
template<typename FpBuildT>
__global__ void PopulateQuantizedLeafsKernel(
    nanovdb::NanoGrid<FpBuildT>* grid,
    const float* density,
    uint32_t W, uint32_t H, uint32_t D)
{
    uint32_t leafIdx = blockIdx.x;
    uint32_t leafCount = grid->tree().nodeCount(0);
    if (leafIdx >= leafCount) return;

    __shared__ float s_vals[512];
    __shared__ float s_min[256];
    __shared__ float s_max[256];

    auto& leaf = grid->tree().getFirstLeaf()[leafIdx];
    auto* data = leaf.data();

    uint32_t tid = threadIdx.x; // 256 threads per block (2 voxels/thread)
    float localMin = 1e30f;
    float localMax = -1e30f;

    for (uint32_t pass = 0; pass < 2; ++pass) {
        uint32_t n = tid + pass * 256u;
        nanovdb::Coord c = leaf.offsetToGlobalCoord(n);
        float v = 0.0f;
        if (c.x() >= 0 && c.y() >= 0 && c.z() >= 0 &&
            static_cast<uint32_t>(c.x()) < W && static_cast<uint32_t>(c.y()) < H && static_cast<uint32_t>(c.z()) < D)
        {
            uint64_t idx = (static_cast<uint64_t>(c.z()) * H + c.y()) * W + c.x();
            v = density[idx];
        }
        s_vals[n] = v;
        localMin = fminf(localMin, v);
        localMax = fmaxf(localMax, v);
    }

    s_min[tid] = localMin;
    s_max[tid] = localMax;
    __syncthreads();
    for (uint32_t s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_min[tid] = fminf(s_min[tid], s_min[tid + s]);
            s_max[tid] = fmaxf(s_max[tid], s_max[tid + s]);
        }
        __syncthreads();
    }

    float minV = s_min[0];
    float maxV = s_max[0];
    constexpr uint8_t kBits = nanovdb::LeafData<FpBuildT, nanovdb::Coord, nanovdb::Mask, 3>::bitWidth();
    constexpr uint32_t kMaxCode = (1u << kBits) - 1u;

    if (tid == 0) {
        data->init(minV, maxV, kBits);
    }
    __syncthreads();

    float invRange = (maxV > minV) ? (static_cast<float>(kMaxCode) / (maxV - minV)) : 0.0f;
    if constexpr (std::is_same_v<FpBuildT, nanovdb::Fp4>) {
        // 256 threads, each thread packs 1 byte = 2 nibbles (2*tid and 2*tid+1)
        uint32_t i0 = tid * 2u;
        uint32_t i1 = i0 + 1u;
        uint8_t c0 = static_cast<uint8_t>(fminf(fmaxf(floorf((s_vals[i0] - minV) * invRange + 0.5f), 0.0f), 15.0f));
        uint8_t c1 = static_cast<uint8_t>(fminf(fmaxf(floorf((s_vals[i1] - minV) * invRange + 0.5f), 0.0f), 15.0f));
        data->mCode[tid] = static_cast<uint8_t>(c0 | (c1 << 4));
    } else if constexpr (std::is_same_v<FpBuildT, nanovdb::Fp8>) {
        for (uint32_t pass = 0; pass < 2; ++pass) {
            uint32_t n = tid + pass * 256u;
            uint8_t q = static_cast<uint8_t>(fminf(fmaxf(floorf((s_vals[n] - minV) * invRange + 0.5f), 0.0f), 255.0f));
            data->mCode[n] = q;
        }
    } else if constexpr (std::is_same_v<FpBuildT, nanovdb::Fp16>) {
        for (uint32_t pass = 0; pass < 2; ++pass) {
            uint32_t n = tid + pass * 256u;
            uint16_t q = static_cast<uint16_t>(fminf(fmaxf(floorf((s_vals[n] - minV) * invRange + 0.5f), 0.0f), 65535.0f));
            data->mCode[n] = q;
        }
    }
}

// SW Decode: expand NanoGrid<Rgba8> -> dense RGBA8 buffer
__global__ void DecodeNanoVdbRgba8Kernel(
    const nanovdb::NanoGrid<nanovdb::math::Rgba8>* grid,
    uint8_t* outRgba8,
    uint32_t W, uint32_t H, uint32_t D)
{
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x >= W || y >= H || z >= D) return;

    auto acc = grid->getAccessor();
    auto v = acc.getValue(nanovdb::Coord(x, y, z));
    uint64_t idx = (static_cast<uint64_t>(z) * H + y) * W + x;
    outRgba8[idx * 4 + 0] = v.r();
    outRgba8[idx * 4 + 1] = v.g();
    outRgba8[idx * 4 + 2] = v.b();
    outRgba8[idx * 4 + 3] = v.a();
}

// SW Decode: expand NanoGrid<Fp4/Fp8/Fp16/float> -> dense float density buffer
template<typename BuildT>
__global__ void DecodeNanoVdbDensityKernel(
    const nanovdb::NanoGrid<BuildT>* grid,
    float* outDensity,
    uint32_t W, uint32_t H, uint32_t D)
{
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x >= W || y >= H || z >= D) return;

    auto acc = grid->getAccessor();
    float v = acc.getValue(nanovdb::Coord(x, y, z));
    uint64_t idx = (static_cast<uint64_t>(z) * H + y) * W + x;
    outDensity[idx] = v;
}

// Helper: sample RGBA8 trilinearly from NanoGrid<Rgba8>
template<typename AccT>
__device__ __forceinline__ float4 SampleNanoVdbRgba8Trilinear(
    AccT& acc, float px, float py, float pz, uint32_t W, uint32_t H, uint32_t D)
{
    float cx = fminf(fmaxf(px, 0.0f), static_cast<float>(W - 1));
    float cy = fminf(fmaxf(py, 0.0f), static_cast<float>(H - 1));
    float cz = fminf(fmaxf(pz, 0.0f), static_cast<float>(D - 1));
    int i0 = static_cast<int>(floorf(cx));
    int j0 = static_cast<int>(floorf(cy));
    int k0 = static_cast<int>(floorf(cz));
    int i1 = min(i0 + 1, static_cast<int>(W - 1));
    int j1 = min(j0 + 1, static_cast<int>(H - 1));
    int k1 = min(k0 + 1, static_cast<int>(D - 1));
    float fx = cx - i0, fy = cy - j0, fz = cz - k0;

    auto loadF4 = [&](int x, int y, int z) -> float4 {
        auto q = acc.getValue(nanovdb::Coord(x, y, z));
        constexpr float inv255 = 1.0f / 255.0f;
        return make_float4(q.r() * inv255, q.g() * inv255, q.b() * inv255, q.a() * inv255);
    };
    auto lerp4 = [](float4 a, float4 b, float t) -> float4 {
        return make_float4(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t,
                           a.z + (b.z - a.z) * t, a.w + (b.w - a.w) * t);
    };

    float4 c00 = lerp4(loadF4(i0, j0, k0), loadF4(i1, j0, k0), fx);
    float4 c10 = lerp4(loadF4(i0, j1, k0), loadF4(i1, j1, k0), fx);
    float4 c01 = lerp4(loadF4(i0, j0, k1), loadF4(i1, j0, k1), fx);
    float4 c11 = lerp4(loadF4(i0, j1, k1), loadF4(i1, j1, k1), fx);
    return lerp4(lerp4(c00, c10, fy), lerp4(c01, c11, fy), fz);
}

// Direct GPU Raymarch on NanoGrid<Rgba8> (identical integration loop to VolumeRaymarch.hlsl!)
__global__ void RaymarchNanoVdbRgba8DirectKernel(
    const nanovdb::NanoGrid<nanovdb::math::Rgba8>* grid,
    float* outImage,
    uint32_t W, uint32_t H, uint32_t D,
    uint32_t rw, uint32_t rh,
    uint32_t maxSteps, float stepLength, float densityScale, float earlyTerm,
    float3 bgColor, CameraBasisNvdb cam)
{
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= rw || y >= rh) return;

    float ndcX = ((x + 0.5f) / rw) * 2.0f - 1.0f;
    float ndcY = -(((y + 0.5f) / rh) * 2.0f - 1.0f);

    float3 rd = make_float3(
        cam.forward.x + cam.right.x * (ndcX * cam.aspectRatio * cam.tanHalfFovY) + cam.up.x * (ndcY * cam.tanHalfFovY),
        cam.forward.y + cam.right.y * (ndcX * cam.aspectRatio * cam.tanHalfFovY) + cam.up.y * (ndcY * cam.tanHalfFovY),
        cam.forward.z + cam.right.z * (ndcX * cam.aspectRatio * cam.tanHalfFovY) + cam.up.z * (ndcY * cam.tanHalfFovY));
    float rl = rsqrtf(rd.x * rd.x + rd.y * rd.y + rd.z * rd.z);
    rd.x *= rl; rd.y *= rl; rd.z *= rl;

    float rayT = 0.0f, rayExit = 0.0f;
    const float3 boxMin = make_float3(-0.5f, -0.5f, -0.5f);
    const float3 boxMax = make_float3( 0.5f,  0.5f,  0.5f);

    uint64_t pixIdx = (static_cast<uint64_t>(y) * rw + x) * 4;
    if (!IntersectAABBNvdb(cam.pos, rd, boxMin, boxMax, rayT, rayExit)) {
        outImage[pixIdx + 0] = bgColor.x;
        outImage[pixIdx + 1] = bgColor.y;
        outImage[pixIdx + 2] = bgColor.z;
        outImage[pixIdx + 3] = 1.0f;
        return;
    }

    auto acc = grid->getAccessor();
    float3 color = make_float3(0.0f, 0.0f, 0.0f);
    float T = 1.0f;
    for (uint32_t i = 0; i < maxSteps && rayT < rayExit; ++i) {
        float ds = fminf(stepLength, rayExit - rayT);
        float tMid = rayT + 0.5f * ds;
        float ux = clamp01_nv(cam.pos.x + rd.x * tMid + 0.5f);
        float uy = clamp01_nv(cam.pos.y + rd.y * tMid + 0.5f);
        float uz = clamp01_nv(cam.pos.z + rd.z * tMid + 0.5f);

        float px = ux * static_cast<float>(W) - 0.5f;
        float py = uy * static_cast<float>(H) - 0.5f;
        float pz = uz * static_cast<float>(D) - 0.5f;

        float4 v = SampleNanoVdbRgba8Trilinear(acc, px, py, pz, W, H, D);
        float opacity = 1.0f - __expf(-v.w * densityScale * ds);
        color.x += T * opacity * v.x;
        color.y += T * opacity * v.y;
        color.z += T * opacity * v.z;
        T *= (1.0f - opacity);
        if (T < earlyTerm) break;
        rayT += ds;
    }

    outImage[pixIdx + 0] = color.x + T * bgColor.x;
    outImage[pixIdx + 1] = color.y + T * bgColor.y;
    outImage[pixIdx + 2] = color.z + T * bgColor.z;
    outImage[pixIdx + 3] = 1.0f;
}

// Direct GPU Raymarch on scalar NanoGrid<Fp4/Fp8/Fp16/float> using official SampleFromVoxels<Acc, 1>
template<typename BuildT>
__global__ void RaymarchNanoVdbDensityDirectKernel(
    const nanovdb::NanoGrid<BuildT>* grid,
    float* outImage,
    uint32_t W, uint32_t H, uint32_t D,
    uint32_t rw, uint32_t rh,
    uint32_t maxSteps, float stepLength, float densityScale, float earlyTerm,
    float3 bgColor, CameraBasisNvdb cam)
{
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= rw || y >= rh) return;

    float ndcX = ((x + 0.5f) / rw) * 2.0f - 1.0f;
    float ndcY = -(((y + 0.5f) / rh) * 2.0f - 1.0f);

    float3 rd = make_float3(
        cam.forward.x + cam.right.x * (ndcX * cam.aspectRatio * cam.tanHalfFovY) + cam.up.x * (ndcY * cam.tanHalfFovY),
        cam.forward.y + cam.right.y * (ndcX * cam.aspectRatio * cam.tanHalfFovY) + cam.up.y * (ndcY * cam.tanHalfFovY),
        cam.forward.z + cam.right.z * (ndcX * cam.aspectRatio * cam.tanHalfFovY) + cam.up.z * (ndcY * cam.tanHalfFovY));
    float rl = rsqrtf(rd.x * rd.x + rd.y * rd.y + rd.z * rd.z);
    rd.x *= rl; rd.y *= rl; rd.z *= rl;

    float rayT = 0.0f, rayExit = 0.0f;
    const float3 boxMin = make_float3(-0.5f, -0.5f, -0.5f);
    const float3 boxMax = make_float3( 0.5f,  0.5f,  0.5f);

    uint64_t pixIdx = (static_cast<uint64_t>(y) * rw + x) * 4;
    if (!IntersectAABBNvdb(cam.pos, rd, boxMin, boxMax, rayT, rayExit)) {
        outImage[pixIdx + 0] = bgColor.x;
        outImage[pixIdx + 1] = bgColor.y;
        outImage[pixIdx + 2] = bgColor.z;
        outImage[pixIdx + 3] = 1.0f;
        return;
    }

    auto acc = grid->getAccessor();
    nanovdb::math::SampleFromVoxels<decltype(acc), 1, false> sampler(acc);
    float3 color = make_float3(0.0f, 0.0f, 0.0f);
    float T = 1.0f;
    for (uint32_t i = 0; i < maxSteps && rayT < rayExit; ++i) {
        float ds = fminf(stepLength, rayExit - rayT);
        float tMid = rayT + 0.5f * ds;
        float ux = clamp01_nv(cam.pos.x + rd.x * tMid + 0.5f);
        float uy = clamp01_nv(cam.pos.y + rd.y * tMid + 0.5f);
        float uz = clamp01_nv(cam.pos.z + rd.z * tMid + 0.5f);

        float px = fminf(fmaxf(ux * static_cast<float>(W) - 0.5f, 0.0f), static_cast<float>(W - 1));
        float py = fminf(fmaxf(uy * static_cast<float>(H) - 0.5f, 0.0f), static_cast<float>(H - 1));
        float pz = fminf(fmaxf(uz * static_cast<float>(D) - 0.5f, 0.0f), static_cast<float>(D - 1));

        float d = sampler(nanovdb::Vec3f(px, py, pz));
        float opacity = 1.0f - __expf(-d * densityScale * ds);
        color.x += T * opacity * 0.8f;
        color.y += T * opacity * 0.8f;
        color.z += T * opacity * 0.8f;
        T *= (1.0f - opacity);
        if (T < earlyTerm) break;
        rayT += ds;
    }

    outImage[pixIdx + 0] = color.x + T * bgColor.x;
    outImage[pixIdx + 1] = color.y + T * bgColor.y;
    outImage[pixIdx + 2] = color.z + T * bgColor.z;
    outImage[pixIdx + 3] = 1.0f;
}

template<typename BuildT>
void RunDensityNanoVdbVariant(
    const std::string& modePrefix,
    const std::string& notesBase,
    const BenchConfig& cfg,
    const ReferenceData& ref,
    nanovdb::Coord* d_coords,
    uint32_t* d_count,
    float* d_decDensity,
    float* d_renderImg,
    std::vector<BenchmarkRow>& rows)
{
    const uint64_t N = static_cast<uint64_t>(cfg.width) * cfg.height * cfg.depth;
    dim3 extBlk(32, 4, 2);
    dim3 extGrd((cfg.width + 31) / 32, (cfg.height + 3) / 4, (cfg.depth + 1) / 2);

    cudaEvent_t evStart, evStop;
    NVDB_CUDA_CHECK(cudaEventCreate(&evStart));
    NVDB_CUDA_CHECK(cudaEventCreate(&evStop));

    auto buildOnce = [&]() {
        NVDB_CUDA_CHECK(cudaMemset(d_count, 0, sizeof(uint32_t)));
        ExtractActiveCoordsKernel<<<extGrd, extBlk>>>(ref.d_rgba8, cfg.width, cfg.height, cfg.depth, d_coords, d_count);
        uint32_t activeCount = 0;
        NVDB_CUDA_CHECK(cudaMemcpy(&activeCount, d_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        auto handle = nanovdb::tools::cuda::voxelsToGrid<BuildT>(d_coords, activeCount, 1.0, cudaStream_t(0));
        auto* d_grid = handle.template deviceGrid<BuildT>();
        uint32_t leafCount = 0;
        // Read leaf count from device tree
        NVDB_CUDA_CHECK(cudaMemcpy(&leafCount, &d_grid->tree().mNodeCount[0], sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (leafCount > 0) {
            if constexpr (std::is_same_v<BuildT, float>) {
                PopulateFloatLeafsKernel<<<leafCount, 256>>>(d_grid, ref.d_rgbaF32 + 3 * N, cfg.width, cfg.height, cfg.depth);
            } else {
                PopulateQuantizedLeafsKernel<BuildT><<<leafCount, 256>>>(d_grid, ref.d_rgbaF32 + 3 * N, cfg.width, cfg.height, cfg.depth);
            }
        }
        return handle;
    };

    // Warmup build (fewer iterations because GPU grid build allocates/frees scratch)
    const uint32_t buildWarmup = std::min(cfg.warmupIters, 3u);
    const uint32_t buildMeasure = std::min(cfg.measureIters, 10u);
    for (uint32_t i = 0; i < buildWarmup; ++i) {
        auto h = buildOnce();
        NVDB_CUDA_CHECK(cudaDeviceSynchronize());
    }

    uint64_t gridBytes = 0;
    double encMsSum = 0.0;
    nanovdb::GridHandle<nanovdb::cuda::Buffer<std::byte>> lastHandle;
    for (uint32_t i = 0; i < buildMeasure; ++i) {
        NVDB_CUDA_CHECK(cudaEventRecord(evStart));
        auto h = buildOnce();
        NVDB_CUDA_CHECK(cudaEventRecord(evStop));
        NVDB_CUDA_CHECK(cudaEventSynchronize(evStop));
        float ms = 0.0f;
        NVDB_CUDA_CHECK(cudaEventElapsedTime(&ms, evStart, evStop));
        encMsSum += ms;
        gridBytes = h.bufferSize();
        if (i + 1 == buildMeasure) lastHandle = std::move(h);
    }
    double encMs = encMsSum / static_cast<double>(buildMeasure);
    const auto* d_grid = lastHandle.template deviceGrid<BuildT>();

    // 1. SW Decode -> HW Tex3D
    dim3 decBlk(8, 8, 4);
    dim3 decGrd((cfg.width + 7) / 8, (cfg.height + 7) / 8, (cfg.depth + 3) / 4);
    for (uint32_t i = 0; i < cfg.warmupIters; ++i) {
        DecodeNanoVdbDensityKernel<BuildT><<<decGrd, decBlk>>>(d_grid, d_decDensity, cfg.width, cfg.height, cfg.depth);
    }
    NVDB_CUDA_CHECK(cudaDeviceSynchronize());
    NVDB_CUDA_CHECK(cudaEventRecord(evStart));
    for (uint32_t i = 0; i < cfg.measureIters; ++i) {
        DecodeNanoVdbDensityKernel<BuildT><<<decGrd, decBlk>>>(d_grid, d_decDensity, cfg.width, cfg.height, cfg.depth);
    }
    NVDB_CUDA_CHECK(cudaEventRecord(evStop));
    NVDB_CUDA_CHECK(cudaEventSynchronize(evStop));
    float decMsTotal = 0.0f;
    NVDB_CUDA_CHECK(cudaEventElapsedTime(&decMsTotal, evStart, evStop));
    double decMs = decMsTotal / static_cast<double>(cfg.measureIters);

    double swRenderMs = RenderDensityVolumeTex3D(cfg, d_decDensity, ref.d_rgba8, d_renderImg, cfg.warmupIters, cfg.measureIters);
    QualityStats qs = EvaluateDensityQuality(ref, d_decDensity, d_renderImg);

    {
        BenchmarkRow row{};
        row.category = "NanoVDB";
        row.mode = modePrefix + "_SW";
        row.channels = "Density (1ch)";
        row.decodeMethod = "SW -> HW Tex3D";
        row.notes = notesBase + " (ratio vs 8-bit 16 MiB; x4 vs FP32 64 MiB)";
        row.width = cfg.width; row.height = cfg.height; row.depth = cfg.depth;
        row.genMs = ref.genMs;
        row.encodeMs = encMs;
        row.decodeMs = decMs;
        row.renderMs = swRenderMs;
        row.codecTotalMs = encMs + decMs;
        row.gpuFrameMs = ref.genMs + encMs + decMs + swRenderMs;
        row.originalBytes = N * 1;
        row.compressedBytes = gridBytes;
        row.compressionRatio = static_cast<double>(row.originalBytes) / static_cast<double>(gridBytes);
        row.bitsPerVoxel = static_cast<double>(gridBytes) * 8.0 / static_cast<double>(N);
        row.activeVoxelRatio = ref.activeVoxelRatio;
        row.quality = qs;
        rows.push_back(row);
    }

    // 2. Direct GPU Raymarch via SampleFromVoxels<Acc, 1>
    CameraBasisNvdb cam = BuildCamNvdb(cfg);
    uint32_t maxDim = std::max({ cfg.width, cfg.height, cfg.depth, 1u });
    float stepLength = 1.0f / static_cast<float>(maxDim);
    float3 bg = make_float3(cfg.bgColor[0], cfg.bgColor[1], cfg.bgColor[2]);
    dim3 rBlk(8, 8);
    dim3 rGrd((cfg.renderWidth + 7) / 8, (cfg.renderHeight + 7) / 8);

    for (uint32_t i = 0; i < cfg.warmupIters; ++i) {
        RaymarchNanoVdbDensityDirectKernel<BuildT><<<rGrd, rBlk>>>(
            d_grid, d_renderImg, cfg.width, cfg.height, cfg.depth,
            cfg.renderWidth, cfg.renderHeight, cfg.maxSteps, stepLength,
            cfg.densityScale, cfg.earlyTermination, bg, cam);
    }
    NVDB_CUDA_CHECK(cudaDeviceSynchronize());
    NVDB_CUDA_CHECK(cudaEventRecord(evStart));
    for (uint32_t i = 0; i < cfg.measureIters; ++i) {
        RaymarchNanoVdbDensityDirectKernel<BuildT><<<rGrd, rBlk>>>(
            d_grid, d_renderImg, cfg.width, cfg.height, cfg.depth,
            cfg.renderWidth, cfg.renderHeight, cfg.maxSteps, stepLength,
            cfg.densityScale, cfg.earlyTermination, bg, cam);
    }
    NVDB_CUDA_CHECK(cudaEventRecord(evStop));
    NVDB_CUDA_CHECK(cudaEventSynchronize(evStop));
    float dirRenderTotal = 0.0f;
    NVDB_CUDA_CHECK(cudaEventElapsedTime(&dirRenderTotal, evStart, evStop));
    double dirRenderMs = dirRenderTotal / static_cast<double>(cfg.measureIters);

    {
        BenchmarkRow row{};
        row.category = "NanoVDB";
        row.mode = modePrefix + "_Direct";
        row.channels = "Density (1ch)";
        row.decodeMethod = "Direct GPU";
        row.notes = notesBase + " SampleFromVoxels<1> direct trilinear raymarch";
        row.width = cfg.width; row.height = cfg.height; row.depth = cfg.depth;
        row.genMs = ref.genMs;
        row.encodeMs = encMs;
        row.decodeMs = -1.0; // Integrated
        row.renderMs = dirRenderMs;
        row.codecTotalMs = encMs;
        row.gpuFrameMs = ref.genMs + encMs + dirRenderMs;
        row.originalBytes = N * 1;
        row.compressedBytes = gridBytes;
        row.compressionRatio = static_cast<double>(row.originalBytes) / static_cast<double>(gridBytes);
        row.bitsPerVoxel = static_cast<double>(gridBytes) * 8.0 / static_cast<double>(N);
        row.activeVoxelRatio = ref.activeVoxelRatio;
        row.quality = qs;
        rows.push_back(row);
    }

    NVDB_CUDA_CHECK(cudaEventDestroy(evStart));
    NVDB_CUDA_CHECK(cudaEventDestroy(evStop));
}

} // anonymous namespace

std::vector<BenchmarkRow> RunNanoVdbBenchmarks(const BenchConfig& cfg, const ReferenceData& ref) {
    std::vector<BenchmarkRow> rows;
    const uint64_t N = static_cast<uint64_t>(cfg.width) * cfg.height * cfg.depth;
    const uint64_t imgFloats = static_cast<uint64_t>(cfg.renderWidth) * cfg.renderHeight * 4;

    nanovdb::Coord* d_coords = nullptr;
    uint32_t* d_count = nullptr;
    uint8_t* d_decRgba8 = nullptr;
    float* d_decDensity = nullptr;
    float* d_renderImg = nullptr;
    NVDB_CUDA_CHECK(cudaMalloc(&d_coords, N * sizeof(nanovdb::Coord)));
    NVDB_CUDA_CHECK(cudaMalloc(&d_count, sizeof(uint32_t)));
    NVDB_CUDA_CHECK(cudaMalloc(&d_decRgba8, N * 4));
    NVDB_CUDA_CHECK(cudaMalloc(&d_decDensity, N * sizeof(float)));
    NVDB_CUDA_CHECK(cudaMalloc(&d_renderImg, imgFloats * sizeof(float)));

    cudaEvent_t evStart, evStop;
    NVDB_CUDA_CHECK(cudaEventCreate(&evStart));
    NVDB_CUDA_CHECK(cudaEventCreate(&evStop));

    // -----------------------------------------------------------------------
    // 1. NanoVDB Rgba8 (4-Channel Sparse Grid, GPU build + SW & Direct)
    // -----------------------------------------------------------------------
    {
        using BuildT = nanovdb::math::Rgba8;
        dim3 extBlk(32, 4, 2);
        dim3 extGrd((cfg.width + 31) / 32, (cfg.height + 3) / 4, (cfg.depth + 1) / 2);

        auto buildOnce = [&]() {
            NVDB_CUDA_CHECK(cudaMemset(d_count, 0, sizeof(uint32_t)));
            ExtractActiveCoordsKernel<<<extGrd, extBlk>>>(ref.d_rgba8, cfg.width, cfg.height, cfg.depth, d_coords, d_count);
            uint32_t activeCount = 0;
            NVDB_CUDA_CHECK(cudaMemcpy(&activeCount, d_count, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            auto handle = nanovdb::tools::cuda::voxelsToGrid<BuildT>(d_coords, activeCount, 1.0, cudaStream_t(0));
            auto* d_grid = handle.template deviceGrid<BuildT>();
            uint32_t leafCount = 0;
            NVDB_CUDA_CHECK(cudaMemcpy(&leafCount, &d_grid->tree().mNodeCount[0], sizeof(uint32_t), cudaMemcpyDeviceToHost));
            if (leafCount > 0) {
                PopulateRgba8LeafsKernel<<<leafCount, 256>>>(d_grid, ref.d_rgba8, cfg.width, cfg.height, cfg.depth);
            }
            return handle;
        };

        const uint32_t buildWarmup = std::min(cfg.warmupIters, 3u);
        const uint32_t buildMeasure = std::min(cfg.measureIters, 10u);
        for (uint32_t i = 0; i < buildWarmup; ++i) {
            auto h = buildOnce();
            NVDB_CUDA_CHECK(cudaDeviceSynchronize());
        }

        uint64_t gridBytes = 0;
        double encMsSum = 0.0;
        nanovdb::GridHandle<nanovdb::cuda::Buffer<std::byte>> lastHandle;
        for (uint32_t i = 0; i < buildMeasure; ++i) {
            NVDB_CUDA_CHECK(cudaEventRecord(evStart));
            auto h = buildOnce();
            NVDB_CUDA_CHECK(cudaEventRecord(evStop));
            NVDB_CUDA_CHECK(cudaEventSynchronize(evStop));
            float ms = 0.0f;
            NVDB_CUDA_CHECK(cudaEventElapsedTime(&ms, evStart, evStop));
            encMsSum += ms;
            gridBytes = h.bufferSize();
            if (i + 1 == buildMeasure) lastHandle = std::move(h);
        }
        double encMs = encMsSum / static_cast<double>(buildMeasure);
        const auto* d_grid = lastHandle.template deviceGrid<BuildT>();

        // SW Decode -> HW Tex3D
        dim3 decBlk(8, 8, 4);
        dim3 decGrd((cfg.width + 7) / 8, (cfg.height + 7) / 8, (cfg.depth + 3) / 4);
        for (uint32_t i = 0; i < cfg.warmupIters; ++i) {
            DecodeNanoVdbRgba8Kernel<<<decGrd, decBlk>>>(d_grid, d_decRgba8, cfg.width, cfg.height, cfg.depth);
        }
        NVDB_CUDA_CHECK(cudaDeviceSynchronize());
        NVDB_CUDA_CHECK(cudaEventRecord(evStart));
        for (uint32_t i = 0; i < cfg.measureIters; ++i) {
            DecodeNanoVdbRgba8Kernel<<<decGrd, decBlk>>>(d_grid, d_decRgba8, cfg.width, cfg.height, cfg.depth);
        }
        NVDB_CUDA_CHECK(cudaEventRecord(evStop));
        NVDB_CUDA_CHECK(cudaEventSynchronize(evStop));
        float decMsTotal = 0.0f;
        NVDB_CUDA_CHECK(cudaEventElapsedTime(&decMsTotal, evStart, evStop));
        double decMs = decMsTotal / static_cast<double>(cfg.measureIters);

        double swRenderMs = RenderRgba8VolumeTex3D(cfg, d_decRgba8, d_renderImg, cfg.warmupIters, cfg.measureIters);
        QualityStats swQs = EvaluateRgba8Quality(ref, d_decRgba8, d_renderImg);

        {
            BenchmarkRow row{};
            row.category = "NanoVDB";
            row.mode = "NanoVDB_Rgba8_SW";
            row.channels = "RGBA (4ch)";
            row.decodeMethod = "SW -> HW Tex3D";
            row.notes = "Sparse RGBA8 (alpha>0 active); lossless on visible smoke";
            row.width = cfg.width; row.height = cfg.height; row.depth = cfg.depth;
            row.genMs = ref.genMs;
            row.encodeMs = encMs;
            row.decodeMs = decMs;
            row.renderMs = swRenderMs;
            row.codecTotalMs = encMs + decMs;
            row.gpuFrameMs = ref.genMs + encMs + decMs + swRenderMs;
            row.originalBytes = N * 4;
            row.compressedBytes = gridBytes;
            row.compressionRatio = static_cast<double>(row.originalBytes) / static_cast<double>(gridBytes);
            row.bitsPerVoxel = static_cast<double>(gridBytes) * 8.0 / static_cast<double>(N);
            row.activeVoxelRatio = ref.activeVoxelRatio;
            row.quality = swQs;
            rows.push_back(row);
        }

        // Direct GPU Raymarch on NanoGrid<Rgba8>
        CameraBasisNvdb cam = BuildCamNvdb(cfg);
        uint32_t maxDim = std::max({ cfg.width, cfg.height, cfg.depth, 1u });
        float stepLength = 1.0f / static_cast<float>(maxDim);
        float3 bg = make_float3(cfg.bgColor[0], cfg.bgColor[1], cfg.bgColor[2]);
        dim3 rBlk(8, 8);
        dim3 rGrd((cfg.renderWidth + 7) / 8, (cfg.renderHeight + 7) / 8);

        for (uint32_t i = 0; i < cfg.warmupIters; ++i) {
            RaymarchNanoVdbRgba8DirectKernel<<<rGrd, rBlk>>>(
                d_grid, d_renderImg, cfg.width, cfg.height, cfg.depth,
                cfg.renderWidth, cfg.renderHeight, cfg.maxSteps, stepLength,
                cfg.densityScale, cfg.earlyTermination, bg, cam);
        }
        NVDB_CUDA_CHECK(cudaDeviceSynchronize());
        NVDB_CUDA_CHECK(cudaEventRecord(evStart));
        for (uint32_t i = 0; i < cfg.measureIters; ++i) {
            RaymarchNanoVdbRgba8DirectKernel<<<rGrd, rBlk>>>(
                d_grid, d_renderImg, cfg.width, cfg.height, cfg.depth,
                cfg.renderWidth, cfg.renderHeight, cfg.maxSteps, stepLength,
                cfg.densityScale, cfg.earlyTermination, bg, cam);
        }
        NVDB_CUDA_CHECK(cudaEventRecord(evStop));
        NVDB_CUDA_CHECK(cudaEventSynchronize(evStop));
        float dirRenderTotal = 0.0f;
        NVDB_CUDA_CHECK(cudaEventElapsedTime(&dirRenderTotal, evStart, evStop));
        double dirRenderMs = dirRenderTotal / static_cast<double>(cfg.measureIters);
        QualityStats dirQs = EvaluateRgba8Quality(ref, d_decRgba8, d_renderImg);

        {
            BenchmarkRow row{};
            row.category = "NanoVDB";
            row.mode = "NanoVDB_Rgba8_Direct";
            row.channels = "RGBA (4ch)";
            row.decodeMethod = "Direct GPU";
            row.notes = "Sparse RGBA8 direct trilinear raymarch on NanoVDB tree";
            row.width = cfg.width; row.height = cfg.height; row.depth = cfg.depth;
            row.genMs = ref.genMs;
            row.encodeMs = encMs;
            row.decodeMs = -1.0; // Integrated
            row.renderMs = dirRenderMs;
            row.codecTotalMs = encMs;
            row.gpuFrameMs = ref.genMs + encMs + dirRenderMs;
            row.originalBytes = N * 4;
            row.compressedBytes = gridBytes;
            row.compressionRatio = static_cast<double>(row.originalBytes) / static_cast<double>(gridBytes);
            row.bitsPerVoxel = static_cast<double>(gridBytes) * 8.0 / static_cast<double>(N);
            row.activeVoxelRatio = ref.activeVoxelRatio;
            row.quality = dirQs;
            rows.push_back(row);
        }
    }

    // -----------------------------------------------------------------------
    // 2. NanoVDB Quantized Scalar Density Grids (Fp4 / Fp8 / Fp16 / Float)
    // -----------------------------------------------------------------------
    RunDensityNanoVdbVariant<nanovdb::Fp4>(
        "NanoVDB_Fp4_Density", "4-bit/voxel quantized sparse leaf", cfg, ref, d_coords, d_count, d_decDensity, d_renderImg, rows);
    RunDensityNanoVdbVariant<nanovdb::Fp8>(
        "NanoVDB_Fp8_Density", "8-bit/voxel quantized sparse leaf", cfg, ref, d_coords, d_count, d_decDensity, d_renderImg, rows);
    RunDensityNanoVdbVariant<nanovdb::Fp16>(
        "NanoVDB_Fp16_Density", "16-bit/voxel quantized sparse leaf", cfg, ref, d_coords, d_count, d_decDensity, d_renderImg, rows);
    RunDensityNanoVdbVariant<float>(
        "NanoVDB_Float_Density", "32-bit float sparse leaf", cfg, ref, d_coords, d_count, d_decDensity, d_renderImg, rows);

    NVDB_CUDA_CHECK(cudaEventDestroy(evStart));
    NVDB_CUDA_CHECK(cudaEventDestroy(evStop));
    NVDB_CUDA_CHECK(cudaFree(d_coords));
    NVDB_CUDA_CHECK(cudaFree(d_count));
    NVDB_CUDA_CHECK(cudaFree(d_decRgba8));
    NVDB_CUDA_CHECK(cudaFree(d_decDensity));
    NVDB_CUDA_CHECK(cudaFree(d_renderImg));
    return rows;
}

} // namespace extbench
