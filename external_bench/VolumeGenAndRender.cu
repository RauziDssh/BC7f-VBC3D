#include "CommonBench.h"

#include <cuda_runtime.h>
#include <fstream>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <sstream>

namespace extbench {

#define CUDA_CHECK(call) do { \
    cudaError_t _err = (call); \
    if (_err != cudaSuccess) { \
        std::ostringstream oss; \
        oss << "CUDA error " << cudaGetErrorString(_err) << " at " << __FILE__ << ":" << __LINE__; \
        throw std::runtime_error(oss.str()); \
    } \
} while (0)

namespace {

__device__ __forceinline__ float clamp01(float x) {
    return fminf(fmaxf(x, 0.0f), 1.0f);
}

__device__ __forceinline__ float lerp_f(float a, float b, float t) {
    return a + (b - a) * t;
}

__device__ __forceinline__ float3 lerp_f3(float3 a, float3 b, float t) {
    return make_float3(lerp_f(a.x, b.x, t), lerp_f(a.y, b.y, t), lerp_f(a.z, b.z, t));
}

__device__ __forceinline__ float smoothstep_f(float edge0, float edge1, float x) {
    float t = clamp01((x - edge0) / (edge1 - edge0));
    return t * t * (3.0f - 2.0f * t);
}

__device__ __forceinline__ uint32_t HashUint(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ float Hash31(int3 p, uint32_t seed) {
    uint32_t h = HashUint(static_cast<uint32_t>(p.x) * 374761393u ^
                          static_cast<uint32_t>(p.y) * 668265263u ^
                          static_cast<uint32_t>(p.z) * 2147483647u ^
                          seed * 1597334677u);
    return static_cast<float>(h & 0x00FFFFFFu) / 16777216.0f;
}

__device__ float ValueNoise3D(float3 p, uint32_t seed) {
    int3 i = make_int3(static_cast<int>(floorf(p.x)),
                       static_cast<int>(floorf(p.y)),
                       static_cast<int>(floorf(p.z)));
    float3 f = make_float3(p.x - floorf(p.x), p.y - floorf(p.y), p.z - floorf(p.z));
    float3 u = make_float3(f.x * f.x * (3.0f - 2.0f * f.x),
                           f.y * f.y * (3.0f - 2.0f * f.y),
                           f.z * f.z * (3.0f - 2.0f * f.z));

    float n000 = Hash31(make_int3(i.x + 0, i.y + 0, i.z + 0), seed);
    float n100 = Hash31(make_int3(i.x + 1, i.y + 0, i.z + 0), seed);
    float n010 = Hash31(make_int3(i.x + 0, i.y + 1, i.z + 0), seed);
    float n110 = Hash31(make_int3(i.x + 1, i.y + 1, i.z + 0), seed);
    float n001 = Hash31(make_int3(i.x + 0, i.y + 0, i.z + 1), seed);
    float n101 = Hash31(make_int3(i.x + 1, i.y + 0, i.z + 1), seed);
    float n011 = Hash31(make_int3(i.x + 0, i.y + 1, i.z + 1), seed);
    float n111 = Hash31(make_int3(i.x + 1, i.y + 1, i.z + 1), seed);

    float nx00 = lerp_f(n000, n100, u.x);
    float nx10 = lerp_f(n010, n110, u.x);
    float nx01 = lerp_f(n001, n101, u.x);
    float nx11 = lerp_f(n011, n111, u.x);
    float nxy0 = lerp_f(nx00, nx10, u.y);
    float nxy1 = lerp_f(nx01, nx11, u.y);
    return lerp_f(nxy0, nxy1, u.z);
}

__device__ float FBM(float3 p, uint32_t octaves, uint32_t seed) {
    float value = 0.0f;
    float amp = 0.5f;
    float freq = 1.0f;
    uint32_t clampedOct = min(max(octaves, 1u), 8u);
    for (uint32_t o = 0; o < clampedOct; ++o) {
        value += amp * ValueNoise3D(make_float3(p.x * freq, p.y * freq, p.z * freq), seed + o * 97u);
        freq *= 2.02f;
        amp *= 0.5f;
    }
    return value;
}

__global__ void GenerateVolumeKernel(
    uint8_t* outRgba8,
    float* outPlanes4,
    uint32_t W, uint32_t H, uint32_t D,
    uint32_t pattern, float t, float density, float noiseScale, uint32_t octaves, uint32_t seed)
{
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x >= W || y >= H || z >= D) return;

    float3 uvw = make_float3((x + 0.5f) / W, (y + 0.5f) / H, (z + 0.5f) / D);
    float3 p = make_float3(uvw.x * 2.0f - 1.0f, uvw.y * 2.0f - 1.0f, uvw.z * 2.0f - 1.0f);
    float r = sqrtf(p.x * p.x + p.y * p.y + p.z * p.z);

    float4 val = make_float4(0, 0, 0, 0);
    if (pattern == 0u) {
        // Exact port of VolumeGenerate.hlsl Pattern 0 (Animated Smoke)
        float3 flow = make_float3(0.0f, -t * 0.45f, t * 0.15f);
        float3 q = make_float3(uvw.x * noiseScale + flow.x,
                               uvw.y * noiseScale + flow.y,
                               uvw.z * noiseScale + flow.z);
        float n = FBM(q, octaves, seed);
        float3 ps = make_float3(p.x * 1.15f, p.y * 0.9f, p.z * 1.15f);
        float radialFalloff = smoothstep_f(0.95f, 0.25f, sqrtf(ps.x * ps.x + ps.y * ps.y + ps.z * ps.z));
        float d = clamp01((n * 1.45f - 0.35f) * radialFalloff * density);
        float heat = clamp01(smoothstep_f(0.65f, 0.1f, r) * n * 1.4f);
        float3 col = lerp_f3(make_float3(0.32f, 0.42f, 0.58f), make_float3(1.0f, 0.52f, 0.18f), heat);
        col = lerp_f3(col, make_float3(0.95f, 0.94f, 0.92f), clamp01(d * 0.65f));
        val = make_float4(clamp01(col.x), clamp01(col.y), clamp01(col.z), d);
    } else {
        // Exact port of VolumeGenerate.hlsl Pattern 1 (Moving Spheres - high sparsity)
        const float3 colors[4] = {
            make_float3(0.95f, 0.25f, 0.20f),
            make_float3(0.20f, 0.85f, 0.35f),
            make_float3(0.20f, 0.45f, 0.98f),
            make_float3(0.95f, 0.78f, 0.18f)
        };
        float3 colAcc = make_float3(0, 0, 0);
        float dAcc = 0.0f;
        for (uint32_t i = 0; i < 4; ++i) {
            float phase = i * 1.5707963f + (seed % 17u) * 0.37f;
            float3 center = make_float3(
                0.45f * sinf(t * (0.9f + 0.15f * i) + phase),
                0.40f * cosf(t * (0.7f + 0.2f * i) + phase * 1.3f),
                0.45f * sinf(t * (0.8f + 0.1f * i) + phase * 2.1f));
            float radius = 0.28f + 0.06f * sinf(t * 1.8f + phase);
            float3 diff = make_float3(p.x - center.x, p.y - center.y, p.z - center.z);
            float dist = sqrtf(diff.x * diff.x + diff.y * diff.y + diff.z * diff.z);
            float sphereD = smoothstep_f(radius, radius * 0.55f, dist);
            colAcc.x += colors[i].x * sphereD;
            colAcc.y += colors[i].y * sphereD;
            colAcc.z += colors[i].z * sphereD;
            dAcc += sphereD;
        }
        float d = clamp01(dAcc * density);
        float3 col = (dAcc > 1e-4f)
            ? make_float3(clamp01(colAcc.x / dAcc), clamp01(colAcc.y / dAcc), clamp01(colAcc.z / dAcc))
            : make_float3(0, 0, 0);
        val = make_float4(col.x, col.y, col.z, d);
    }

    uint64_t idx = (static_cast<uint64_t>(z) * H + y) * W + x;
    uint8_t r8 = static_cast<uint8_t>(floorf(val.x * 255.0f + 0.5f));
    uint8_t g8 = static_cast<uint8_t>(floorf(val.y * 255.0f + 0.5f));
    uint8_t b8 = static_cast<uint8_t>(floorf(val.z * 255.0f + 0.5f));
    uint8_t a8 = static_cast<uint8_t>(floorf(val.w * 255.0f + 0.5f));

    outRgba8[idx * 4 + 0] = r8;
    outRgba8[idx * 4 + 1] = g8;
    outRgba8[idx * 4 + 2] = b8;
    outRgba8[idx * 4 + 3] = a8;

    uint64_t N = static_cast<uint64_t>(W) * H * D;
    outPlanes4[0 * N + idx] = static_cast<float>(r8) / 255.0f;
    outPlanes4[1 * N + idx] = static_cast<float>(g8) / 255.0f;
    outPlanes4[2 * N + idx] = static_cast<float>(b8) / 255.0f;
    outPlanes4[3 * N + idx] = static_cast<float>(a8) / 255.0f;
}

struct CameraBasis {
    float3 pos, right, up, forward;
    float tanHalfFovY;
    float aspectRatio;
};

CameraBasis BuildCameraBasis(const BenchConfig& cfg) {
    CameraBasis cb{};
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

    // right = normalize(cross(worldUp(0,1,0), forward)) or cross(forward, up)?
    // Let's match src/Common.h CameraState::GetBasis exactly:
    // worldUp = (0,1,0), right = normalize(cross(forward, worldUp)) -> (fy*0 - fz*1, fz*0 - fx*0, fx*1 - fy*0) = (-fz, 0, fx)
    float rx = -cb.forward.z;
    float ry = 0.0f;
    float rz = cb.forward.x;
    float rl = std::sqrt(rx * rx + ry * ry + rz * rz);
    cb.right = make_float3(rx / rl, ry / rl, rz / rl);

    // up = cross(right, forward)
    cb.up = make_float3(
        cb.right.y * cb.forward.z - cb.right.z * cb.forward.y,
        cb.right.z * cb.forward.x - cb.right.x * cb.forward.z,
        cb.right.x * cb.forward.y - cb.right.y * cb.forward.x);

    constexpr float kDegToRad = 3.14159265358979323846f / 180.0f;
    cb.tanHalfFovY = std::tan(cfg.camFovYDeg * 0.5f * kDegToRad);
    cb.aspectRatio = static_cast<float>(cfg.renderWidth) / static_cast<float>(cfg.renderHeight);
    return cb;
}

__device__ __forceinline__ bool IntersectAABB(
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

__global__ void RaymarchTex3DKernel(
    cudaTextureObject_t tex3d,
    float* outImage,
    uint32_t rw, uint32_t rh,
    uint32_t maxSteps, float stepLength, float densityScale, float earlyTerm,
    float3 bgColor, CameraBasis cam)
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
    if (!IntersectAABB(cam.pos, rd, boxMin, boxMax, rayT, rayExit)) {
        outImage[pixIdx + 0] = bgColor.x;
        outImage[pixIdx + 1] = bgColor.y;
        outImage[pixIdx + 2] = bgColor.z;
        outImage[pixIdx + 3] = 1.0f;
        return;
    }

    float3 color = make_float3(0.0f, 0.0f, 0.0f);
    float T = 1.0f;
    for (uint32_t i = 0; i < maxSteps && rayT < rayExit; ++i) {
        float ds = fminf(stepLength, rayExit - rayT);
        float tMid = rayT + 0.5f * ds;
        float ux = clamp01(cam.pos.x + rd.x * tMid + 0.5f);
        float uy = clamp01(cam.pos.y + rd.y * tMid + 0.5f);
        float uz = clamp01(cam.pos.z + rd.z * tMid + 0.5f);

        float4 v = tex3D<float4>(tex3d, ux, uy, uz);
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

__global__ void UnpackRgba8ToPlanesKernel(const uint8_t* rgba8, float* planes4, uint64_t N) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float inv255 = 1.0f / 255.0f;
    planes4[0 * N + i] = static_cast<float>(rgba8[i * 4 + 0]) * inv255;
    planes4[1 * N + i] = static_cast<float>(rgba8[i * 4 + 1]) * inv255;
    planes4[2 * N + i] = static_cast<float>(rgba8[i * 4 + 2]) * inv255;
    planes4[3 * N + i] = static_cast<float>(rgba8[i * 4 + 3]) * inv255;
}

__global__ void PackPlanesToRgba8Kernel(const float* planes4, uint8_t* rgba8, uint64_t N) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;
    rgba8[i * 4 + 0] = static_cast<uint8_t>(floorf(clamp01(planes4[0 * N + i]) * 255.0f + 0.5f));
    rgba8[i * 4 + 1] = static_cast<uint8_t>(floorf(clamp01(planes4[1 * N + i]) * 255.0f + 0.5f));
    rgba8[i * 4 + 2] = static_cast<uint8_t>(floorf(clamp01(planes4[2 * N + i]) * 255.0f + 0.5f));
    rgba8[i * 4 + 3] = static_cast<uint8_t>(floorf(clamp01(planes4[3 * N + i]) * 255.0f + 0.5f));
}

__global__ void CombineRefRgbAndDensityKernel(const uint8_t* refRgba8, const float* density, uint8_t* outRgba8, uint64_t N) {
    uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;
    outRgba8[i * 4 + 0] = refRgba8[i * 4 + 0];
    outRgba8[i * 4 + 1] = refRgba8[i * 4 + 1];
    outRgba8[i * 4 + 2] = refRgba8[i * 4 + 2];
    outRgba8[i * 4 + 3] = static_cast<uint8_t>(floorf(clamp01(density[i]) * 255.0f + 0.5f));
}

// Double-precision block-reduced error metrics
struct ErrorSums {
    double sumSq;
    double sumAlphaSq;
    double nonEmptySumSq;
    double nonEmptyCount;
};

__global__ void EvalRgba8ErrorKernel(const uint8_t* refRgba8, const uint8_t* testRgba8, uint64_t N, ErrorSums* blockOut) {
    __shared__ double s_sq[256];
    __shared__ double s_aSq[256];
    __shared__ double s_neSq[256];
    __shared__ double s_neCnt[256];

    double sq = 0.0, aSq = 0.0, neSq = 0.0, neCnt = 0.0;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < N; i += stride) {
        double dr = (static_cast<double>(testRgba8[i * 4 + 0]) - static_cast<double>(refRgba8[i * 4 + 0])) / 255.0;
        double dg = (static_cast<double>(testRgba8[i * 4 + 1]) - static_cast<double>(refRgba8[i * 4 + 1])) / 255.0;
        double db = (static_cast<double>(testRgba8[i * 4 + 2]) - static_cast<double>(refRgba8[i * 4 + 2])) / 255.0;
        double da = (static_cast<double>(testRgba8[i * 4 + 3]) - static_cast<double>(refRgba8[i * 4 + 3])) / 255.0;
        double vSq = (dr * dr + dg * dg + db * db + da * da) * 0.25;
        sq += vSq;
        aSq += da * da;
        if (refRgba8[i * 4 + 3] > 0 || testRgba8[i * 4 + 3] > 0) {
            neSq += vSq;
            neCnt += 1.0;
        }
    }

    uint32_t tid = threadIdx.x;
    s_sq[tid] = sq; s_aSq[tid] = aSq; s_neSq[tid] = neSq; s_neCnt[tid] = neCnt;
    __syncthreads();
    for (uint32_t s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_sq[tid] += s_sq[tid + s];
            s_aSq[tid] += s_aSq[tid + s];
            s_neSq[tid] += s_neSq[tid + s];
            s_neCnt[tid] += s_neCnt[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        blockOut[blockIdx.x] = { s_sq[0], s_aSq[0], s_neSq[0], s_neCnt[0] };
    }
}

__global__ void EvalFloatPlanesErrorKernel(const float* refPlanes4, const float* testPlanes4, uint64_t N, ErrorSums* blockOut) {
    __shared__ double s_sq[256];
    __shared__ double s_aSq[256];
    __shared__ double s_neSq[256];
    __shared__ double s_neCnt[256];

    double sq = 0.0, aSq = 0.0, neSq = 0.0, neCnt = 0.0;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < N; i += stride) {
        double dr = static_cast<double>(clamp01(testPlanes4[0 * N + i])) - static_cast<double>(refPlanes4[0 * N + i]);
        double dg = static_cast<double>(clamp01(testPlanes4[1 * N + i])) - static_cast<double>(refPlanes4[1 * N + i]);
        double db = static_cast<double>(clamp01(testPlanes4[2 * N + i])) - static_cast<double>(refPlanes4[2 * N + i]);
        double da = static_cast<double>(clamp01(testPlanes4[3 * N + i])) - static_cast<double>(refPlanes4[3 * N + i]);
        double vSq = (dr * dr + dg * dg + db * db + da * da) * 0.25;
        sq += vSq;
        aSq += da * da;
        if (refPlanes4[3 * N + i] > 0.001f || testPlanes4[3 * N + i] > 0.001f) {
            neSq += vSq;
            neCnt += 1.0;
        }
    }

    uint32_t tid = threadIdx.x;
    s_sq[tid] = sq; s_aSq[tid] = aSq; s_neSq[tid] = neSq; s_neCnt[tid] = neCnt;
    __syncthreads();
    for (uint32_t s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_sq[tid] += s_sq[tid + s];
            s_aSq[tid] += s_aSq[tid + s];
            s_neSq[tid] += s_neSq[tid + s];
            s_neCnt[tid] += s_neCnt[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        blockOut[blockIdx.x] = { s_sq[0], s_aSq[0], s_neSq[0], s_neCnt[0] };
    }
}

__global__ void EvalDensityErrorKernel(const float* refDensity, const float* testDensity, uint64_t N, ErrorSums* blockOut) {
    __shared__ double s_aSq[256];
    __shared__ double s_neSq[256];
    __shared__ double s_neCnt[256];

    double aSq = 0.0, neSq = 0.0, neCnt = 0.0;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < N; i += stride) {
        double da = static_cast<double>(clamp01(testDensity[i])) - static_cast<double>(refDensity[i]);
        double d2 = da * da;
        aSq += d2;
        if (refDensity[i] > 0.001f || testDensity[i] > 0.001f) {
            neSq += d2;
            neCnt += 1.0;
        }
    }

    uint32_t tid = threadIdx.x;
    s_aSq[tid] = aSq; s_neSq[tid] = neSq; s_neCnt[tid] = neCnt;
    __syncthreads();
    for (uint32_t s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_aSq[tid] += s_aSq[tid + s];
            s_neSq[tid] += s_neSq[tid + s];
            s_neCnt[tid] += s_neCnt[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        blockOut[blockIdx.x] = { s_aSq[0], s_aSq[0], s_neSq[0], s_neCnt[0] };
    }
}

__global__ void EvalImageErrorKernel(const float* refImg, const float* testImg, uint64_t numPixels, double* blockOut) {
    __shared__ double s_sq[256];
    double sq = 0.0;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < numPixels; i += stride) {
        double dr = static_cast<double>(testImg[i * 4 + 0]) - static_cast<double>(refImg[i * 4 + 0]);
        double dg = static_cast<double>(testImg[i * 4 + 1]) - static_cast<double>(refImg[i * 4 + 1]);
        double db = static_cast<double>(testImg[i * 4 + 2]) - static_cast<double>(refImg[i * 4 + 2]);
        sq += (dr * dr + dg * dg + db * db) / 3.0;
    }
    uint32_t tid = threadIdx.x;
    s_sq[tid] = sq;
    __syncthreads();
    for (uint32_t s = 128; s > 0; s >>= 1) {
        if (tid < s) s_sq[tid] += s_sq[tid + s];
        __syncthreads();
    }
    if (tid == 0) blockOut[blockIdx.x] = s_sq[0];
}

double MseToPsnr(double mse) {
    if (mse <= 0.0) return std::numeric_limits<double>::infinity();
    return 10.0 * std::log10(1.0 / mse);
}

double ComputeRenderImagePsnr(const float* d_refImg, const float* d_testImg, uint32_t rw, uint32_t rh) {
    if (!d_refImg || !d_testImg) return std::numeric_limits<double>::quiet_NaN();
    const uint32_t blocks = 512;
    double* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, blocks * sizeof(double)));
    EvalImageErrorKernel<<<blocks, 256>>>(d_refImg, d_testImg, static_cast<uint64_t>(rw) * rh, d_out);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<double> h_out(blocks);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, blocks * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_out));
    double sum = 0.0;
    for (double v : h_out) sum += v;
    return MseToPsnr(sum / static_cast<double>(static_cast<uint64_t>(rw) * rh));
}

} // anonymous namespace

void InitReferenceData(const BenchConfig& cfg, ReferenceData& ref) {
    ref.W = cfg.width; ref.H = cfg.height; ref.D = cfg.depth;
    ref.RW = cfg.renderWidth; ref.RH = cfg.renderHeight;
    uint64_t N = static_cast<uint64_t>(ref.W) * ref.H * ref.D;
    uint64_t imgFloats = static_cast<uint64_t>(ref.RW) * ref.RH * 4;

    CUDA_CHECK(cudaMalloc(&ref.d_rgba8, N * 4));
    CUDA_CHECK(cudaMalloc(&ref.d_rgbaF32, N * 4 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ref.d_refRender, imgFloats * sizeof(float)));

    if (!cfg.rawVolumePath.empty()) {
        std::ifstream ifs(cfg.rawVolumePath, std::ios::binary);
        if (!ifs) throw std::runtime_error("Failed to open raw volume: " + cfg.rawVolumePath);
        ref.h_rgba8.resize(N * 4);
        ifs.read(reinterpret_cast<char*>(ref.h_rgba8.data()), static_cast<std::streamsize>(N * 4));
        if (static_cast<uint64_t>(ifs.gcount()) != N * 4) {
            throw std::runtime_error("Short read on raw volume: " + cfg.rawVolumePath);
        }
        CUDA_CHECK(cudaMemcpy(ref.d_rgba8, ref.h_rgba8.data(), N * 4, cudaMemcpyHostToDevice));
        UnpackRgba8ToPlanesKernel<<<static_cast<uint32_t>((N + 255) / 256), 256>>>(ref.d_rgba8, ref.d_rgbaF32, N);
        CUDA_CHECK(cudaDeviceSynchronize());
        ref.genMs = 0.0;
    } else {
        dim3 blk(8, 8, 4);
        dim3 grd((ref.W + 7) / 8, (ref.H + 7) / 8, (ref.D + 3) / 4);

        // Warmup + time volume generation
        for (uint32_t i = 0; i < cfg.warmupIters; ++i) {
            GenerateVolumeKernel<<<grd, blk>>>(ref.d_rgba8, ref.d_rgbaF32, ref.W, ref.H, ref.D,
                cfg.pattern, cfg.time * cfg.speed, cfg.density, cfg.noiseScale, cfg.octaves, cfg.seed);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        cudaEvent_t evStart, evStop;
        CUDA_CHECK(cudaEventCreate(&evStart));
        CUDA_CHECK(cudaEventCreate(&evStop));
        CUDA_CHECK(cudaEventRecord(evStart));
        for (uint32_t i = 0; i < cfg.measureIters; ++i) {
            GenerateVolumeKernel<<<grd, blk>>>(ref.d_rgba8, ref.d_rgbaF32, ref.W, ref.H, ref.D,
                cfg.pattern, cfg.time * cfg.speed, cfg.density, cfg.noiseScale, cfg.octaves, cfg.seed);
        }
        CUDA_CHECK(cudaEventRecord(evStop));
        CUDA_CHECK(cudaEventSynchronize(evStop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, evStart, evStop));
        ref.genMs = ms / static_cast<double>(cfg.measureIters);
        CUDA_CHECK(cudaEventDestroy(evStart));
        CUDA_CHECK(cudaEventDestroy(evStop));

        ref.h_rgba8.resize(N * 4);
        CUDA_CHECK(cudaMemcpy(ref.h_rgba8.data(), ref.d_rgba8, N * 4, cudaMemcpyDeviceToHost));
    }

    uint64_t active = 0;
    for (uint64_t i = 0; i < N; ++i) {
        if (ref.h_rgba8[i * 4 + 3] > 0) ++active;
    }
    ref.activeVoxelRatio = static_cast<double>(active) / static_cast<double>(N);

    ref.baselineRenderMs = RenderRgba8VolumeTex3D(cfg, ref.d_rgba8, ref.d_refRender, cfg.warmupIters, cfg.measureIters);
}

void FreeReferenceData(ReferenceData& ref) {
    if (ref.d_rgba8) cudaFree(ref.d_rgba8);
    if (ref.d_rgbaF32) cudaFree(ref.d_rgbaF32);
    if (ref.d_refRender) cudaFree(ref.d_refRender);
    ref.d_rgba8 = nullptr;
    ref.d_rgbaF32 = nullptr;
    ref.d_refRender = nullptr;
    ref.h_rgba8.clear();
}

double RenderRgba8VolumeTex3D(
    const BenchConfig& cfg,
    const uint8_t* d_rgba8,
    float* d_outImage,
    uint32_t warmupIters,
    uint32_t measureIters)
{
    cudaChannelFormatDesc chDesc = cudaCreateChannelDesc<uchar4>();
    cudaExtent extent = make_cudaExtent(cfg.width, cfg.height, cfg.depth);
    cudaArray_t arr = nullptr;
    CUDA_CHECK(cudaMalloc3DArray(&arr, &chDesc, extent));

    cudaMemcpy3DParms copyParams{};
    copyParams.srcPtr = make_cudaPitchedPtr(const_cast<uint8_t*>(d_rgba8), cfg.width * 4, cfg.width, cfg.height);
    copyParams.dstArray = arr;
    copyParams.extent = extent;
    copyParams.kind = cudaMemcpyDeviceToDevice;
    CUDA_CHECK(cudaMemcpy3D(&copyParams));

    cudaResourceDesc resDesc{};
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = arr;

    cudaTextureDesc texDesc{};
    texDesc.addressMode[0] = cudaAddressModeClamp;
    texDesc.addressMode[1] = cudaAddressModeClamp;
    texDesc.addressMode[2] = cudaAddressModeClamp;
    texDesc.filterMode = cudaFilterModeLinear;
    texDesc.readMode = cudaReadModeNormalizedFloat;
    texDesc.normalizedCoords = 1;

    cudaTextureObject_t texObj = 0;
    CUDA_CHECK(cudaCreateTextureObject(&texObj, &resDesc, &texDesc, nullptr));

    CameraBasis cam = BuildCameraBasis(cfg);
    uint32_t maxDim = std::max({ cfg.width, cfg.height, cfg.depth, 1u });
    float stepLength = 1.0f / static_cast<float>(maxDim);
    float3 bg = make_float3(cfg.bgColor[0], cfg.bgColor[1], cfg.bgColor[2]);

    dim3 blk(8, 8);
    dim3 grd((cfg.renderWidth + 7) / 8, (cfg.renderHeight + 7) / 8);

    for (uint32_t i = 0; i < warmupIters; ++i) {
        RaymarchTex3DKernel<<<grd, blk>>>(texObj, d_outImage, cfg.renderWidth, cfg.renderHeight,
            cfg.maxSteps, stepLength, cfg.densityScale, cfg.earlyTermination, bg, cam);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t evStart, evStop;
    CUDA_CHECK(cudaEventCreate(&evStart));
    CUDA_CHECK(cudaEventCreate(&evStop));
    CUDA_CHECK(cudaEventRecord(evStart));
    for (uint32_t i = 0; i < measureIters; ++i) {
        RaymarchTex3DKernel<<<grd, blk>>>(texObj, d_outImage, cfg.renderWidth, cfg.renderHeight,
            cfg.maxSteps, stepLength, cfg.densityScale, cfg.earlyTermination, bg, cam);
    }
    CUDA_CHECK(cudaEventRecord(evStop));
    CUDA_CHECK(cudaEventSynchronize(evStop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, evStart, evStop));

    CUDA_CHECK(cudaEventDestroy(evStart));
    CUDA_CHECK(cudaEventDestroy(evStop));
    CUDA_CHECK(cudaDestroyTextureObject(texObj));
    CUDA_CHECK(cudaFreeArray(arr));
    return ms / static_cast<double>(measureIters);
}

double RenderDensityVolumeTex3D(
    const BenchConfig& cfg,
    const float* d_density,
    const uint8_t* d_refRgba8,
    float* d_outImage,
    uint32_t warmupIters,
    uint32_t measureIters)
{
    uint64_t N = static_cast<uint64_t>(cfg.width) * cfg.height * cfg.depth;
    uint8_t* d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, N * 4));
    uint32_t blocks = static_cast<uint32_t>((N + 255) / 256);
    CombineRefRgbAndDensityKernel<<<blocks, 256>>>(d_refRgba8, d_density, d_tmp, N);
    CUDA_CHECK(cudaDeviceSynchronize());
    double ms = RenderRgba8VolumeTex3D(cfg, d_tmp, d_outImage, warmupIters, measureIters);
    CUDA_CHECK(cudaFree(d_tmp));
    return ms;
}

void PackFloatPlanesToRgba8(const float* d_planes4, uint8_t* d_rgba8, uint64_t voxelCount) {
    uint32_t blocks = static_cast<uint32_t>((voxelCount + 255) / 256);
    PackPlanesToRgba8Kernel<<<blocks, 256>>>(d_planes4, d_rgba8, voxelCount);
    CUDA_CHECK(cudaGetLastError());
}

QualityStats EvaluateRgba8Quality(
    const ReferenceData& ref,
    const uint8_t* d_testRgba8,
    const float* d_testRenderImage)
{
    uint64_t N = static_cast<uint64_t>(ref.W) * ref.H * ref.D;
    const uint32_t blocks = 1024;
    ErrorSums* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, blocks * sizeof(ErrorSums)));
    EvalRgba8ErrorKernel<<<blocks, 256>>>(ref.d_rgba8, d_testRgba8, N, d_out);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<ErrorSums> h(blocks);
    CUDA_CHECK(cudaMemcpy(h.data(), d_out, blocks * sizeof(ErrorSums), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_out));

    double sumSq = 0, sumAlphaSq = 0, neSq = 0, neCnt = 0;
    for (const auto& e : h) {
        sumSq += e.sumSq; sumAlphaSq += e.sumAlphaSq;
        neSq += e.nonEmptySumSq; neCnt += e.nonEmptyCount;
    }

    QualityStats qs{};
    double mse = sumSq / static_cast<double>(N);
    double aMse = sumAlphaSq / static_cast<double>(N);
    double neMse = (neCnt > 0.0) ? (neSq / neCnt) : 0.0;
    qs.rmse = std::sqrt(mse);
    qs.densityRmse = std::sqrt(aMse);
    qs.psnr = MseToPsnr(mse);
    qs.densityPsnr = MseToPsnr(aMse);
    qs.nonEmptyPsnr = MseToPsnr(neMse);
    qs.renderImagePsnr = ComputeRenderImagePsnr(ref.d_refRender, d_testRenderImage, ref.RW, ref.RH);
    return qs;
}

QualityStats EvaluateFloatPlanesQuality(
    const ReferenceData& ref,
    const float* d_testPlanes4,
    const float* d_testRenderImage)
{
    uint64_t N = static_cast<uint64_t>(ref.W) * ref.H * ref.D;
    const uint32_t blocks = 1024;
    ErrorSums* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, blocks * sizeof(ErrorSums)));
    EvalFloatPlanesErrorKernel<<<blocks, 256>>>(ref.d_rgbaF32, d_testPlanes4, N, d_out);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<ErrorSums> h(blocks);
    CUDA_CHECK(cudaMemcpy(h.data(), d_out, blocks * sizeof(ErrorSums), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_out));

    double sumSq = 0, sumAlphaSq = 0, neSq = 0, neCnt = 0;
    for (const auto& e : h) {
        sumSq += e.sumSq; sumAlphaSq += e.sumAlphaSq;
        neSq += e.nonEmptySumSq; neCnt += e.nonEmptyCount;
    }

    QualityStats qs{};
    double mse = sumSq / static_cast<double>(N);
    double aMse = sumAlphaSq / static_cast<double>(N);
    double neMse = (neCnt > 0.0) ? (neSq / neCnt) : 0.0;
    qs.rmse = std::sqrt(mse);
    qs.densityRmse = std::sqrt(aMse);
    qs.psnr = MseToPsnr(mse);
    qs.densityPsnr = MseToPsnr(aMse);
    qs.nonEmptyPsnr = MseToPsnr(neMse);
    qs.renderImagePsnr = ComputeRenderImagePsnr(ref.d_refRender, d_testRenderImage, ref.RW, ref.RH);
    return qs;
}

QualityStats EvaluateDensityQuality(
    const ReferenceData& ref,
    const float* d_testDensity,
    const float* d_testRenderImage)
{
    uint64_t N = static_cast<uint64_t>(ref.W) * ref.H * ref.D;
    const uint32_t blocks = 1024;
    ErrorSums* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, blocks * sizeof(ErrorSums)));
    EvalDensityErrorKernel<<<blocks, 256>>>(ref.d_rgbaF32 + 3 * N, d_testDensity, N, d_out);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<ErrorSums> h(blocks);
    CUDA_CHECK(cudaMemcpy(h.data(), d_out, blocks * sizeof(ErrorSums), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_out));

    double sumAlphaSq = 0, neSq = 0, neCnt = 0;
    for (const auto& e : h) {
        sumAlphaSq += e.sumAlphaSq;
        neSq += e.nonEmptySumSq; neCnt += e.nonEmptyCount;
    }

    QualityStats qs{};
    double aMse = sumAlphaSq / static_cast<double>(N);
    double neMse = (neCnt > 0.0) ? (neSq / neCnt) : 0.0;
    qs.rmse = std::sqrt(aMse);
    qs.densityRmse = std::sqrt(aMse);
    qs.psnr = MseToPsnr(aMse);
    qs.densityPsnr = MseToPsnr(aMse);
    qs.nonEmptyPsnr = MseToPsnr(neMse);
    qs.renderImagePsnr = ComputeRenderImagePsnr(ref.d_refRender, d_testRenderImage, ref.RW, ref.RH);
    return qs;
}

} // namespace extbench
