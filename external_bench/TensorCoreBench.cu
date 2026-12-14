// E9 (P10): CUDA Tensor Core (nvcuda::wmma FP16 -> FP32) Control Grid Projection Benchmark
// Measures BOTH pure WMMA GEMM time AND full end-to-end time (RGBA8 -> FP16 layout formatting,
// WMMA projection, post-PCA/quantize/pack, synchronization, and staging VRAM overhead)
// for honest comparison against single-pass HLSL E6 on RTX 5070 Ti.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <algorithm>
#include <numeric>

using namespace nvcuda;

#define CUDA_CHECK(call)                                                               \
    do {                                                                               \
        cudaError_t err__ = (call);                                                    \
        if (err__ != cudaSuccess) {                                                    \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err__),     \
                    __FILE__, __LINE__);                                               \
            exit(1);                                                                   \
        }                                                                              \
    } while (0)

// Generate simple 256^3 smooth smoke-like RGBA8 volume on GPU
__global__ void GenVolumeRGBA8(uint8_t* vol, int W, int H, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = W * H * D;
    if (idx >= total) return;
    int x = idx % W;
    int y = (idx / W) % H;
    int z = idx / (W * H);
    float fx = (x + 0.5f) / W;
    float fy = (y + 0.5f) / H;
    float fz = (z + 0.5f) / D;
    float r = 0.5f + 0.4f * sinf(fx * 6.28318f + fz * 3.14f);
    float g = 0.5f + 0.4f * cosf(fy * 6.28318f);
    float b = 0.4f + 0.5f * fz;
    float a = fmaxf(0.0f, fminf(1.0f, 1.0f - sqrtf((fx - 0.5f)*(fx - 0.5f) + (fy - 0.5f)*(fy - 0.5f) + (fz - 0.5f)*(fz - 0.5f)) * 1.8f));
    vol[idx * 4 + 0] = (uint8_t)lrintf(fmaxf(0.0f, fminf(1.0f, r)) * 255.0f);
    vol[idx * 4 + 1] = (uint8_t)lrintf(fmaxf(0.0f, fminf(1.0f, g)) * 255.0f);
    vol[idx * 4 + 2] = (uint8_t)lrintf(fmaxf(0.0f, fminf(1.0f, b)) * 255.0f);
    vol[idx * 4 + 3] = (uint8_t)lrintf(fmaxf(0.0f, fminf(1.0f, a)) * 255.0f);
}

// Stage 1: Format RGBA8 3D volume into batched FP16 matrix X_batched
// Layout: each group of 4 blocks forms a [512 x 16] row-major FP16 tile (16 = 4 blocks * 4 RGBA channels)
// Total size = (numBlocks / 4) * 512 * 16 * sizeof(half) = 128 MiB for 256^3!
__global__ void FormatRGBA8ToBatchedFP16(
    const uint8_t* __restrict__ volRGBA8,
    half* __restrict__ Xbatched,
    int W, int H, int D)
{
    const int bxCount = W / 8;
    const int byCount = H / 8;
    const int blockIdx3D = blockIdx.x; // 0 .. numBlocks-1
    const int li = threadIdx.x;        // 0 .. 511

    const int bx = blockIdx3D % bxCount;
    const int by = (blockIdx3D / bxCount) % byCount;
    const int bz = blockIdx3D / (bxCount * byCount);

    const int lx = li & 7;
    const int ly = (li >> 3) & 7;
    const int lz = li >> 6;

    const int gx = bx * 8 + lx;
    const int gy = by * 8 + ly;
    const int gz = bz * 8 + lz;
    const int vIdx = (gz * H + gy) * W + gx;

    const uchar4 v = reinterpret_cast<const uchar4*>(volRGBA8)[vIdx];
    const float inv255 = 1.0f / 255.0f;

    const int tileGroup = blockIdx3D >> 2;  // 4 blocks per 16-col tile
    const int subBlk = blockIdx3D & 3;      // 0..3
    const int dstBase = (tileGroup * 512 + li) * 16 + subBlk * 4;
    Xbatched[dstBase + 0] = __float2half(v.x * inv255);
    Xbatched[dstBase + 1] = __float2half(v.y * inv255);
    Xbatched[dstBase + 2] = __float2half(v.z * inv255);
    Xbatched[dstBase + 3] = __float2half(v.w * inv255);
}

// Stage 2: Pure Tensor Core WMMA Projection: Y_fp32[K_pad x 16] = P_fp16[K_pad x 512] * X_fp16[512 x 16]
// 1 warp per (tileGroup, rowTile16):
//   - For M11 (K=8 -> K_pad=16): 1 warp computes 4 blocks simultaneously!
//   - For M9  (K=64 -> K_pad=64): 4 warps compute 4 blocks simultaneously!
__global__ void WmmaProjectKernel(
    const half* __restrict__ P_fp16,     // [K_pad x 512] row-major
    const half* __restrict__ X_batched,  // [numTileGroups x 512 x 16] row-major
    float* __restrict__ Y_out,           // [numTileGroups x K_pad x 16] row-major
    int numTileGroups,
    int K_pad)
{
    const int rowTiles = K_pad / 16;
    const int warpGlobal = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int tileGroup = warpGlobal / rowTiles;
    const int rowTile = warpGlobal % rowTiles;
    if (tileGroup >= numTileGroups) return;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> aFrag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bFrag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> cFrag;
    wmma::fill_fragment(cFrag, 0.0f);

    const half* aBase = P_fp16 + (rowTile * 16) * 512;
    const half* bBase = X_batched + (size_t)tileGroup * (512 * 16);

    #pragma unroll 4
    for (int k = 0; k < 512; k += 16) {
        wmma::load_matrix_sync(aFrag, aBase + k, 512);
        wmma::load_matrix_sync(bFrag, bBase + k * 16, 16);
        wmma::mma_sync(cFrag, aFrag, bFrag, cFrag);
    }

    float* cBase = Y_out + ((size_t)tileGroup * K_pad + rowTile * 16) * 16;
    wmma::store_matrix_sync(cBase, cFrag, 16, wmma::mem_row_major);
}

// Stage 3: Post-projection Quantize & Pack (M11: 16B/block from Y*[8 x 4])
__global__ void PackFromYstarM11(
    const float* __restrict__ Y_out,
    uint4* __restrict__ outBlocks,
    int numBlocks)
{
    int blk = blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= numBlocks) return;

    const int tileGroup = blk >> 2;
    const int subBlk = blk & 3;
    const float* yTile = Y_out + (size_t)tileGroup * (16 * 16) + subBlk * 4;

    float4 Y[8];
    float4 mn = make_float4(1e10f, 1e10f, 1e10f, 1e10f);
    float4 mx = make_float4(-1e10f, -1e10f, -1e10f, -1e10f);
    float4 mean = make_float4(0, 0, 0, 0);
    for (int i = 0; i < 8; ++i) {
        const float* row = yTile + i * 16;
        Y[i] = make_float4(row[0], row[1], row[2], row[3]);
        mn.x = fminf(mn.x, Y[i].x); mn.y = fminf(mn.y, Y[i].y); mn.z = fminf(mn.z, Y[i].z); mn.w = fminf(mn.w, Y[i].w);
        mx.x = fmaxf(mx.x, Y[i].x); mx.y = fmaxf(mx.y, Y[i].y); mx.z = fmaxf(mx.z, Y[i].z); mx.w = fmaxf(mx.w, Y[i].w);
        mean.x += Y[i].x; mean.y += Y[i].y; mean.z += Y[i].z; mean.w += Y[i].w;
    }
    mean.x *= 0.125f; mean.y *= 0.125f; mean.z *= 0.125f; mean.w *= 0.125f;

    // Simple 4-iter power iteration PCA on Y[8]
    float C[16] = {};
    for (int i = 0; i < 8; ++i) {
        float d[4] = { Y[i].x - mean.x, Y[i].y - mean.y, Y[i].z - mean.z, Y[i].w - mean.w };
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
                C[r * 4 + c] += d[r] * d[c];
    }
    float v[4] = { C[0], C[1], C[2], C[3] };
    for (int it = 0; it < 4; ++it) {
        float nrm = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        if (nrm < 1e-10f) break;
        float nv[4] = {};
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
                nv[r] += C[r * 4 + c] * (v[c] / nrm);
        for (int r = 0; r < 4; ++r) v[r] = nv[r];
    }
    float l2 = v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
    if (l2 > 1e-12f) { float inv = rsqrtf(l2); for (int r = 0; r < 4; ++r) v[r] *= inv; }
    else { v[0] = v[1] = v[2] = v[3] = 0.5f; }

    float pMin = 1e10f, pMax = -1e10f;
    for (int i = 0; i < 8; ++i) {
        float p = (Y[i].x - mean.x)*v[0] + (Y[i].y - mean.y)*v[1] + (Y[i].z - mean.z)*v[2] + (Y[i].w - mean.w)*v[3];
        pMin = fminf(pMin, p); pMax = fmaxf(pMax, p);
    }
    auto pack8 = [](float x, float y, float z, float w) -> uint32_t {
        uint32_t r = (uint32_t)lrintf(fminf(fmaxf(x, 0.0f), 1.0f) * 255.0f);
        uint32_t g = (uint32_t)lrintf(fminf(fmaxf(y, 0.0f), 1.0f) * 255.0f);
        uint32_t b = (uint32_t)lrintf(fminf(fmaxf(z, 0.0f), 1.0f) * 255.0f);
        uint32_t a = (uint32_t)lrintf(fminf(fmaxf(w, 0.0f), 1.0f) * 255.0f);
        return r | (g << 8) | (b << 16) | (a << 24);
    };
    float4 e0 = make_float4(fminf(fmaxf(mean.x + pMin*v[0], 0.0f), 1.0f),
                            fminf(fmaxf(mean.y + pMin*v[1], 0.0f), 1.0f),
                            fminf(fmaxf(mean.z + pMin*v[2], 0.0f), 1.0f),
                            fminf(fmaxf(mean.w + pMin*v[3], 0.0f), 1.0f));
    float4 e1 = make_float4(fminf(fmaxf(mean.x + pMax*v[0], 0.0f), 1.0f),
                            fminf(fmaxf(mean.y + pMax*v[1], 0.0f), 1.0f),
                            fminf(fmaxf(mean.z + pMax*v[2], 0.0f), 1.0f),
                            fminf(fmaxf(mean.w + pMax*v[3], 0.0f), 1.0f));
    uint32_t ep0P = pack8(e0.x, e0.y, e0.z, e0.w);
    uint32_t ep1P = pack8(e1.x, e1.y, e1.z, e1.w);
    float4 dir = make_float4(e1.x - e0.x, e1.y - e0.y, e1.z - e0.z, e1.w - e0.w);
    float d2 = dir.x*dir.x + dir.y*dir.y + dir.z*dir.z + dir.w*dir.w;
    float invD2 = (d2 > 1e-8f) ? (1.0f / d2) : 0.0f;
    uint32_t q[8];
    for (int i = 0; i < 8; ++i) {
        float t = ((Y[i].x - e0.x)*dir.x + (Y[i].y - e0.y)*dir.y + (Y[i].z - e0.z)*dir.z + (Y[i].w - e0.w)*dir.w) * invD2;
        q[i] = (uint32_t)lrintf(fminf(fmaxf(t, 0.0f), 1.0f) * 255.0f);
    }
    uint32_t w0 = q[0] | (q[1] << 8) | (q[2] << 16) | (q[3] << 24);
    uint32_t w1 = q[4] | (q[5] << 8) | (q[6] << 16) | (q[7] << 24);
    outBlocks[blk] = make_uint4(ep0P, ep1P, w0, w1);
}

// Build exact Kronecker P = P1 x P1 x P1 [K_pad x 512]
static std::vector<float> BuildKroneckerP(int G, int K_pad) {
    static const float P_8_2[2][8] = {
        {  0.416666667f,  0.333333333f,  0.250000000f,  0.166666667f,  0.083333333f,  0.000000000f, -0.083333333f, -0.166666667f },
        { -0.166666667f, -0.083333333f,  0.000000000f,  0.083333333f,  0.166666667f,  0.250000000f,  0.333333333f,  0.416666667f }
    };
    static const float P_8_4[4][8] = {
        {  0.800000000f,  0.366666667f, -0.066666667f, -0.133333333f, -0.016666667f,  0.050000000f,  0.016666667f, -0.016666667f },
        { -0.211111111f,  0.211111111f,  0.633333333f,  0.488888889f,  0.061111111f, -0.183333333f, -0.061111111f,  0.061111111f },
        {  0.061111111f, -0.061111111f, -0.183333333f,  0.061111111f,  0.488888889f,  0.633333333f,  0.211111111f, -0.211111111f },
        { -0.016666667f,  0.016666667f,  0.050000000f, -0.016666667f, -0.133333333f, -0.066666667f,  0.366666667f,  0.800000000f }
    };
    std::vector<float> P((size_t)K_pad * 512, 0.0f);
    for (int gz = 0; gz < G; ++gz)
        for (int gy = 0; gy < G; ++gy)
            for (int gx = 0; gx < G; ++gx) {
                int row = (gz * G + gy) * G + gx;
                for (int lz = 0; lz < 8; ++lz)
                    for (int ly = 0; ly < 8; ++ly)
                        for (int lx = 0; lx < 8; ++lx) {
                            int col = (lz << 6) | (ly << 3) | lx;
                            float px = (G == 2) ? P_8_2[gx][lx] : P_8_4[gx][lx];
                            float py = (G == 2) ? P_8_2[gy][ly] : P_8_4[gy][ly];
                            float pz = (G == 2) ? P_8_2[gz][lz] : P_8_4[gz][lz];
                            P[(size_t)row * 512 + col] = px * py * pz;
                        }
            }
    return P;
}

static void RunMode(const char* name, int G, int K_pad, int W, int H, int D, int warmup, int measure) {
    const int numBlocks = (W / 8) * (H / 8) * (D / 8);
    const int numTileGroups = numBlocks / 4;
    const size_t volBytes = (size_t)W * H * D * 4;
    const size_t xFp16Bytes = (size_t)numTileGroups * 512 * 16 * sizeof(half);
    const size_t yFp32Bytes = (size_t)numTileGroups * K_pad * 16 * sizeof(float);
    const size_t pFp16Bytes = (size_t)K_pad * 512 * sizeof(half);

    uint8_t* dVol = nullptr;
    half* dX = nullptr;
    half* dP = nullptr;
    float* dY = nullptr;
    uint4* dOut = nullptr;

    CUDA_CHECK(cudaMalloc(&dVol, volBytes));
    CUDA_CHECK(cudaMalloc(&dX, xFp16Bytes));
    CUDA_CHECK(cudaMalloc(&dP, pFp16Bytes));
    CUDA_CHECK(cudaMalloc(&dY, yFp32Bytes));
    CUDA_CHECK(cudaMalloc(&dOut, (size_t)numBlocks * sizeof(uint4)));

    GenVolumeRGBA8<<<(W*H*D + 255) / 256, 256>>>(dVol, W, H, D);

    std::vector<float> hPf = BuildKroneckerP(G, K_pad);
    std::vector<half> hPh(hPf.size());
    for (size_t i = 0; i < hPf.size(); ++i) hPh[i] = __float2half(hPf[i]);
    CUDA_CHECK(cudaMemcpy(dP, hPh.data(), pFp16Bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());

    const int rowTiles = K_pad / 16;
    const int totalWarps = numTileGroups * rowTiles;
    const int warpsPerBlock = 4;
    const int wmmaBlocks = (totalWarps + warpsPerBlock - 1) / warpsPerBlock;

    cudaEvent_t e0, e1, e2, e3;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventCreate(&e2));
    CUDA_CHECK(cudaEventCreate(&e3));

    std::vector<float> fmtMs, wmmaMs, packMs, totMs;
    fmtMs.reserve(measure); wmmaMs.reserve(measure); packMs.reserve(measure); totMs.reserve(measure);

    for (int f = 0; f < warmup + measure; ++f) {
        CUDA_CHECK(cudaEventRecord(e0));
        FormatRGBA8ToBatchedFP16<<<numBlocks, 512>>>(dVol, dX, W, H, D);
        CUDA_CHECK(cudaEventRecord(e1));
        WmmaProjectKernel<<<wmmaBlocks, warpsPerBlock * 32>>>(dP, dX, dY, numTileGroups, K_pad);
        CUDA_CHECK(cudaEventRecord(e2));
        if (G == 2) {
            PackFromYstarM11<<<(numBlocks + 255) / 256, 256>>>(dY, dOut, numBlocks);
        }
        CUDA_CHECK(cudaEventRecord(e3));
        CUDA_CHECK(cudaEventSynchronize(e3));

        if (f >= warmup) {
            float tFmt = 0, tWmma = 0, tPack = 0, tTot = 0;
            CUDA_CHECK(cudaEventElapsedTime(&tFmt, e0, e1));
            CUDA_CHECK(cudaEventElapsedTime(&tWmma, e1, e2));
            CUDA_CHECK(cudaEventElapsedTime(&tPack, e2, e3));
            CUDA_CHECK(cudaEventElapsedTime(&tTot, e0, e3));
            fmtMs.push_back(tFmt);
            wmmaMs.push_back(tWmma);
            packMs.push_back(tPack);
            totMs.push_back(tTot);
        }
    }

    // Verify FP16->FP32 WMMA numerical accuracy vs exact FP32 on block 0
    std::vector<uint8_t> hVol(W * H * D * 4);
    std::vector<float> hY((size_t)K_pad * 16);
    CUDA_CHECK(cudaMemcpy(hVol.data(), dVol, volBytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hY.data(), dY, (size_t)K_pad * 16 * sizeof(float), cudaMemcpyDeviceToHost));

    double maxAbsErr = 0.0;
    const int K = G * G * G;
    for (int r = 0; r < K; ++r) {
        double ref[4] = { 0, 0, 0, 0 };
        for (int lz = 0; lz < 8; ++lz)
            for (int ly = 0; ly < 8; ++ly)
                for (int lx = 0; lx < 8; ++lx) {
                    int col = (lz << 6) | (ly << 3) | lx;
                    int vIdx = (lz * H + ly) * W + lx;
                    double p = hPf[(size_t)r * 512 + col];
                    for (int c = 0; c < 4; ++c)
                        ref[c] += p * (hVol[vIdx * 4 + c] / 255.0);
                }
        for (int c = 0; c < 4; ++c) {
            double got = hY[r * 16 + c];
            maxAbsErr = std::max(maxAbsErr, std::abs(got - ref[c]));
        }
    }

    auto meanOf = [](const std::vector<float>& v) {
        return std::accumulate(v.begin(), v.end(), 0.0) / (double)v.size();
    };
    auto medOf = [](std::vector<float> v) {
        std::sort(v.begin(), v.end());
        return (double)v[v.size() / 2];
    };

    const double mFmt = meanOf(fmtMs);
    const double mWmma = meanOf(wmmaMs);
    const double mPack = meanOf(packMs);
    const double mTot = meanOf(totMs);
    const double extraMiB = (double)(xFp16Bytes + yFp32Bytes + pFp16Bytes) / (1024.0 * 1024.0);

    printf("  [%s | %d^3] Format(RGBA8->FP16)=%.3f ms | Pure WMMA(FP16->FP32)=%.3f ms (med=%.3f) | Pack=%.3f ms | Total CUDA=%.3f ms | ExtraVRAM=%.1f MiB | MaxAbsErr=%.2e\n",
           name, W, mFmt, mWmma, medOf(wmmaMs), mPack, mTot, extraMiB, maxAbsErr);

    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaEventDestroy(e2));
    CUDA_CHECK(cudaEventDestroy(e3));
    CUDA_CHECK(cudaFree(dVol));
    CUDA_CHECK(cudaFree(dX));
    CUDA_CHECK(cudaFree(dP));
    CUDA_CHECK(cudaFree(dY));
    CUDA_CHECK(cudaFree(dOut));
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("================================================================================\n");
    printf("E9 (P10) CUDA Tensor Core (WMMA FP16->FP32) Projection Experiment\n");
    printf("GPU: %s (SM %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    printf("================================================================================\n");
    RunMode("M11_CG_8_2 (K=8->16)", 2, 16, 256, 256, 256, 50, 300);
    RunMode("M9_CG_8_4  (K=64)   ", 4, 64, 256, 256, 256, 50, 300);
    RunMode("M11_CG_8_2 (K=8->16)", 2, 16, 512, 512, 512, 20, 60);
    return 0;
}
