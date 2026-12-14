// M12 Adaptive & Sparse VBC3D Optimized Encoder (E7 / P8 — 32-thread 1-wave Zero-Spill)
// - 32 threads (1 wave on NVIDIA) per 8^3 block: ZERO barriers for Empty / Constant / CG 2^3 (~95% of blocks!)
// - Early Empty/Constant check BEFORE WaveActiveSum(H2) skips 32 wave shuffles on ~65% of blocks!
// - Zero vRow[8] register array -> zero VGPR spilling!
// - Exact P1 Analytical Error for Constant, CG 2^3, CG 3^3, CG 4^3 (zero 512-voxel error expansion loops!)
// - FitCache (72B/block) eliminates redundant SourceVolume reads and PCA/LS in AdaptivePackOptCS!
// 100% Bitstream-compatible with AdaptiveScanGroupsCS..AdaptiveDecodeCS and Direct Raymarch.

#include "VBC3DOptCommon.hlsli"

Texture3D<float4>         SourceVolume      : register(t0);
StructuredBuffer<uint>    InBlockModes      : register(t1);
StructuredBuffer<uint>    InBlockSizes      : register(t2);
StructuredBuffer<uint>    InGroupSums       : register(t3);
StructuredBuffer<uint2>   InMetadata        : register(t4);
ByteAddressBuffer         InPayload         : register(t5);
ByteAddressBuffer         InFitCache        : register(t6);

RWStructuredBuffer<uint>  OutBlockModes     : register(u0);
RWStructuredBuffer<uint>  OutBlockSizes     : register(u1);
RWStructuredBuffer<uint>  OutGroupSums      : register(u2);
RWStructuredBuffer<uint2> OutMetadata       : register(u3);
RWByteAddressBuffer       OutPayload        : register(u4);
RWByteAddressBuffer       OutStats          : register(u5);
RWTexture3D<float4>       OutDecodedVolume  : register(u6);
RWByteAddressBuffer       OutFitCache       : register(u7);

cbuffer AdaptiveParams : register(b0)
{
    uint3 VolumeResolution;
    uint  BlocksX;

    uint  BlocksY;
    uint  BlocksZ;
    uint  TotalBlocks;
    uint  NumGroups;

    float ErrorThresholdSq;
    float AlphaWeight;
    uint  LossyEmpty;
    float EmptyDensityThreshold;

    uint3 BlockOffset;
    uint  PayloadBaseOffset;

    uint3 FullBlocksDim;
    uint  PadTile1;
};

static const uint kFitCacheStride = 72u;

// Minimal groupshared scratch — ONLY touched by the ~5% complex blocks (CG 3^3 / CG 4^3 / Subdivided)!
// Total: ~5 KiB (32-thread 1-wave -> zero wave-combine arrays needed!)
groupshared float4 gs_hx[8][8][4];
groupshared float4 gs_H[64];
groupshared float4 gs_Y1[64];
groupshared float4 gs_Y2[64];
groupshared float4 gs_Ystar[64];
groupshared uint   gs_cgQ[64];

// Apply separable G on gs_Y1 -> gs_Y2 with 32 threads (1 loop for G=3 K=27, 2 passes for G=4 K=64)
void ApplyG3D_32T(uint gi, uint G, uint K)
{
    GroupMemoryBarrierWithGroupSync();
    for (uint idx = gi; idx < K; idx += 32u)
    {
        uint gx = idx % G, gy = (idx / G) % G, gz = idx / (G * G);
        uint baseZY = (gz * G + gy) * G;
        float4 acc = 0.0f;
        for (uint k = 0; k < G; ++k) acc += ((G == 3u) ? kG_8_3[gx][k] : kG_8_4[gx][k]) * gs_Y1[baseZY + k];
        gs_Y2[idx] = acc;
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint idx = gi; idx < K; idx += 32u)
    {
        uint gx = idx % G, gy = (idx / G) % G, gz = idx / (G * G);
        float4 acc = 0.0f;
        for (uint k = 0; k < G; ++k) acc += ((G == 3u) ? kG_8_3[gy][k] : kG_8_4[gy][k]) * gs_Y2[(gz * G + k) * G + gx];
        gs_Y1[idx] = acc;
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint idx = gi; idx < K; idx += 32u)
    {
        uint gx = idx % G, gy = (idx / G) % G, gz = idx / (G * G);
        float4 acc = 0.0f;
        for (uint k = 0; k < G; ++k) acc += ((G == 3u) ? kG_8_3[gz][k] : kG_8_4[gz][k]) * gs_Y1[(k * G + gy) * G + gx];
        gs_Y2[idx] = acc;
    }
    GroupMemoryBarrierWithGroupSync();
}

// Fit & evaluate CG 3^3 or CG 4^3 in 1 single 32-lane wave (reads L1/L2-hot SourceVolume)
float FitAndEvalCG_32T(
    uint gi, uint3 baseCoord, uint3 maxCoord,
    uint G, float4 mean, float4 span, float scRgba, float4 wVec, float4 sqrtW,
    out uint outEp0, out uint outEp1)
{
    const uint K = G * G * G;

    // 1. X-projection (2 rows per lane -> gs_hx)
    [unroll]
    for (uint r = 0; r < 2u; ++r)
    {
        uint rowIdx = gi * 2u + r;
        uint ly = rowIdx & 7u;
        uint lz = rowIdx >> 3;
        float4 hx[4];
        [unroll] for (uint gx0 = 0; gx0 < 4u; ++gx0) hx[gx0] = 0.0f;
        [unroll]
        for (uint lx = 0; lx < 8u; ++lx)
        {
            float4 v = SourceVolume.Load(int4(min(baseCoord + uint3(lx, ly, lz), maxCoord), 0));
            if (G == 3u)
            {
                hx[0] += v * kW_8_3[lx][0];
                hx[1] += v * kW_8_3[lx][1];
                hx[2] += v * kW_8_3[lx][2];
            }
            else
            {
                hx[0] += v * kW_8_4[lx][0];
                hx[1] += v * kW_8_4[lx][1];
                hx[2] += v * kW_8_4[lx][2];
                hx[3] += v * kW_8_4[lx][3];
            }
        }
        for (uint gx = 0; gx < G; ++gx) gs_hx[lz][ly][gx] = hx[gx];
    }
    GroupMemoryBarrierWithGroupSync();

    // 2. Y+Z projection -> gs_H
    for (uint idx = gi; idx < K; idx += 32u)
    {
        uint gx = idx % G, gy = (idx / G) % G, gz = idx / (G * G);
        float4 accZ = 0.0f;
        [unroll]
        for (uint z = 0; z < 8u; ++z)
        {
            float wz = (G == 3u) ? kW_8_3[z][gz] : kW_8_4[z][gz];
            if (wz != 0.0f)
            {
                float4 accY = 0.0f;
                [unroll]
                for (uint y = 0; y < 8u; ++y)
                {
                    float wy = (G == 3u) ? kW_8_3[y][gy] : kW_8_4[y][gy];
                    if (wy != 0.0f) accY += gs_hx[z][y][gx] * wy;
                }
                accZ += accY * wz;
            }
        }
        gs_H[idx] = accZ;
    }
    GroupMemoryBarrierWithGroupSync();

    // 3. Separable G^-1 -> gs_Ystar
    for (uint idx = gi; idx < K; idx += 32u)
    {
        uint gx = idx % G, gy = (idx / G) % G, gz = idx / (G * G);
        uint baseZY = (gz * G + gy) * G;
        float4 acc = 0.0f;
        for (uint k = 0; k < G; ++k) acc += ((G == 3u) ? kGinv_8_3[gx][k] : kGinv_8_4[gx][k]) * gs_H[baseZY + k];
        gs_Y1[idx] = acc;
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint idx = gi; idx < K; idx += 32u)
    {
        uint gx = idx % G, gy = (idx / G) % G, gz = idx / (G * G);
        float4 acc = 0.0f;
        for (uint k = 0; k < G; ++k) acc += ((G == 3u) ? kGinv_8_3[gy][k] : kGinv_8_4[gy][k]) * gs_Y1[(gz * G + k) * G + gx];
        gs_Y2[idx] = acc;
    }
    GroupMemoryBarrierWithGroupSync();

    // 4. Final Z G^-1 + Zero-Gram Projected Weighted PCA in 1 single wave (0 barriers!)
    float c11[11];
    [unroll] for (uint j = 0; j < 11u; ++j) c11[j] = 0.0f;
    for (uint idx = gi; idx < K; idx += 32u)
    {
        uint gx = idx % G, gy = (idx / G) % G, gz = idx / (G * G);
        float4 acc = 0.0f;
        for (uint k = 0; k < G; ++k) acc += ((G == 3u) ? kGinv_8_3[gz][k] : kGinv_8_4[gz][k]) * gs_Y2[(k * G + gy) * G + gx];
        gs_Ystar[idx] = acc;
        float hsum = (G == 3u)
            ? (kHsum_8_3[gx] * kHsum_8_3[gy] * kHsum_8_3[gz])
            : (kHsum_8_4[gx] * kHsum_8_4[gy] * kHsum_8_4[gz]);
        float4 ycRaw = acc - mean;
        float4 hcRaw = gs_H[idx] - hsum * mean;
        float4 yc = ycRaw * sqrtW;
        float4 hc = hcRaw * sqrtW;
        c11[0] += yc.x * hc.x; c11[1] += yc.x * hc.y; c11[2] += yc.x * hc.z; c11[3] += yc.x * hc.w;
        c11[4] += yc.y * hc.y; c11[5] += yc.y * hc.z; c11[6] += yc.y * hc.w;
        c11[7] += yc.z * hc.z; c11[8] += yc.z * hc.w; c11[9] += yc.w * hc.w;
        c11[10] += dot(ycRaw, hcRaw);
    }

    float tot[11];
    [unroll] for (uint j = 0; j < 11u; ++j) tot[j] = WaveActiveSum(c11[j]);
    float eminRgba = max(0.0f, scRgba - tot[10]);

    float4x4 C;
    C[0] = float4(tot[0], tot[1], tot[2], tot[3]);
    C[1] = float4(tot[1], tot[4], tot[5], tot[6]);
    C[2] = float4(tot[2], tot[5], tot[7], tot[8]);
    C[3] = float4(tot[3], tot[6], tot[8], tot[9]);
    float4 axisW = PrincipalAxis4x4(C, span * sqrtW);

    // 5. Endpoints + Direct P3 projection in 1 single wave (0 barriers!)
    float pMinL = 1e10f, pMaxL = -1e10f;
    for (uint idx = gi; idx < K; idx += 32u)
    {
        float pk = dot((gs_Ystar[idx] - mean) * sqrtW, axisW);
        pMinL = min(pMinL, pk);
        pMaxL = max(pMaxL, pk);
    }
    float pMin = WaveActiveMin(pMinL);
    float pMax = WaveActiveMax(pMaxL);
    float4 axisRaw = axisW / sqrtW;
    outEp0 = PackRGBA8(saturate(mean + pMin * axisRaw));
    outEp1 = PackRGBA8(saturate(mean + pMax * axisRaw));
    float4 q0 = UnpackRGBA8(outEp0);
    float4 q1 = UnpackRGBA8(outEp1);

    float4 dir = q1 - q0;
    float4 dirW = dir * wVec;
    float dir2 = dot(dir, dirW);
    float invD = (dir2 > 1e-8f) ? (1.0f / dir2) : 0.0f;

    for (uint idx = gi; idx < K; idx += 32u)
    {
        float4 myY = gs_Ystar[idx];
        uint q = (uint)round(saturate(dot(myY - q0, dirW) * invD) * 255.0f);
        gs_cgQ[idx] = q;
        gs_Y1[idx] = lerp(q0, q1, (float)q * (1.0f / 255.0f)) - myY;
    }

    // 6. Exact P1 Analytical RGBA MSE in 1 wave!
    ApplyG3D_32T(gi, G, K);
    float exL = 0.0f;
    for (uint idx = gi; idx < K; idx += 32u)
    {
        float4 yq = lerp(q0, q1, (float)gs_cgQ[idx] * (1.0f / 255.0f));
        exL += dot(yq - gs_Ystar[idx], gs_Y2[idx]);
    }
    float ex = max(0.0f, WaveActiveSum(exL));
    return (eminRgba + ex) * (1.0f / (512.0f * 4.0f));
}

// =========================================================================
// Pass 1 (E7): 32-Thread 1-Wave Zero-Spill Classify + P1 + FitCache!
// =========================================================================
[numthreads(32, 1, 1)]
void AdaptiveClassifyOptCS(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    if (gid.x >= BlocksX || gid.y >= BlocksY || gid.z >= BlocksZ)
        return;

    const uint3 baseCoord = gid * 8u;
    const uint3 maxCoord = VolumeResolution - 1u;
    const uint  blockIdx = (gid.z * BlocksY + gid.y) * BlocksX + gid.x;
    const uint  cacheOff = blockIdx * kFitCacheStride;

    const float4 wVec = float4(1.0f, 1.0f, 1.0f, AlphaWeight);
    const float4 sqrtW = float4(1.0f, 1.0f, 1.0f, sqrt(AlphaWeight));
    const float4 kShift = float4(0.5f, 0.5f, 0.5f, 0.5f);
    const float  inv7 = 1.0f / 7.0f;

    // 1. Single X-streaming load (2 rows = 16 voxels/lane) — ZERO vRow[] register spill!
    float4 lSum = 0.0f;
    float4 lMin = float4(1e10f, 1e10f, 1e10f, 1e10f);
    float4 lMax = float4(-1e10f, -1e10f, -1e10f, -1e10f);
    float  lSumSqRgba = 0.0f;
    float4 lH2[8];
    [unroll] for (uint k = 0; k < 8u; ++k) lH2[k] = 0.0f;

    [unroll]
    for (uint r = 0; r < 2u; ++r)
    {
        uint rowIdx = gi * 2u + r;
        uint ly = rowIdx & 7u;
        uint lz = rowIdx >> 3;

        float4 hx0 = 0.0f, hx1 = 0.0f;
        [unroll]
        for (uint lx = 0; lx < 8u; ++lx)
        {
            float4 v = SourceVolume.Load(int4(min(baseCoord + uint3(lx, ly, lz), maxCoord), 0));
            lSum += v;
            lMin = min(lMin, v);
            lMax = max(lMax, v);
            float4 vs = v - kShift;
            lSumSqRgba += dot(vs, vs);
            float wx1 = (float)lx * inv7;
            hx0 += v * (1.0f - wx1);
            hx1 += v * wx1;
        }

        float wy1 = (float)ly * inv7, wy0 = 1.0f - wy1;
        float wz1 = (float)lz * inv7, wz0 = 1.0f - wz1;
        float w00 = wy0 * wz0, w10 = wy1 * wz0, w01 = wy0 * wz1, w11 = wy1 * wz1;
        lH2[0] += hx0 * w00; lH2[1] += hx1 * w00;
        lH2[2] += hx0 * w10; lH2[3] += hx1 * w10;
        lH2[4] += hx0 * w01; lH2[5] += hx1 * w01;
        lH2[6] += hx0 * w11; lH2[7] += hx1 * w11;
    }

    // Fast Wave-uniform Empty/Constant check BEFORE reducing H2 (skips 32 wave shuffles on ~65% of blocks!)
    float4 mn = WaveActiveMin(lMin);
    float4 mx = WaveActiveMax(lMax);
    bool isEmpty = (LossyEmpty == 0u)
        ? (max(max(mx.r, mx.g), max(mx.b, mx.a)) <= 1e-6f)
        : (mx.a <= EmptyDensityThreshold);

    if (isEmpty)
    {
        if (gi == 0u)
        {
            OutBlockModes[blockIdx] = 0u;
            OutBlockSizes[blockIdx] = 0u;
            uint dummy;
            OutStats.InterlockedAdd(4u * 4u, 1u, dummy);
        }
        return; // ZERO barriers, ZERO groupshared, ZERO H2 shuffles!
    }

    float4 totSum = WaveActiveSum(lSum);
    float  totSq  = WaveActiveSum(lSumSqRgba);
    float4 mean   = totSum * (1.0f / 512.0f);
    float4 meanS  = mean - kShift;
    float  scRgba = max(0.0f, totSq - 512.0f * dot(meanS, meanS));
    float4 span   = mx - mn;

    // Mode 1: Exact analytical Constant RGBA8 MSE (0 barriers, 0 H2 shuffles!)
    uint constPacked = PackRGBA8(mean);
    float4 qMean = UnpackRGBA8(constPacked);
    float4 dm = qMean - mean;
    float constMse = (scRgba + 512.0f * dot(dm, dm)) * (1.0f / (512.0f * 4.0f));
    if (dot(span, span) < 1e-10f || constMse <= ErrorThresholdSq)
    {
        if (gi == 0u)
        {
            OutFitCache.Store(cacheOff, constPacked);
            OutBlockModes[blockIdx] = 1u;
            OutBlockSizes[blockIdx] = 4u;
            uint dummy;
            OutStats.InterlockedAdd(4u, 4u, dummy);
            OutStats.InterlockedAdd(5u * 4u, 1u, dummy);
        }
        return; // ZERO barriers!
    }

    // Mode 2: CG 2^3 (16B) solved & analytically verified IN 1 WAVE (ZERO barriers!)
    float4 H2[8];
    [unroll] for (uint k = 0; k < 8u; ++k) H2[k] = WaveActiveSum(lH2[k]);

    uint cg2Pass = 0u;
    if (gi == 0u)
    {
        float4 Y2[8];
        [unroll] for (uint k = 0; k < 8u; ++k) Y2[k] = H2[k];
        ApplySym2x2x2_Float4(Y2, kGinv_8_2[0][0], kGinv_8_2[0][1]);

        float projRgba = 0.0f;
        [unroll] for (uint k = 0; k < 8u; ++k) projRgba += dot(Y2[k] - mean, H2[k] - 64.0f * mean);
        float emin2 = max(0.0f, scRgba - projRgba);

        float4 axisW = ProjectedWeightedPCA_FromHY_2x2x2(Y2, H2, mean, sqrtW, 64.0f, span * sqrtW);
        float pMin = 1e10f, pMax = -1e10f;
        [unroll]
        for (uint k = 0; k < 8u; ++k)
        {
            float pk = dot((Y2[k] - mean) * sqrtW, axisW);
            pMin = min(pMin, pk); pMax = max(pMax, pk);
        }
        float4 axisRaw = axisW / sqrtW;
        uint ep0P = PackRGBA8(saturate(mean + pMin * axisRaw));
        uint ep1P = PackRGBA8(saturate(mean + pMax * axisRaw));
        float4 q0 = UnpackRGBA8(ep0P);
        float4 q1 = UnpackRGBA8(ep1P);

        float4 dir = q1 - q0;
        float4 dirW = dir * wVec;
        float dir2 = dot(dir, dirW);
        uint cgQ2[8] = { 0,0,0,0,0,0,0,0 };
        if (dir2 > 1e-8f)
        {
            float invD = 1.0f / dir2;
            [unroll]
            for (uint k = 0; k < 8u; ++k)
                cgQ2[k] = (uint)round(saturate(dot(Y2[k] - q0, dirW) * invD) * 255.0f);
        }

        float exRgba = EvalAnalyticalExcessSSE_2x2x2(Y2, q0, q1, cgQ2, float4(1,1,1,1), kG_8_2[0][0], kG_8_2[0][1]);
        float mse2 = (emin2 + exRgba) * (1.0f / (512.0f * 4.0f));

        if (mse2 <= ErrorThresholdSq)
        {
            cg2Pass = 1u;
            uint w0 = cgQ2[0] | (cgQ2[1] << 8) | (cgQ2[2] << 16) | (cgQ2[3] << 24);
            uint w1 = cgQ2[4] | (cgQ2[5] << 8) | (cgQ2[6] << 16) | (cgQ2[7] << 24);
            OutFitCache.Store4(cacheOff, uint4(ep0P, ep1P, w0, w1));
            OutBlockModes[blockIdx] = 2u;
            OutBlockSizes[blockIdx] = 16u;
            uint dummy;
            OutStats.InterlockedAdd(4u, 16u, dummy);
            OutStats.InterlockedAdd(6u * 4u, 1u, dummy);
        }
    }
    if (WaveReadLaneFirst(cg2Pass) != 0u)
        return; // ZERO barriers for ~95% of all blocks!

    // Complex blocks (~5%): Evaluate CG 3^3 -> CG 4^3 -> Subdivided 4^3 -> Raw
    uint ep0 = 0u, ep1 = 0u;
    float mse3 = FitAndEvalCG_32T(gi, baseCoord, maxCoord, 3u, mean, span, scRgba, wVec, sqrtW, ep0, ep1);
    if (mse3 <= ErrorThresholdSq)
    {
        if (gi == 0u)
        {
            OutFitCache.Store2(cacheOff, uint2(ep0, ep1));
            OutBlockModes[blockIdx] = 3u;
            OutBlockSizes[blockIdx] = 36u;
            uint dummy;
            OutStats.InterlockedAdd(4u, 35u, dummy);
            OutStats.InterlockedAdd(7u * 4u, 1u, dummy);
        }
        if (gi < 7u)
        {
            uint i = gi * 4u;
            uint b0 = gs_cgQ[i];
            uint b1 = (i + 1u < 27u) ? gs_cgQ[i + 1u] : 0u;
            uint b2 = (i + 2u < 27u) ? gs_cgQ[i + 2u] : 0u;
            uint b3 = (i + 3u < 27u) ? gs_cgQ[i + 3u] : 0u;
            OutFitCache.Store(cacheOff + 8u + gi * 4u, b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
        return;
    }

    float mse4 = FitAndEvalCG_32T(gi, baseCoord, maxCoord, 4u, mean, span, scRgba, wVec, sqrtW, ep0, ep1);
    if (mse4 <= ErrorThresholdSq)
    {
        if (gi == 0u)
        {
            OutFitCache.Store2(cacheOff, uint2(ep0, ep1));
            OutBlockModes[blockIdx] = 4u;
            OutBlockSizes[blockIdx] = 72u;
            uint dummy;
            OutStats.InterlockedAdd(4u, 72u, dummy);
            OutStats.InterlockedAdd(8u * 4u, 1u, dummy);
        }
        if (gi < 16u)
        {
            uint i = gi * 4u;
            uint packed = gs_cgQ[i] | (gs_cgQ[i + 1u] << 8) | (gs_cgQ[i + 2u] << 16) | (gs_cgQ[i + 3u] << 24);
            OutFitCache.Store(cacheOff + 8u + gi * 4u, packed);
        }
        return;
    }

    // Mode 5 (Subdivided VBC3D 4^3) vs Mode 6 (Raw RGBA8)
    float subSq = 0.0f;
    if (gi < 8u)
    {
        uint3 sub = uint3(gi & 1u, (gi >> 1) & 1u, (gi >> 2) & 1u);
        uint3 subBase = baseCoord + sub * 4u;
        float4 sMin = 1.0f, sMax = 0.0f;
        float4 sv[64];
        [unroll]
        for (uint z = 0; z < 4u; ++z)
            [unroll]
            for (uint y = 0; y < 4u; ++y)
                [unroll]
                for (uint x = 0; x < 4u; ++x)
                {
                    uint li = (z << 4) | (y << 2) | x;
                    float4 v = SourceVolume.Load(int4(min(subBase + uint3(x, y, z), maxCoord), 0));
                    sv[li] = v; sMin = min(sMin, v); sMax = max(sMax, v);
                }
        float4 q0 = UnpackRGBA8(PackRGBA8(sMin));
        float4 q1 = UnpackRGBA8(PackRGBA8(sMax));
        float4 dir = q1 - q0;
        float denom = dot(dir, dir);
        float invD = (denom > 1e-10f) ? (1.0f / denom) : 0.0f;
        [unroll]
        for (uint i = 0; i < 64u; ++i)
        {
            float t = (denom > 1e-10f) ? saturate(dot(sv[i] - q0, dir) * invD) : 0.0f;
            uint q = (uint)round(t * 7.0f);
            float4 d = lerp(q0, q1, (float)q * (1.0f / 7.0f)) - sv[i];
            subSq += dot(d, d) * 0.25f;
        }
    }
    float totSubSq = WaveActiveSum(subSq);
    if (gi == 0u)
    {
        uint m = ((totSubSq * (1.0f / 512.0f)) <= ErrorThresholdSq * 1.5f) ? 5u : 6u;
        uint bytes = (m == 5u) ? 256u : 2048u;
        OutBlockModes[blockIdx] = m;
        OutBlockSizes[blockIdx] = bytes;
        uint dummy;
        OutStats.InterlockedAdd(4u, bytes, dummy);
        OutStats.InterlockedAdd((4u + m) * 4u, 1u, dummy);
    }
}

// =========================================================================
// Pass 5 (E7): 32-Thread 1-Wave Zero-Recompute FitCache Packer!
// =========================================================================
[numthreads(32, 1, 1)]
void AdaptivePackOptCS(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    if (gid.x >= BlocksX || gid.y >= BlocksY || gid.z >= BlocksZ)
        return;

    const uint3 outDim = (FullBlocksDim.x > 0u) ? FullBlocksDim : uint3(BlocksX, BlocksY, BlocksZ);
    const uint3 outCoord = gid + BlockOffset;
    const uint  localBlockIdx = (gid.z * BlocksY + gid.y) * BlocksX + gid.x;
    const uint  globalBlockIdx = (outCoord.z * outDim.y + outCoord.y) * outDim.x + outCoord.x;
    const uint2 meta = InMetadata[globalBlockIdx];
    const uint  byteOff = meta.x;
    const uint  mode = meta.y;

    if (mode == 0u)
        return;

    const uint cacheOff = localBlockIdx * kFitCacheStride;
    if (mode == 1u)
    {
        if (gi == 0u) OutPayload.Store(byteOff, InFitCache.Load(cacheOff));
        return;
    }
    if (mode == 2u)
    {
        if (gi == 0u) OutPayload.Store4(byteOff, InFitCache.Load4(cacheOff));
        return;
    }
    if (mode == 3u)
    {
        if (gi < 9u) OutPayload.Store(byteOff + gi * 4u, InFitCache.Load(cacheOff + gi * 4u));
        return;
    }
    if (mode == 4u)
    {
        if (gi < 18u) OutPayload.Store(byteOff + gi * 4u, InFitCache.Load(cacheOff + gi * 4u));
        return;
    }

    const uint3 baseCoord = gid * 8u;
    const uint3 maxCoord = VolumeResolution - 1u;

    if (mode == 6u)
    {
        [unroll]
        for (uint r = 0; r < 2u; ++r)
        {
            uint rowIdx = gi * 2u + r;
            uint ly = rowIdx & 7u;
            uint lz = rowIdx >> 3;
            [unroll]
            for (uint lx = 0; lx < 8u; ++lx)
            {
                uint li = (lz << 6) | (ly << 3) | lx;
                float4 v = SourceVolume.Load(int4(min(baseCoord + uint3(lx, ly, lz), maxCoord), 0));
                OutPayload.Store(byteOff + li * 4u, PackRGBA8(v));
            }
        }
        return;
    }

    // Mode 5: Subdivided VBC3D 4^3 (8 x 32B = 256B)
    if (gi < 8u)
    {
        uint3 sub = uint3(gi & 1u, (gi >> 1) & 1u, (gi >> 2) & 1u);
        uint3 subBase = baseCoord + sub * 4u;
        float4 wVec = float4(1.0f, 1.0f, 1.0f, AlphaWeight);
        float4 sqrtW = float4(1.0f, 1.0f, 1.0f, sqrt(AlphaWeight));

        float4 sv[64];
        float4 mean = 0.0f, mn = 1.0f, mx = 0.0f;
        [unroll]
        for (uint z = 0; z < 4u; ++z)
            [unroll]
            for (uint y = 0; y < 4u; ++y)
                [unroll]
                for (uint x = 0; x < 4u; ++x)
                {
                    uint li = (z << 4) | (y << 2) | x;
                    float4 v = SourceVolume.Load(int4(min(subBase + uint3(x, y, z), maxCoord), 0));
                    sv[li] = v; mean += v; mn = min(mn, v); mx = max(mx, v);
                }
        mean *= (1.0f / 64.0f);

        float4x4 C = (float4x4)0;
        [unroll]
        for (uint i = 0; i < 64u; ++i)
        {
            float4 d = (sv[i] - mean) * sqrtW;
            C[0] += d.x * d; C[1] += d.y * d; C[2] += d.z * d; C[3] += d.w * d;
        }
        float4 axisW = PrincipalAxis4x4(C, (mx - mn) * sqrtW);
        float pMin = 1e10f, pMax = -1e10f;
        [unroll]
        for (uint i = 0; i < 64u; ++i)
        {
            float p = dot((sv[i] - mean) * sqrtW, axisW);
            pMin = min(pMin, p); pMax = max(pMax, p);
        }
        float4 axisRaw = axisW / sqrtW;
        uint ep0P = PackRGBA8(saturate(mean + pMin * axisRaw));
        uint ep1P = PackRGBA8(saturate(mean + pMax * axisRaw));
        float4 q0 = UnpackRGBA8(ep0P);
        float4 q1 = UnpackRGBA8(ep1P);
        float4 dir = q1 - q0;
        float4 dirW = dir * wVec;
        float dir2 = dot(dir, dirW);
        float invD = (dir2 > 1e-8f) ? (1.0f / dir2) : 0.0f;

        uint words[6] = { 0, 0, 0, 0, 0, 0 };
        [unroll]
        for (uint i = 0; i < 64u; ++i)
        {
            uint q = (dir2 > 1e-8f) ? (uint)round(saturate(dot(sv[i] - q0, dirW) * invD) * 7.0f) : 0u;
            uint bp = i * 3u;
            uint wIdx = bp >> 5;
            uint sh = bp & 31u;
            words[wIdx] |= (q << sh);
            if (sh > 29u) words[wIdx + 1u] |= (q >> (32u - sh));
        }

        uint subOff = byteOff + gi * 32u;
        OutPayload.Store2(subOff, uint2(ep0P, ep1P));
        OutPayload.Store4(subOff + 8u, uint4(words[0], words[1], words[2], words[3]));
        OutPayload.Store2(subOff + 24u, uint2(words[4], words[5]));
    }
}
