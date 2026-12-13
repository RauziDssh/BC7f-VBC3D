// Unified Volume Sampling Abstraction for M0..M12
// Optimized for SIMT warp execution:
// - Minimal VGPR cache (blockIdx + packed uint endpoints)
// - M5: Scalar Index Interpolation Fast Path + ILP=8 Lean Slow Path (24 uint loads vs M4's 64!)
// - M8/M11 (CG 2^3): 1-Block Cached Fast Path + Branchless 2-Block Face Path + Compact Edge Fallback
// - M9/M10 (CG 4^3/3^3): 1-Block Cached Fast Path + Branchless 2-Block Face Path + Compact Edge Fallback

#ifndef RVC_VOLUME_SAMPLING_HLSLI
#define RVC_VOLUME_SAMPLING_HLSLI

#include "VBC3DExtCommon.hlsli"

#ifndef SAMPLE_MODE
#define SAMPLE_MODE 0
#endif

#if SAMPLE_MODE == 0
Texture3D<float4> g_VolumeTex3D : register(t0);
#elif SAMPLE_MODE == 1
Texture2DArray<float4> g_VolumeTex2DArray : register(t0);
#elif SAMPLE_MODE == 2 || SAMPLE_MODE == 3
StructuredBuffer<VBC3DBlock> g_VBC3DBlocks : register(t0);
#elif SAMPLE_MODE >= 4 && SAMPLE_MODE <= 9
ByteAddressBuffer g_ExtBlocks : register(t0);
#elif SAMPLE_MODE == 10
ByteAddressBuffer g_AdaptivePayload : register(t0);
StructuredBuffer<uint2> g_AdaptiveMeta : register(t6);
#endif

SamplerState g_LinearClampSampler : register(s0);

struct RayBlockCache
{
    uint  blockIdx;
    uint  ep0p;
    uint  ep1p;
#if SAMPLE_MODE == 5 || SAMPLE_MODE == 6 || SAMPLE_MODE == 9
    uint2 w01;
#elif SAMPLE_MODE == 10
    uint2 w01;
    uint  metaMode;
    uint  metaOff;
#endif
    uint  fastHits;
    uint  slowHits;
    uint  cacheHits;
    uint  totalLookups;
};

RayBlockCache InitRayBlockCache()
{
    RayBlockCache c = (RayBlockCache)0;
    c.blockIdx = 0xFFFFFFFFu;
    return c;
}

#if SAMPLE_MODE == 4
uint Load2BitIdxL1(uint blockIdx, uint localIdx)
{
    uint word = g_ExtBlocks.Load(blockIdx * 24u + 8u + (localIdx >> 4) * 4u);
    return (word >> ((localIdx & 15u) * 2u)) & 3u;
}
#endif

#if SAMPLE_MODE == 5
uint Get1BitIdxReg(uint2 w01, uint localIdx)
{
    uint cur = (localIdx < 32u) ? w01.x : w01.y;
    return (cur >> (localIdx & 31u)) & 1u;
}
#endif

// =========================================================================
// Unified SampleVolumeCached
// optFlags bits: 0=FastPathScalarInterp, 1=BlockCache, 2=BulkLoad, 3=WaveShare, 4=DebugCounters
// =========================================================================
float4 SampleVolumeCached(
    float3 uvw,
    uint3 volumeRes,
    uint3 blocksDim,
    float2 uvScale,
    uint blockStrideBytes,
    uint optFlags,
    inout RayBlockCache cache)
{
    float3 clampedUvw = saturate(uvw);

#if SAMPLE_MODE == 0
    float3 scaledUvw = float3(clampedUvw.xy * uvScale, clampedUvw.z);
    return g_VolumeTex3D.SampleLevel(g_LinearClampSampler, scaledUvw, 0.0);

#elif SAMPLE_MODE == 1
    float2 uv = clampedUvw.xy * uvScale;
    float zCoord = clampedUvw.z * (float)volumeRes.z - 0.5;
    float zClamped = clamp(zCoord, 0.0, (float)(volumeRes.z - 1u));
    float z0 = floor(zClamped);
    float z1 = min(z0 + 1.0, (float)(volumeRes.z - 1u));
    float fz = zClamped - z0;
    float4 s0 = g_VolumeTex2DArray.SampleLevel(g_LinearClampSampler, float3(uv, z0), 0.0);
    float4 s1 = g_VolumeTex2DArray.SampleLevel(g_LinearClampSampler, float3(uv, z1), 0.0);
    return lerp(s0, s1, fz);

#elif SAMPLE_MODE == 2
    // M4 VBC3D Direct Original — PRESERVED UNMODIFIED per Spec Section 3.4 & 13
    float3 p = clampedUvw * float3(volumeRes) - 0.5;
    float3 pClamped = clamp(p, 0.0, float3(volumeRes - 1u));
    uint3 i0 = (uint3)floor(pClamped);
    uint3 i1 = min(i0 + 1u, volumeRes - 1u);
    float3 f = pClamped - float3(i0);

    float4 c000 = DecodeVBC3DVoxel(g_VBC3DBlocks, uint3(i0.x, i0.y, i0.z), volumeRes, blocksDim);
    float4 c100 = DecodeVBC3DVoxel(g_VBC3DBlocks, uint3(i1.x, i0.y, i0.z), volumeRes, blocksDim);
    float4 c010 = DecodeVBC3DVoxel(g_VBC3DBlocks, uint3(i0.x, i1.y, i0.z), volumeRes, blocksDim);
    float4 c110 = DecodeVBC3DVoxel(g_VBC3DBlocks, uint3(i1.x, i1.y, i0.z), volumeRes, blocksDim);
    float4 c001 = DecodeVBC3DVoxel(g_VBC3DBlocks, uint3(i0.x, i0.y, i1.z), volumeRes, blocksDim);
    float4 c101 = DecodeVBC3DVoxel(g_VBC3DBlocks, uint3(i1.x, i0.y, i1.z), volumeRes, blocksDim);
    float4 c011 = DecodeVBC3DVoxel(g_VBC3DBlocks, uint3(i0.x, i1.y, i1.z), volumeRes, blocksDim);
    float4 c111 = DecodeVBC3DVoxel(g_VBC3DBlocks, uint3(i1.x, i1.y, i1.z), volumeRes, blocksDim);

    float4 c00 = lerp(c000, c100, f.x);
    float4 c10 = lerp(c010, c110, f.x);
    float4 c01 = lerp(c001, c101, f.x);
    float4 c11 = lerp(c011, c111, f.x);
    float4 c0  = lerp(c00, c10, f.y);
    float4 c1  = lerp(c01, c11, f.y);
    return lerp(c0, c1, f.z);

#elif SAMPLE_MODE == 3
    // M5 VBC3D Direct Optimized:
    // - Fast Path (Scalar Index Interpolation): 1 block load + 8 scalar 3-bit extracts + 1 float4 lerp
    // - Per-ray Block Cache (3 VGPRs, zero spill) + optional WaveReadLaneFirst uniform broadcast
    // - Slow Path: coalesced VBC3DBlock decode (identical math to M4)
    float3 p = clampedUvw * float3(volumeRes) - 0.5;
    float3 pClamped = clamp(p, 0.0, float3(volumeRes - 1u));
    uint3 i0 = (uint3)floor(pClamped);
    uint3 i1 = min(i0 + 1u, volumeRes - 1u);
    float3 f = pClamped - float3(i0);

    uint3 b0 = i0 >> 2;
    uint3 b1 = i1 >> 2;
    bool laneFast = ((optFlags & 1u) != 0u) && all(b0 == b1);
    bool useCache = (optFlags & 2u) != 0u;
    bool useWave = (optFlags & 8u) != 0u;
    bool countDbg = (optFlags & 16u) != 0u;

    if (laneFast)
    {
        uint blockIdx = (b0.z * blocksDim.y + b0.y) * blocksDim.x + b0.x;
        if (countDbg) { cache.fastHits++; cache.totalLookups++; }

        VBC3DBlock blk;
        if (useWave && WaveActiveAllEqual(blockIdx))
        {
            uint uniformIdx = WaveReadLaneFirst(blockIdx);
            blk = g_VBC3DBlocks[uniformIdx];
            if (useCache)
            {
                if (blockIdx == cache.blockIdx && countDbg) cache.cacheHits++;
                cache.blockIdx = blockIdx;
                cache.ep0p = blk.Endpoint0;
                cache.ep1p = blk.Endpoint1;
            }
        }
        else
        {
            blk = g_VBC3DBlocks[blockIdx];
            if (useCache)
            {
                if (blockIdx != cache.blockIdx)
                {
                    cache.blockIdx = blockIdx;
                    cache.ep0p = blk.Endpoint0;
                    cache.ep1p = blk.Endpoint1;
                }
                else if (countDbg)
                {
                    cache.cacheHits++;
                }
            }
            else
            {
                cache.ep0p = blk.Endpoint0;
                cache.ep1p = blk.Endpoint1;
            }
        }

        uint3 l0 = i0 & 3u, l1 = i1 & 3u;
        uint z0 = l0.z << 4, z1 = l1.z << 4, y0 = l0.y << 2, y1 = l1.y << 2;
        float s00 = lerp((float)VBC3DGetIndex(blk, z0|y0|l0.x), (float)VBC3DGetIndex(blk, z0|y0|l1.x), f.x);
        float s10 = lerp((float)VBC3DGetIndex(blk, z0|y1|l0.x), (float)VBC3DGetIndex(blk, z0|y1|l1.x), f.x);
        float s01 = lerp((float)VBC3DGetIndex(blk, z1|y0|l0.x), (float)VBC3DGetIndex(blk, z1|y0|l1.x), f.x);
        float s11 = lerp((float)VBC3DGetIndex(blk, z1|y1|l0.x), (float)VBC3DGetIndex(blk, z1|y1|l1.x), f.x);
        float sIdx = lerp(lerp(s00, s10, f.y), lerp(s01, s11, f.y), f.z);
        return lerp(UnpackRGBA8(cache.ep0p), UnpackRGBA8(cache.ep1p), sIdx * (1.0f / 7.0f));
    }

    if (countDbg) cache.slowHits++;
    float4 c00 = lerp(DecodeVBC3DVoxel(g_VBC3DBlocks, uint3(i0.x,i0.y,i0.z), volumeRes, blocksDim), DecodeVBC3DVoxel(g_VBC3DBlocks, uint3(i1.x,i0.y,i0.z), volumeRes, blocksDim), f.x);
    float4 c10 = lerp(DecodeVBC3DVoxel(g_VBC3DBlocks, uint3(i0.x,i1.y,i0.z), volumeRes, blocksDim), DecodeVBC3DVoxel(g_VBC3DBlocks, uint3(i1.x,i1.y,i0.z), volumeRes, blocksDim), f.x);
    float4 c01 = lerp(DecodeVBC3DVoxel(g_VBC3DBlocks, uint3(i0.x,i0.y,i1.z), volumeRes, blocksDim), DecodeVBC3DVoxel(g_VBC3DBlocks, uint3(i1.x,i0.y,i1.z), volumeRes, blocksDim), f.x);
    float4 c11 = lerp(DecodeVBC3DVoxel(g_VBC3DBlocks, uint3(i0.x,i1.y,i1.z), volumeRes, blocksDim), DecodeVBC3DVoxel(g_VBC3DBlocks, uint3(i1.x,i1.y,i1.z), volumeRes, blocksDim), f.x);
    return lerp(lerp(c00, c10, f.y), lerp(c01, c11, f.y), f.z);

#elif SAMPLE_MODE == 4
    // M6 VBC3D 4^3 / 2-bit Direct
    float3 p = clampedUvw * float3(volumeRes) - 0.5;
    float3 pClamped = clamp(p, 0.0, float3(volumeRes - 1u));
    uint3 i0 = (uint3)floor(pClamped);
    uint3 i1 = min(i0 + 1u, volumeRes - 1u);
    float3 f = pClamped - float3(i0);
    uint3 b0 = i0 >> 2;
    uint3 b1 = i1 >> 2;
    bool countDbg = (optFlags & 16u) != 0u;

    if (all(b0 == b1))
    {
        uint blockIdx = (b0.z * blocksDim.y + b0.y) * blocksDim.x + b0.x;
        if (countDbg) { cache.fastHits++; cache.totalLookups++; }
        if (blockIdx != cache.blockIdx)
        {
            uint2 eps = g_ExtBlocks.Load2(blockIdx * 24u);
            cache.blockIdx = blockIdx;
            cache.ep0p = eps.x; cache.ep1p = eps.y;
        }
        else if (countDbg) cache.cacheHits++;

        uint3 l0 = i0 & 3u, l1 = i1 & 3u;
        uint z0 = l0.z << 4, z1 = l1.z << 4, y0 = l0.y << 2, y1 = l1.y << 2;
        float s00 = lerp((float)Load2BitIdxL1(blockIdx, z0|y0|l0.x), (float)Load2BitIdxL1(blockIdx, z0|y0|l1.x), f.x);
        float s10 = lerp((float)Load2BitIdxL1(blockIdx, z0|y1|l0.x), (float)Load2BitIdxL1(blockIdx, z0|y1|l1.x), f.x);
        float s01 = lerp((float)Load2BitIdxL1(blockIdx, z1|y0|l0.x), (float)Load2BitIdxL1(blockIdx, z1|y0|l1.x), f.x);
        float s11 = lerp((float)Load2BitIdxL1(blockIdx, z1|y1|l0.x), (float)Load2BitIdxL1(blockIdx, z1|y1|l1.x), f.x);
        float sIdx = lerp(lerp(s00, s10, f.y), lerp(s01, s11, f.y), f.z);
        return lerp(UnpackRGBA8(cache.ep0p), UnpackRGBA8(cache.ep1p), sIdx * (1.0f / 3.0f));
    }
    if (countDbg) cache.slowHits++;
    float4 c00 = lerp(DecodeVBC3D2BitVoxel(g_ExtBlocks, uint3(i0.x,i0.y,i0.z), volumeRes, blocksDim), DecodeVBC3D2BitVoxel(g_ExtBlocks, uint3(i1.x,i0.y,i0.z), volumeRes, blocksDim), f.x);
    float4 c10 = lerp(DecodeVBC3D2BitVoxel(g_ExtBlocks, uint3(i0.x,i1.y,i0.z), volumeRes, blocksDim), DecodeVBC3D2BitVoxel(g_ExtBlocks, uint3(i1.x,i1.y,i0.z), volumeRes, blocksDim), f.x);
    float4 c01 = lerp(DecodeVBC3D2BitVoxel(g_ExtBlocks, uint3(i0.x,i0.y,i1.z), volumeRes, blocksDim), DecodeVBC3D2BitVoxel(g_ExtBlocks, uint3(i1.x,i0.y,i1.z), volumeRes, blocksDim), f.x);
    float4 c11 = lerp(DecodeVBC3D2BitVoxel(g_ExtBlocks, uint3(i0.x,i1.y,i1.z), volumeRes, blocksDim), DecodeVBC3D2BitVoxel(g_ExtBlocks, uint3(i1.x,i1.y,i1.z), volumeRes, blocksDim), f.x);
    return lerp(lerp(c00, c10, f.y), lerp(c01, c11, f.y), f.z);

#elif SAMPLE_MODE == 5
    // M7 VBC3D 4^3 / 1-bit Direct
    float3 p = clampedUvw * float3(volumeRes) - 0.5;
    float3 pClamped = clamp(p, 0.0, float3(volumeRes - 1u));
    uint3 i0 = (uint3)floor(pClamped);
    uint3 i1 = min(i0 + 1u, volumeRes - 1u);
    float3 f = pClamped - float3(i0);
    uint3 b0 = i0 >> 2;
    uint3 b1 = i1 >> 2;
    bool countDbg = (optFlags & 16u) != 0u;

    if (all(b0 == b1))
    {
        uint blockIdx = (b0.z * blocksDim.y + b0.y) * blocksDim.x + b0.x;
        if (countDbg) { cache.fastHits++; cache.totalLookups++; }
        if (blockIdx != cache.blockIdx)
        {
            uint4 blk = g_ExtBlocks.Load4(blockIdx * 16u);
            cache.blockIdx = blockIdx;
            cache.ep0p = blk.x; cache.ep1p = blk.y; cache.w01 = blk.zw;
        }
        else if (countDbg) cache.cacheHits++;

        uint3 l0 = i0 & 3u, l1 = i1 & 3u;
        uint z0 = l0.z << 4, z1 = l1.z << 4, y0 = l0.y << 2, y1 = l1.y << 2;
        float s00 = lerp((float)Get1BitIdxReg(cache.w01, z0|y0|l0.x), (float)Get1BitIdxReg(cache.w01, z0|y0|l1.x), f.x);
        float s10 = lerp((float)Get1BitIdxReg(cache.w01, z0|y1|l0.x), (float)Get1BitIdxReg(cache.w01, z0|y1|l1.x), f.x);
        float s01 = lerp((float)Get1BitIdxReg(cache.w01, z1|y0|l0.x), (float)Get1BitIdxReg(cache.w01, z1|y0|l1.x), f.x);
        float s11 = lerp((float)Get1BitIdxReg(cache.w01, z1|y1|l0.x), (float)Get1BitIdxReg(cache.w01, z1|y1|l1.x), f.x);
        float sIdx = lerp(lerp(s00, s10, f.y), lerp(s01, s11, f.y), f.z);
        return lerp(UnpackRGBA8(cache.ep0p), UnpackRGBA8(cache.ep1p), sIdx);
    }
    if (countDbg) cache.slowHits++;
    float4 c00 = lerp(DecodeVBC3D1BitVoxel(g_ExtBlocks, uint3(i0.x,i0.y,i0.z), volumeRes, blocksDim), DecodeVBC3D1BitVoxel(g_ExtBlocks, uint3(i1.x,i0.y,i0.z), volumeRes, blocksDim), f.x);
    float4 c10 = lerp(DecodeVBC3D1BitVoxel(g_ExtBlocks, uint3(i0.x,i1.y,i0.z), volumeRes, blocksDim), DecodeVBC3D1BitVoxel(g_ExtBlocks, uint3(i1.x,i1.y,i0.z), volumeRes, blocksDim), f.x);
    float4 c01 = lerp(DecodeVBC3D1BitVoxel(g_ExtBlocks, uint3(i0.x,i0.y,i1.z), volumeRes, blocksDim), DecodeVBC3D1BitVoxel(g_ExtBlocks, uint3(i1.x,i0.y,i1.z), volumeRes, blocksDim), f.x);
    float4 c11 = lerp(DecodeVBC3D1BitVoxel(g_ExtBlocks, uint3(i0.x,i1.y,i1.z), volumeRes, blocksDim), DecodeVBC3D1BitVoxel(g_ExtBlocks, uint3(i1.x,i1.y,i1.z), volumeRes, blocksDim), f.x);
    return lerp(lerp(c00, c10, f.y), lerp(c01, c11, f.y), f.z);

#elif SAMPLE_MODE == 6 || SAMPLE_MODE == 9
    // M8 (4^3/2^3) & M11 (8^3/2^3) Control Grid Direct:
    // Unified branchless 0-or-1 boundary path (handles 95.4% of 8^3 steps in ONE path with ZERO interior/face divergence!)
    static const uint kB = (SAMPLE_MODE == 6) ? 4u : 8u;
    static const uint kShift = (SAMPLE_MODE == 6) ? 2u : 3u;
    static const float kInvBm1 = (SAMPLE_MODE == 6) ? (1.0f / 3.0f) : (1.0f / 7.0f);

    float3 p = clampedUvw * float3(volumeRes) - 0.5;
    float3 pClamped = clamp(p, 0.0, float3(volumeRes - 1u));
    uint3 i0 = (uint3)floor(pClamped);
    uint3 i1 = min(i0 + 1u, volumeRes - 1u);
    float3 f = pClamped - float3(i0);
    uint3 b0 = i0 >> kShift;
    uint3 b1 = i1 >> kShift;
    uint3 diffB = b1 - b0;
    uint crossCount = diffB.x + diffB.y + diffB.z;
    bool countDbg = (optFlags & 16u) != 0u;

    if (countDbg)
    {
        if (crossCount == 0u) cache.fastHits++; else cache.slowHits++;
    }

    if (crossCount <= 1u)
    {
        uint blockIdx = (b0.z * blocksDim.y + b0.y) * blocksDim.x + b0.x;
        if (countDbg) cache.totalLookups++;
        if (blockIdx != cache.blockIdx)
        {
            uint4 blk = g_ExtBlocks.Load4(blockIdx * 16u);
            cache.blockIdx = blockIdx;
            cache.ep0p = blk.x; cache.ep1p = blk.y; cache.w01 = blk.zw;
        }
        else if (countDbg) cache.cacheHits++;

        float3 isCross = float3(diffB);
        float3 uvwBase = (pClamped - float3(b0 * kB)) * kInvBm1;
        float3 uvwA = lerp(uvwBase, 1.0.xxx, isCross);
        float4 colA = lerp(UnpackRGBA8(cache.ep0p), UnpackRGBA8(cache.ep1p), SampleCG2x2x2(cache.w01, uvwA));
        if (crossCount == 0u) return colA;

        uint blockIdxB = (b1.z * blocksDim.y + b1.y) * blocksDim.x + b1.x;
        uint4 blkB = g_ExtBlocks.Load4(blockIdxB * 16u);
        float3 uvwB = lerp(uvwBase, 0.0.xxx, isCross);
        float4 colB = lerp(UnpackRGBA8(blkB.x), UnpackRGBA8(blkB.y), SampleCG2x2x2(blkB.zw, uvwB));
        return lerp(colA, colB, dot(f, isCross));
    }

    // Rare (<4.6% for 8^3) edge/corner fallback
    float3 omf = 1.0 - f;
    float4 acc = 0.0;
    [loop]
    for (uint c = 0; c < 8u; ++c)
    {
        uint3 vc = uint3((c & 1u) ? i1.x : i0.x, (c & 2u) ? i1.y : i0.y, (c & 4u) ? i1.z : i0.z);
        float w = ((c & 1u) ? f.x : omf.x) * ((c & 2u) ? f.y : omf.y) * ((c & 4u) ? f.z : omf.z);
        acc += DecodeCGVoxel(g_ExtBlocks, vc, volumeRes, blocksDim, kB, 2u, 16u) * w;
    }
    return acc;

#elif SAMPLE_MODE == 7 || SAMPLE_MODE == 8
    // M9 (8^3/4^3, 72B) & M10 (8^3/3^3, 35B/36B) Control Grid Direct
    static const uint kG = (SAMPLE_MODE == 7) ? 4u : 3u;
    float3 p = clampedUvw * float3(volumeRes) - 0.5;
    float3 pClamped = clamp(p, 0.0, float3(volumeRes - 1u));
    uint3 i0 = (uint3)floor(pClamped);
    uint3 i1 = min(i0 + 1u, volumeRes - 1u);
    float3 f = pClamped - float3(i0);
    uint3 b0 = i0 >> 3;
    uint3 b1 = i1 >> 3;
    bool countDbg = (optFlags & 16u) != 0u;

    uint blockIdx = (b0.z * blocksDim.y + b0.y) * blocksDim.x + b0.x;
    uint baseOff = blockIdx * blockStrideBytes;
    if (all(b0 == b1))
    {
        if (countDbg) { cache.fastHits++; cache.totalLookups++; }
        if (blockIdx != cache.blockIdx)
        {
            cache.blockIdx = blockIdx;
            cache.ep0p = LoadUnalignedU32(g_ExtBlocks, baseOff);
            cache.ep1p = LoadUnalignedU32(g_ExtBlocks, baseOff + 4u);
        }
        else if (countDbg) cache.cacheHits++;

        float3 localUVW = (pClamped - float3(b0 * 8u)) * (1.0f / 7.0f);
        return lerp(UnpackRGBA8(cache.ep0p), UnpackRGBA8(cache.ep1p), SampleCGFromBAB(g_ExtBlocks, baseOff + 8u, kG, localUVW));
    }

    if (countDbg) cache.slowHits++;
    uint3 diffB = b1 - b0;
    if ((diffB.x + diffB.y + diffB.z) == 1u)
    {
        uint blockIdxB = (b1.z * blocksDim.y + b1.y) * blocksDim.x + b1.x;
        uint baseOffB = blockIdxB * blockStrideBytes;
        if (blockIdx != cache.blockIdx)
        {
            cache.blockIdx = blockIdx;
            cache.ep0p = LoadUnalignedU32(g_ExtBlocks, baseOff);
            cache.ep1p = LoadUnalignedU32(g_ExtBlocks, baseOff + 4u);
        }
        uint ep0B = LoadUnalignedU32(g_ExtBlocks, baseOffB);
        uint ep1B = LoadUnalignedU32(g_ExtBlocks, baseOffB + 4u);
        float3 isCross = float3(diffB);
        float3 uvwBase = (pClamped - float3(b0 * 8u)) * (1.0f / 7.0f);
        float4 colA = lerp(UnpackRGBA8(cache.ep0p), UnpackRGBA8(cache.ep1p), SampleCGFromBAB(g_ExtBlocks, baseOff + 8u, kG, lerp(uvwBase, 1.0.xxx, isCross)));
        float4 colB = lerp(UnpackRGBA8(ep0B), UnpackRGBA8(ep1B), SampleCGFromBAB(g_ExtBlocks, baseOffB + 8u, kG, lerp(uvwBase, 0.0.xxx, isCross)));
        return lerp(colA, colB, dot(f, isCross));
    }

    float3 omf = 1.0 - f;
    float4 acc = 0.0;
    [loop]
    for (uint c = 0; c < 8u; ++c)
    {
        uint3 vc = uint3((c & 1u) ? i1.x : i0.x, (c & 2u) ? i1.y : i0.y, (c & 4u) ? i1.z : i0.z);
        float w = ((c & 1u) ? f.x : omf.x) * ((c & 2u) ? f.y : omf.y) * ((c & 4u) ? f.z : omf.z);
        acc += DecodeCGVoxel(g_ExtBlocks, vc, volumeRes, blocksDim, 8u, kG, blockStrideBytes) * w;
    }
    return acc;

#elif SAMPLE_MODE == 10
    // M12 Adaptive Sparse VBC3D Direct (8^3 blocks, Empty fast skip + VGPR cache)
    float3 p = clampedUvw * float3(volumeRes) - 0.5;
    float3 pClamped = clamp(p, 0.0, float3(volumeRes - 1u));
    uint3 i0 = (uint3)floor(pClamped);
    uint3 i1 = min(i0 + 1u, volumeRes - 1u);
    float3 f = pClamped - float3(i0);
    uint3 b0 = i0 >> 3;
    uint3 b1 = i1 >> 3;
    bool countDbg = (optFlags & 16u) != 0u;

    if (all(b0 == b1))
    {
        uint blockIdx = (b0.z * blocksDim.y + b0.y) * blocksDim.x + b0.x;
        if (countDbg) { cache.fastHits++; cache.totalLookups++; }
        if (blockIdx != cache.blockIdx)
        {
            uint2 meta = g_AdaptiveMeta[blockIdx];
            cache.blockIdx = blockIdx;
            cache.metaOff = meta.x;
            cache.metaMode = meta.y;
            if (meta.y == 1u) cache.ep0p = g_AdaptivePayload.Load(meta.x);
            else if (meta.y == 2u) { uint4 blk = g_AdaptivePayload.Load4(meta.x); cache.ep0p = blk.x; cache.ep1p = blk.y; cache.w01 = blk.zw; }
            else if (meta.y == 3u || meta.y == 4u) { uint2 eps = g_AdaptivePayload.Load2(meta.x); cache.ep0p = eps.x; cache.ep1p = eps.y; }
        }
        else if (countDbg) cache.cacheHits++;

        uint mode = cache.metaMode;
        if (mode == 0u) return float4(0.0, 0.0, 0.0, 0.0);
        if (mode == 1u) return UnpackRGBA8(cache.ep0p);
        float3 localUVW = (pClamped - float3(b0 * 8u)) * (1.0f / 7.0f);
        if (mode == 2u) return lerp(UnpackRGBA8(cache.ep0p), UnpackRGBA8(cache.ep1p), SampleCG2x2x2(cache.w01, localUVW));
        if (mode == 3u) return lerp(UnpackRGBA8(cache.ep0p), UnpackRGBA8(cache.ep1p), SampleCGFromBAB(g_AdaptivePayload, cache.metaOff + 8u, 3u, localUVW));
        if (mode == 4u) return lerp(UnpackRGBA8(cache.ep0p), UnpackRGBA8(cache.ep1p), SampleCGFromBAB(g_AdaptivePayload, cache.metaOff + 8u, 4u, localUVW));
    }

    if (countDbg) cache.slowHits++;
    float4 c00 = lerp(DecodeAdaptiveVoxel(g_AdaptiveMeta, g_AdaptivePayload, uint3(i0.x,i0.y,i0.z), volumeRes, blocksDim), DecodeAdaptiveVoxel(g_AdaptiveMeta, g_AdaptivePayload, uint3(i1.x,i0.y,i0.z), volumeRes, blocksDim), f.x);
    float4 c10 = lerp(DecodeAdaptiveVoxel(g_AdaptiveMeta, g_AdaptivePayload, uint3(i0.x,i1.y,i0.z), volumeRes, blocksDim), DecodeAdaptiveVoxel(g_AdaptiveMeta, g_AdaptivePayload, uint3(i1.x,i1.y,i0.z), volumeRes, blocksDim), f.x);
    float4 c01 = lerp(DecodeAdaptiveVoxel(g_AdaptiveMeta, g_AdaptivePayload, uint3(i0.x,i0.y,i1.z), volumeRes, blocksDim), DecodeAdaptiveVoxel(g_AdaptiveMeta, g_AdaptivePayload, uint3(i1.x,i0.y,i1.z), volumeRes, blocksDim), f.x);
    float4 c11 = lerp(DecodeAdaptiveVoxel(g_AdaptiveMeta, g_AdaptivePayload, uint3(i0.x,i1.y,i1.z), volumeRes, blocksDim), DecodeAdaptiveVoxel(g_AdaptiveMeta, g_AdaptivePayload, uint3(i1.x,i1.y,i1.z), volumeRes, blocksDim), f.x);
    return lerp(lerp(c00, c10, f.y), lerp(c01, c11, f.y), f.z);
#endif
}

float4 SampleVolume(float3 uvw, uint3 volumeRes, uint3 blocksDim, float2 uvScale, uint blockStrideBytes = 32u, uint optFlags = 7u)
{
    RayBlockCache c = InitRayBlockCache();
    return SampleVolumeCached(uvw, volumeRes, blocksDim, uvScale, blockStrideBytes, optFlags, c);
}

float4 LoadVolumeVoxelCenter(uint3 coord, uint3 volumeRes, uint3 blocksDim, float2 uvScale, uint blockStrideBytes = 32u)
{
#if SAMPLE_MODE == 0
    return g_VolumeTex3D.Load(int4(coord, 0));
#elif SAMPLE_MODE == 1
    return g_VolumeTex2DArray.Load(int4(coord.xy, coord.z, 0));
#elif SAMPLE_MODE == 2 || SAMPLE_MODE == 3
    return DecodeVBC3DVoxel(g_VBC3DBlocks, coord, volumeRes, blocksDim);
#elif SAMPLE_MODE == 4
    return DecodeVBC3D2BitVoxel(g_ExtBlocks, coord, volumeRes, blocksDim);
#elif SAMPLE_MODE == 5
    return DecodeVBC3D1BitVoxel(g_ExtBlocks, coord, volumeRes, blocksDim);
#elif SAMPLE_MODE == 6
    return DecodeCGVoxel(g_ExtBlocks, coord, volumeRes, blocksDim, 4u, 2u, 16u);
#elif SAMPLE_MODE == 7
    return DecodeCGVoxel(g_ExtBlocks, coord, volumeRes, blocksDim, 8u, 4u, 72u);
#elif SAMPLE_MODE == 8
    return DecodeCGVoxel(g_ExtBlocks, coord, volumeRes, blocksDim, 8u, 3u, blockStrideBytes);
#elif SAMPLE_MODE == 9
    return DecodeCGVoxel(g_ExtBlocks, coord, volumeRes, blocksDim, 8u, 2u, 16u);
#elif SAMPLE_MODE == 10
    return DecodeAdaptiveVoxel(g_AdaptiveMeta, g_AdaptivePayload, coord, volumeRes, blocksDim);
#endif
}

#endif // RVC_VOLUME_SAMPLING_HLSLI
