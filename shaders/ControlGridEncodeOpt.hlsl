// BC7f-VBC3D Optimized Analytical Control Grid Encoder (E1-E6, E8, E10)
// 100% Bitstream-compatible with ControlGridDecode.hlsl and Direct Raymarch decoders.
// Preserves ControlGridEncode.hlsl completely untouched as E0 baseline.
//
// Compile-time specialization macros:
//   OPT_B          : Block size (4 or 8)
//   OPT_G          : Control grid size (2, 3, or 4)
//   OPT_THREADS    : Workgroup size (32, 64, 128, or 256)
//   OPT_FP16       : 0 = FP32, 1 = Native FP16 storage/math + FP32 accumulation (-enable-16bit-types)
//   OPT_FUSED_GEN  : 0 = Read SourceVolume, 1 = E10 Generate+Encode Fusion (inline procedural + RGBA8 quant)
//
// Runtime OptFlags bitmask:
//   bit 0 (1)   : USE_WAVE           (P6 WaveActiveSum/Min/Max vs groupshared tree)
//   bit 1 (2)   : UNWEIGHTED_PCA     (E2 Unweighted C=Yc^T Yc vs Weighted C=Yc^T Hc)
//   bit 2 (4)   : ENDPOINT_DENSITY   (P4 Density-guided regression endpoints, fallback to PCA)
//   bit 3 (8)   : ENDPOINT_MINMAX    (P4 Bounding-box min/max endpoints)
//   bit 4 (16)  : SELECTIVE_REFINE   (P5 Selective O(K) analytical refit via P1 excess SSE)
//   bit 5 (32)  : ALWAYS_REFINE      (Always run O(K) analytical refit for A/B)
//   bit 6 (64)  : TEMPORAL_REUSE     (P9 Evaluate PrevOutputBlocks via P1; reuse if <= threshold)
//   bit 7 (128) : WRITE_DIAG         (Write P1 analytical vs exact full-voxel SSE for unit testing)
//   bit 8 (256) : E1_VOXEL_PCA       (E1/E2 isolation: voxel-space PCA or non-fused scalar LS)
//   bit 9 (512) : DENSITY_STRICT_FB  (P4 fallback to PCA if Density-guided P1 SSE exceeds threshold)
//   bit 10(1024): TRACK_OPT_STATS    (Atomic counters for temporal reuse / refine skip; OFF in pure timing!)

#include "VBC3DOptCommon.hlsli"
#include "VolumeGenerateCommon.hlsli"

#ifndef OPT_B
#define OPT_B 8
#endif
#ifndef OPT_G
#define OPT_G 2
#endif
#ifndef OPT_THREADS
#define OPT_THREADS 64
#endif
#ifndef OPT_FP16
#define OPT_FP16 0
#endif
#ifndef OPT_FUSED_GEN
#define OPT_FUSED_GEN 0
#endif
#ifndef OPT_FAST_ONLY
#define OPT_FAST_ONLY 0
#endif
#ifndef OPT_M8_1TPB
#define OPT_M8_1TPB 0
#endif

static const uint kOptFlagUseWave         = (1u << 0);
static const uint kOptFlagUnweightedPca   = (1u << 1);
static const uint kOptFlagEndpointDensity = (1u << 2);
static const uint kOptFlagEndpointMinMax  = (1u << 3);
static const uint kOptFlagSelectiveRefine = (1u << 4);
static const uint kOptFlagAlwaysRefine    = (1u << 5);
static const uint kOptFlagTemporalReuse   = (1u << 6);
static const uint kOptFlagWriteDiag       = (1u << 7);
static const uint kOptFlagNoFusion        = (1u << 8);
static const uint kOptFlagDensityStrictFb = (1u << 9);
static const uint kOptFlagTrackStats      = (1u << 10);

Texture3D<float4>   SourceVolume     : register(t0);
ByteAddressBuffer   PrevOutputBlocks : register(t1);
RWByteAddressBuffer OutputBlocks     : register(u0);
RWByteAddressBuffer OptStatsOrDiag   : register(u1);

cbuffer ControlGridOptConstants : register(b0)
{
    uint3 VolumeRes;
    uint  BlocksX;

    uint  BlocksY;
    uint  BlocksZ;
    uint  BlockStrideBytes;
    uint  OptFlags;

    float AlphaWeight;
    float RefineThresholdSq;
    float TemporalThresholdSq;
    uint  GenPattern;

    float GenTime;
    float GenDensity;
    float GenNoiseScale;
    uint  GenOctaves;

    float GenSpeed;
    uint  GenSeed;
    uint  GenEmptyConstant;
    uint  Pad0;

    float4 GenConstantValue;

    uint3 BlockOffset;
    uint  PadTile0;

    uint3 FullBlocksDim;
    uint  PadTile1;
};

// Fetch one voxel either from SourceVolume or inline procedural generator (E10)
float4 LoadOrGenVoxel(uint3 coord)
{
#if OPT_FUSED_GEN
    uint3 fullRes = (FullBlocksDim.x > 0u) ? (FullBlocksDim * OPT_B) : VolumeRes;
    uint3 globalId = coord + BlockOffset * OPT_B;
    float3 uvw = (float3(globalId) + 0.5f) / float3(fullRes);
    return QuantizeRGBA8(EvaluateProceduralVolume(
        uvw, globalId, GenTime * GenSpeed,
        GenPattern, GenDensity, GenNoiseScale, GenOctaves, GenSeed,
        GenEmptyConstant, GenConstantValue));
#else
    return SourceVolume.Load(int4(min(coord, VolumeRes - 1u), 0));
#endif
}

#if OPT_FP16
typedef float16_t4 vfloat4;
typedef float16_t  vfloat;
#else
typedef float4 vfloat4;
typedef float  vfloat;
#endif

// =========================================================================
// SPECIALIZED PATH A0: G=2 1-THREAD-PER-BLOCK (64 blocks/group!)
// Supports BOTH M8 (OPT_B=4) and M11 (OPT_B=8)!
// 0 barriers, 0 groupshared, 0 wave shuffles, 100% ALU lane utilization!
// Dispatch: (CeilDiv(BlocksX*BlocksY*BlocksZ, 64), 1, 1)
// =========================================================================
#if OPT_M8_1TPB

[numthreads(64, 1, 1)]
void EncodeControlGridOptCS(uint3 dtid : SV_DispatchThreadID)
{
    const uint totalBlocks = BlocksX * BlocksY * BlocksZ;
    const uint localBlkIdx = dtid.x;
    if (localBlkIdx >= totalBlocks)
        return;

    const uint bx = localBlkIdx % BlocksX;
    const uint by = (localBlkIdx / BlocksX) % BlocksY;
    const uint bz = localBlkIdx / (BlocksX * BlocksY);
    const uint3 groupId = uint3(bx, by, bz);

    const uint3 blockOrigin = groupId * (uint)OPT_B;
    const uint3 outDim = (FullBlocksDim.x > 0u) ? FullBlocksDim : uint3(BlocksX, BlocksY, BlocksZ);
    const uint3 outCoord = groupId + BlockOffset;
    const uint blockIdx = (outCoord.z * outDim.y + outCoord.y) * outDim.x + outCoord.x;
    const uint baseOff = blockIdx * BlockStrideBytes;

    const float4 wVec = float4(1.0f, 1.0f, 1.0f, AlphaWeight);
    const float4 sqrtW = float4(1.0f, 1.0f, 1.0f, sqrt(AlphaWeight));
    const float4 kShift = float4(0.5f, 0.5f, 0.5f, 0.5f);

#if OPT_B == 4
    const float fN = 64.0f;
    const float invN = 1.0f / 64.0f;
    const float invBm1 = 1.0f / 3.0f;
    const float gDiag = kG_4_2[0][0], gOff = kG_4_2[0][1];
    const float giDiag = kGinv_4_2[0][0], giOff = kGinv_4_2[0][1];
    const float hsumNode = 8.0f;
#else
    const float fN = 512.0f;
    const float invN = 1.0f / 512.0f;
    const float invBm1 = 1.0f / 7.0f;
    const float gDiag = kG_8_2[0][0], gOff = kG_8_2[0][1];
    const float giDiag = kGinv_8_2[0][0], giOff = kGinv_8_2[0][1];
    const float hsumNode = 64.0f;
#endif

    float4 H[8];
    [unroll] for (uint k = 0; k < 8u; ++k) H[k] = 0.0f;
    float4 totalSum = 0.0f;
    float4 minV = float4(1e10f, 1e10f, 1e10f, 1e10f);
    float4 maxV = float4(-1e10f, -1e10f, -1e10f, -1e10f);
    float4 totalSumXD = 0.0f;
    float  totalSumSqW = 0.0f;

#if OPT_FUSED_GEN || (OPT_B == 8)
    [loop]
#else
    [unroll]
#endif
    for (uint lz = 0; lz < (uint)OPT_B; ++lz)
    {
        float wz1 = (float)lz * invBm1, wz0 = 1.0f - wz1;
#if OPT_FUSED_GEN || (OPT_B == 8)
        [loop]
#else
        [unroll]
#endif
        for (uint ly = 0; ly < (uint)OPT_B; ++ly)
        {
            float wy1 = (float)ly * invBm1, wy0 = 1.0f - wy1;
            float4 hx0 = 0.0f, hx1 = 0.0f;
#if OPT_FUSED_GEN
            [loop]
#else
            [unroll]
#endif
            for (uint lx = 0; lx < (uint)OPT_B; ++lx)
            {
                vfloat4 vf = (vfloat4)LoadOrGenVoxel(blockOrigin + uint3(lx, ly, lz));
                float4 v = (float4)vf;
                totalSum += v;
                minV = min(minV, v);
                maxV = max(maxV, v);
                float4 vs = v - kShift;
                totalSumSqW += dot(vs * vs, wVec);
                totalSumXD += vs * vs.w;

                vfloat wx1 = (vfloat)((float)lx * invBm1);
                vfloat wx0 = (vfloat)1.0 - wx1;
                hx0 += (float4)(vf * wx0);
                hx1 += (float4)(vf * wx1);
            }
            float w00 = wy0 * wz0, w10 = wy1 * wz0, w01 = wy0 * wz1, w11 = wy1 * wz1;
            H[0] += hx0 * w00; H[1] += hx1 * w00;
            H[2] += hx0 * w10; H[3] += hx1 * w10;
            H[4] += hx0 * w01; H[5] += hx1 * w01;
            H[6] += hx0 * w11; H[7] += hx1 * w11;
        }
    }

    float4 mean = totalSum * invN;
    float4 span = maxV - minV;
    float  maxSpan = max(max(span.x, span.y), max(span.z, span.w));

    // P5: Ultra-fast constant/empty exit (entire 32-block warp exits in 1 cycle!)
    if (maxSpan < 1e-4f && (OptFlags & kOptFlagTemporalReuse) == 0u)
    {
        uint epP = PackRGBA8(mean);
        OutputBlocks.Store4(baseOff, uint4(epP, epP, 0u, 0u));
        if ((OptFlags & kOptFlagTrackStats) != 0u)
        {
            uint dummy;
            OptStatsOrDiag.InterlockedAdd(4u, 1u, dummy);
        }
        return;
    }

    float4 meanS = mean - kShift;
    float  Sc = max(0.0f, totalSumSqW - fN * dot(meanS * meanS, wVec));
    float4 covD = totalSumXD * invN - meanS * meanS.w;

    float4 Ystar[8];
    [unroll] for (uint k = 0; k < 8u; ++k) Ystar[k] = H[k];
    ApplySym2x2x2_Float4(Ystar, giDiag, giOff);

    if ((OptFlags & kOptFlagTemporalReuse) != 0u)
    {
        float projEnergy = 0.0f;
        [unroll] for (uint k = 0; k < 8u; ++k) projEnergy += dot((Ystar[k] - mean) * (H[k] - hsumNode * mean), wVec);
        float Emin = max(0.0f, Sc - projEnergy);

        uint4 prevBlk = PrevOutputBlocks.Load4(baseOff);
        float4 pq0 = UnpackRGBA8(prevBlk.x);
        float4 pq1 = UnpackRGBA8(prevBlk.y);
        uint pcgQ[8];
        pcgQ[0] = prevBlk.z & 0xFFu;         pcgQ[1] = (prevBlk.z >> 8) & 0xFFu;
        pcgQ[2] = (prevBlk.z >> 16) & 0xFFu; pcgQ[3] = (prevBlk.z >> 24) & 0xFFu;
        pcgQ[4] = prevBlk.w & 0xFFu;         pcgQ[5] = (prevBlk.w >> 8) & 0xFFu;
        pcgQ[6] = (prevBlk.w >> 16) & 0xFFu; pcgQ[7] = (prevBlk.w >> 24) & 0xFFu;
        float prevExcess = EvalAnalyticalExcessSSE_2x2x2(Ystar, pq0, pq1, pcgQ, wVec, gDiag, gOff);
        if ((Emin + prevExcess) <= TemporalThresholdSq * (fN * (3.0f + AlphaWeight)))
        {
            OutputBlocks.Store4(baseOff, prevBlk);
            if ((OptFlags & kOptFlagTrackStats) != 0u)
            {
                uint dummy;
                OptStatsOrDiag.InterlockedAdd(0u, 1u, dummy);
            }
            return;
        }
        if (maxSpan < 1e-4f)
        {
            uint epP = PackRGBA8(mean);
            OutputBlocks.Store4(baseOff, uint4(epP, epP, 0u, 0u));
            return;
        }
    }

    float4 ep0 = minV, ep1 = maxV;
    bool needPca = true;
    if ((OptFlags & kOptFlagEndpointMinMax) != 0u)
    {
        needPca = false;
    }
    else if ((OptFlags & kOptFlagEndpointDensity) != 0u)
    {
        needPca = !ComputeDensityGuidedEndpoints(mean, covD, minV.w, maxV.w, ep0, ep1);
    }

    if (needPca)
    {
        float4 axisW = ProjectedWeightedPCA_FromHY_2x2x2(Ystar, H, mean, sqrtW, hsumNode, span * sqrtW);
        float pMin = 1e10f, pMax = -1e10f;
        [unroll]
        for (uint k = 0; k < 8u; ++k)
        {
            float pk = dot((Ystar[k] - mean) * sqrtW, axisW);
            pMin = min(pMin, pk); pMax = max(pMax, pk);
        }
        float4 axisRaw = axisW / sqrtW;
        ep0 = saturate(mean + pMin * axisRaw);
        ep1 = saturate(mean + pMax * axisRaw);
    }

    uint ep0P = PackRGBA8(ep0);
    uint ep1P = PackRGBA8(ep1);
    float4 q0 = UnpackRGBA8(ep0P);
    float4 q1 = UnpackRGBA8(ep1P);

    float4 dir = q1 - q0;
    float4 dirW = dir * wVec;
    float dir2 = dot(dir, dirW);
    uint cgQ[8] = { 0,0,0,0,0,0,0,0 };
    if (dir2 > 1e-8f)
    {
        float invD = 1.0f / dir2;
        [unroll]
        for (uint k = 0; k < 8u; ++k)
            cgQ[k] = (uint)round(saturate(dot(Ystar[k] - q0, dirW) * invD) * 255.0f);
    }

    if ((OptFlags & (kOptFlagSelectiveRefine | kOptFlagAlwaysRefine)) != 0u)
    {
        float excessSSE = EvalAnalyticalExcessSSE_2x2x2(Ystar, q0, q1, cgQ, wVec, gDiag, gOff);
        float refThresh = RefineThresholdSq * (fN * (3.0f + AlphaWeight));
        if ((OptFlags & kOptFlagAlwaysRefine) != 0u || excessSSE > refThresh)
        {
            TryAnalyticalRefit_2x2x2(Ystar, H, wVec, gDiag, gOff, ep0P, ep1P, cgQ, excessSSE);
        }
        else if ((OptFlags & kOptFlagTrackStats) != 0u)
        {
            uint dummy;
            OptStatsOrDiag.InterlockedAdd(4u, 1u, dummy);
        }
    }

    uint cgW0 = cgQ[0] | (cgQ[1] << 8) | (cgQ[2] << 16) | (cgQ[3] << 24);
    uint cgW1 = cgQ[4] | (cgQ[5] << 8) | (cgQ[6] << 16) | (cgQ[7] << 24);
    OutputBlocks.Store4(baseOff, uint4(ep0P, ep1P, cgW0, cgW1));
}

// =========================================================================
// SPECIALIZED PATH A: OPT_G == 2  (M8: B=4/G=2, M11: B=8/G=2)
// Zero groupshared for 32-thread 1-wave M11; ~1 barrier for 64/128/256T M11!
// =========================================================================
#elif OPT_G == 2

// Max waves possible (even on 16-lane GPUs: OPT_THREADS / 16, min 1)
static const uint kMaxWaves = (OPT_THREADS + 15u) / 16u;

groupshared float4 gs_wH[kMaxWaves][8];
groupshared float4 gs_wSum[kMaxWaves];
groupshared float4 gs_wMin[kMaxWaves];
groupshared float4 gs_wMax[kMaxWaves];
groupshared float4 gs_wCovD[kMaxWaves];
groupshared float  gs_wSc[kMaxWaves];
groupshared float4 gs_v0;

#if !OPT_FAST_ONLY
// Fallback tree arrays & E2/E1 diagnostic scratch (stripped in OPT_FAST_ONLY for max SM occupancy!)
groupshared float4 gs_tH[OPT_THREADS][8];
groupshared float4 gs_tSum[OPT_THREADS];
groupshared float4 gs_tMin[OPT_THREADS];
groupshared float4 gs_tMax[OPT_THREADS];
groupshared float4 gs_tCovD[OPT_THREADS];
groupshared float  gs_tSc[OPT_THREADS];
groupshared float4 gs_ep0Out;
groupshared float4 gs_ep1Out;
groupshared float  gs_diagExact[OPT_THREADS];
groupshared float  gs_cProj[OPT_THREADS][8];
#endif

[numthreads(OPT_THREADS, 1, 1)]
void EncodeControlGridOptCS(uint3 groupId : SV_GroupID, uint tid : SV_GroupIndex)
{
    if (groupId.x >= BlocksX || groupId.y >= BlocksY || groupId.z >= BlocksZ)
        return;

    const uint3 blockOrigin = groupId * (uint)OPT_B;
    const uint3 outDim = (FullBlocksDim.x > 0u) ? FullBlocksDim : uint3(BlocksX, BlocksY, BlocksZ);
    const uint3 outCoord = groupId + BlockOffset;
    const uint blockIdx = (outCoord.z * outDim.y + outCoord.y) * outDim.x + outCoord.x;
    const uint baseOff = blockIdx * BlockStrideBytes;

    const float4 wVec = float4(1.0f, 1.0f, 1.0f, AlphaWeight);
    const float4 sqrtW = float4(1.0f, 1.0f, 1.0f, sqrt(AlphaWeight));

#if OPT_B == 4
    const uint  N = 64u;
    const float invN = 1.0f / 64.0f;
    const float gDiag = kG_4_2[0][0];
    const float gOff  = kG_4_2[0][1];
    const float giDiag = kGinv_4_2[0][0];
    const float giOff  = kGinv_4_2[0][1];
    const float hsumNode = 8.0f; // 2^3
    const float invBm1 = 1.0f / 3.0f;
#else
    const uint  N = 512u;
    const float invN = 1.0f / 512.0f;
    const float gDiag = kG_8_2[0][0];
    const float gOff  = kG_8_2[0][1];
    const float giDiag = kGinv_8_2[0][0];
    const float giOff  = kGinv_8_2[0][1];
    const float hsumNode = 64.0f; // 4^3
    const float invBm1 = 1.0f / 7.0f;
#endif

    // Single-pass load with contiguous X access & shifted energy reference v0
    float4 lH[8];
    [unroll] for (uint k = 0; k < 8u; ++k) lH[k] = 0.0f;
    float4 lSum = 0.0f;
    float4 lMin = float4(1e10f, 1e10f, 1e10f, 1e10f);
    float4 lMax = float4(-1e10f, -1e10f, -1e10f, -1e10f);
    float4 lSumXD = 0.0f;
    float  lSumSqW = 0.0f;

    // Reference anchor for zero-cancellation single-pass variance:
    // Every thread reads the exact same anchor voxel (blockOrigin) or shifts by 0.5f.
    // Shifting by 0.5f requires ZERO extra texture fetch or barrier and bounds |v - 0.5| <= 0.5!
    const float4 kShift = float4(0.5f, 0.5f, 0.5f, 0.5f);

    const uint voxPerThread = N / OPT_THREADS;
#if OPT_B == 4
    // B=4: N=64.
    // OPT_THREADS=32 -> 2 contiguous X voxels per thread; OPT_THREADS=64 -> 1 voxel per thread.
    [unroll]
    for (uint s = 0; s < voxPerThread; ++s)
    {
        uint li = tid * voxPerThread + s;
        uint lx = li & 3u;
        uint ly = (li >> 2) & 3u;
        uint lz = li >> 4;
        vfloat4 vf = (vfloat4)LoadOrGenVoxel(blockOrigin + uint3(lx, ly, lz));
        float4 v = (float4)vf;

        lSum += v;
        lMin = min(lMin, v);
        lMax = max(lMax, v);
        float4 vs = v - kShift;
        lSumSqW += dot(vs * vs, wVec);
        lSumXD += vs * vs.w;

        vfloat wx1 = (vfloat)((float)lx * invBm1);
        vfloat wx0 = (vfloat)1.0 - wx1;
        vfloat wy1 = (vfloat)((float)ly * invBm1);
        vfloat wy0 = (vfloat)1.0 - wy1;
        vfloat wz1 = (vfloat)((float)lz * invBm1);
        vfloat wz0 = (vfloat)1.0 - wz1;

        vfloat4 vx0 = vf * wx0;
        vfloat4 vx1 = vf * wx1;
        vfloat w00 = wy0 * wz0, w10 = wy1 * wz0, w01 = wy0 * wz1, w11 = wy1 * wz1;
        lH[0] += (float4)(vx0 * w00); lH[1] += (float4)(vx1 * w00);
        lH[2] += (float4)(vx0 * w10); lH[3] += (float4)(vx1 * w10);
        lH[4] += (float4)(vx0 * w01); lH[5] += (float4)(vx1 * w01);
        lH[6] += (float4)(vx0 * w11); lH[7] += (float4)(vx1 * w11);
    }
#else
    // B=8: N=512. Contiguous X-row streaming for maximum L1 texture cache coalescing!
    // Each thread handles voxPerThread consecutive voxels along X.
    const uint xChunk = min(8u, voxPerThread); // 8 for 32/64T, 4 for 128T, 2 for 256T
    const uint rowsPerThread = voxPerThread / xChunk;
    [unroll]
    for (uint r = 0; r < rowsPerThread; ++r)
    {
        uint chunkIdx = tid * rowsPerThread + r;
        uint chunksPerRow = 8u / xChunk;
        uint lxBase = (chunkIdx % chunksPerRow) * xChunk;
        uint rowIdx = chunkIdx / chunksPerRow;
        uint ly = rowIdx & 7u;
        uint lz = rowIdx >> 3;

        float4 hx0 = 0.0f;
        float4 hx1 = 0.0f;
        [unroll]
        for (uint dx = 0; dx < xChunk; ++dx)
        {
            uint lx = lxBase + dx;
            vfloat4 vf = (vfloat4)LoadOrGenVoxel(blockOrigin + uint3(lx, ly, lz));
            float4 v = (float4)vf;

            lSum += v;
            lMin = min(lMin, v);
            lMax = max(lMax, v);
            float4 vs = v - kShift;
            lSumSqW += dot(vs * vs, wVec);
            lSumXD += vs * vs.w;

            vfloat wx1 = (vfloat)((float)lx * invBm1);
            vfloat wx0 = (vfloat)1.0 - wx1;
            hx0 += (float4)(vf * wx0);
            hx1 += (float4)(vf * wx1);
        }

        float wy1 = (float)ly * invBm1;
        float wy0 = 1.0f - wy1;
        float wz1 = (float)lz * invBm1;
        float wz0 = 1.0f - wz1;

        float w00 = wy0 * wz0, w10 = wy1 * wz0, w01 = wy0 * wz1, w11 = wy1 * wz1;
        lH[0] += hx0 * w00; lH[1] += hx1 * w00;
        lH[2] += hx0 * w10; lH[3] += hx1 * w10;
        lH[4] += hx0 * w01; lH[5] += hx1 * w01;
        lH[6] += hx0 * w11; lH[7] += hx1 * w11;
    }
#endif

    // =========================================================================
    // Reduction: P6 WaveActiveSum/Min/Max (0 barriers for 1-wave M8, 1 barrier for multi-wave)
    // vs Legacy Groupshared Tree (when USE_WAVE == 0)
    // =========================================================================
    float4 H[8];
    float4 totalSum = 0.0f;
    float4 minV = 0.0f;
    float4 maxV = 0.0f;
    float4 totalSumXD = 0.0f;
    float  totalSumSqW = 0.0f;

#if OPT_FAST_ONLY
    {
        [unroll] for (uint k = 0; k < 8u; ++k) H[k] = WaveActiveSum(lH[k]);
        totalSum    = WaveActiveSum(lSum);
        minV        = WaveActiveMin(lMin);
        maxV        = WaveActiveMax(lMax);
        totalSumXD  = WaveActiveSum(lSumXD);
        totalSumSqW = WaveActiveSum(lSumSqW);

        uint laneCount = WaveGetLaneCount();
        if (laneCount < OPT_THREADS)
        {
            uint waveId = tid / laneCount;
            uint numWaves = (OPT_THREADS + laneCount - 1u) / laneCount;
            if (WaveIsFirstLane())
            {
                [unroll] for (uint k = 0; k < 8u; ++k) gs_wH[waveId][k] = H[k];
                gs_wSum[waveId]  = totalSum;
                gs_wMin[waveId]  = minV;
                gs_wMax[waveId]  = maxV;
                gs_wCovD[waveId] = totalSumXD;
                gs_wSc[waveId]   = totalSumSqW;
            }
            GroupMemoryBarrierWithGroupSync();

            if (tid == 0u)
            {
                [unroll] for (uint k = 0; k < 8u; ++k) H[k] = gs_wH[0][k];
                totalSum    = gs_wSum[0];
                minV        = gs_wMin[0];
                maxV        = gs_wMax[0];
                totalSumXD  = gs_wCovD[0];
                totalSumSqW = gs_wSc[0];

                for (uint w = 1u; w < numWaves; ++w)
                {
                    [unroll] for (uint k = 0; k < 8u; ++k) H[k] += gs_wH[w][k];
                    totalSum    += gs_wSum[w];
                    minV         = min(minV, gs_wMin[w]);
                    maxV         = max(maxV, gs_wMax[w]);
                    totalSumXD  += gs_wCovD[w];
                    totalSumSqW += gs_wSc[w];
                }
            }
        }
    }
#else
    if ((OptFlags & kOptFlagUseWave) != 0u)
    {
        [unroll] for (uint k = 0; k < 8u; ++k) H[k] = WaveActiveSum(lH[k]);
        totalSum    = WaveActiveSum(lSum);
        minV        = WaveActiveMin(lMin);
        maxV        = WaveActiveMax(lMax);
        totalSumXD  = WaveActiveSum(lSumXD);
        totalSumSqW = WaveActiveSum(lSumSqW);

        uint laneCount = WaveGetLaneCount();
        if (laneCount < OPT_THREADS)
        {
            uint waveId = tid / laneCount;
            uint numWaves = (OPT_THREADS + laneCount - 1u) / laneCount;
            if (WaveIsFirstLane())
            {
                [unroll] for (uint k = 0; k < 8u; ++k) gs_wH[waveId][k] = H[k];
                gs_wSum[waveId]  = totalSum;
                gs_wMin[waveId]  = minV;
                gs_wMax[waveId]  = maxV;
                gs_wCovD[waveId] = totalSumXD;
                gs_wSc[waveId]   = totalSumSqW;
            }
            GroupMemoryBarrierWithGroupSync();

            if (tid == 0u)
            {
                [unroll] for (uint k = 0; k < 8u; ++k) H[k] = gs_wH[0][k];
                totalSum    = gs_wSum[0];
                minV        = gs_wMin[0];
                maxV        = gs_wMax[0];
                totalSumXD  = gs_wCovD[0];
                totalSumSqW = gs_wSc[0];

                for (uint w = 1u; w < numWaves; ++w)
                {
                    [unroll] for (uint k = 0; k < 8u; ++k) H[k] += gs_wH[w][k];
                    totalSum    += gs_wSum[w];
                    minV         = min(minV, gs_wMin[w]);
                    maxV         = max(maxV, gs_wMax[w]);
                    totalSumXD  += gs_wCovD[w];
                    totalSumSqW += gs_wSc[w];
                }
            }
        }
    }
    else
    {
        [unroll] for (uint k = 0; k < 8u; ++k) gs_tH[tid][k] = lH[k];
        gs_tSum[tid]  = lSum;
        gs_tMin[tid]  = lMin;
        gs_tMax[tid]  = lMax;
        gs_tCovD[tid] = lSumXD;
        gs_tSc[tid]   = lSumSqW;
        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint stride = OPT_THREADS >> 1; stride > 0u; stride >>= 1)
        {
            if (tid < stride)
            {
                [unroll] for (uint k = 0; k < 8u; ++k) gs_tH[tid][k] += gs_tH[tid + stride][k];
                gs_tSum[tid]  += gs_tSum[tid + stride];
                gs_tMin[tid]   = min(gs_tMin[tid], gs_tMin[tid + stride]);
                gs_tMax[tid]   = max(gs_tMax[tid], gs_tMax[tid + stride]);
                gs_tCovD[tid] += gs_tCovD[tid + stride];
                gs_tSc[tid]   += gs_tSc[tid + stride];
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (tid == 0u)
        {
            [unroll] for (uint k = 0; k < 8u; ++k) H[k] = gs_tH[0][k];
            totalSum    = gs_tSum[0];
            minV        = gs_tMin[0];
            maxV        = gs_tMax[0];
            totalSumXD  = gs_tCovD[0];
            totalSumSqW = gs_tSc[0];
        }
    }
#endif

    // =========================================================================
    // Lane 0: Exact Analytical Solve (Y* = G^-1 H, P1, P2, P3, P4, P5, P9)
    // =========================================================================
    uint ep0P = 0u, ep1P = 0u;
    uint cgQ[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
    float diagAnalSSE = 0.0f;
    bool handledEarly = false;

    if (tid == 0u)
    {
        float4 mean = totalSum * invN;
        float4 meanS = mean - kShift;
        float  Sc = max(0.0f, totalSumSqW - (float)N * dot(meanS * meanS, wVec));
        float4 covD = totalSumXD * invN - meanS * meanS.w;
        float4 span = maxV - minV;
        float  maxSpan = max(max(span.x, span.y), max(span.z, span.w));

        // Solve Y* = G^-1 H in registers!
        float4 Ystar[8];
        [unroll] for (uint k = 0; k < 8u; ++k) Ystar[k] = H[k];
        ApplySym2x2x2_Float4(Ystar, giDiag, giOff);

        // Exact centered E_min = S_c - <Y*_c, H_c>_w
        float projEnergy = 0.0f;
        [unroll]
        for (uint k = 0; k < 8u; ++k)
        {
            projEnergy += dot((Ystar[k] - mean) * (H[k] - hsumNode * mean), wVec);
        }
        float Emin = max(0.0f, Sc - projEnergy);

        // E8: P9 Temporal Reuse — check previous frame's block via exact P1 analytical error
        if ((OptFlags & kOptFlagTemporalReuse) != 0u)
        {
            uint4 prevBlk = PrevOutputBlocks.Load4(baseOff);
            float4 pq0 = UnpackRGBA8(prevBlk.x);
            float4 pq1 = UnpackRGBA8(prevBlk.y);
            uint pcgQ[8];
            pcgQ[0] = prevBlk.z & 0xFFu;
            pcgQ[1] = (prevBlk.z >> 8) & 0xFFu;
            pcgQ[2] = (prevBlk.z >> 16) & 0xFFu;
            pcgQ[3] = (prevBlk.z >> 24) & 0xFFu;
            pcgQ[4] = prevBlk.w & 0xFFu;
            pcgQ[5] = (prevBlk.w >> 8) & 0xFFu;
            pcgQ[6] = (prevBlk.w >> 16) & 0xFFu;
            pcgQ[7] = (prevBlk.w >> 24) & 0xFFu;

            float prevExcess = EvalAnalyticalExcessSSE_2x2x2(Ystar, pq0, pq1, pcgQ, wVec, gDiag, gOff);
            float prevTotalSSE = Emin + prevExcess;
            float threshSSE = TemporalThresholdSq * ((float)N * (3.0f + AlphaWeight));
            if (prevTotalSSE <= threshSSE)
            {
                OutputBlocks.Store4(baseOff, prevBlk);
                if ((OptFlags & kOptFlagTrackStats) != 0u)
                {
                    uint dummy;
                    OptStatsOrDiag.InterlockedAdd(0u, 1u, dummy); // [0] = temporal reuse count
                }
                handledEarly = true;
            }
        }

        if (!handledEarly && maxSpan < 1e-4f)
        {
            // P5: Instant constant/empty block early exit
            ep0P = PackRGBA8(mean);
            ep1P = ep0P;
            OutputBlocks.Store4(baseOff, uint4(ep0P, ep1P, 0u, 0u));
            if ((OptFlags & kOptFlagTrackStats) != 0u)
            {
                uint dummy;
                OptStatsOrDiag.InterlockedAdd(4u, 1u, dummy); // [1] = refine skip count
            }
            diagAnalSSE = 0.0f;
            handledEarly = true;
        }

        if (!handledEarly)
        {
            float4 ep0 = minV;
            float4 ep1 = maxV;
            bool needPca = true;

            if ((OptFlags & kOptFlagEndpointMinMax) != 0u)
            {
                ep0 = minV;
                ep1 = maxV;
                needPca = false;
            }
            else if ((OptFlags & kOptFlagEndpointDensity) != 0u)
            {
                bool ok = ComputeDensityGuidedEndpoints(mean, covD, minV.w, maxV.w, ep0, ep1);
                needPca = !ok;
            }

            if (needPca)
            {
                float4 axisW;
                if ((OptFlags & kOptFlagUnweightedPca) != 0u)
                    axisW = UnweightedControlPointPCA_2x2x2(Ystar, mean, sqrtW, span * sqrtW);
                else
                    axisW = ProjectedWeightedPCA_FromHY_2x2x2(Ystar, H, mean, sqrtW, hsumNode, span * sqrtW);

                float pMin = 1e10f;
                float pMax = -1e10f;
                [unroll]
                for (uint k = 0; k < 8u; ++k)
                {
                    float pk = dot((Ystar[k] - mean) * sqrtW, axisW);
                    pMin = min(pMin, pk);
                    pMax = max(pMax, pk);
                }
                float4 axisRaw = axisW / sqrtW;
                ep0 = saturate(mean + pMin * axisRaw);
                ep1 = saturate(mean + pMax * axisRaw);
            }

            ep0P = PackRGBA8(ep0);
            ep1P = PackRGBA8(ep1);
            float4 q0 = UnpackRGBA8(ep0P);
            float4 q1 = UnpackRGBA8(ep1P);

            // P3: Direct Control Grid Fitting Fusion c = proj(Y*)!
            float4 dir = q1 - q0;
            float4 dirW = dir * wVec;
            float dir2 = dot(dir, dirW);
            if (dir2 > 1e-8f)
            {
                float invDir2 = 1.0f / dir2;
                [unroll]
                for (uint k = 0; k < 8u; ++k)
                {
                    float ck = saturate(dot(Ystar[k] - q0, dirW) * invDir2);
                    cgQ[k] = (uint)round(ck * 255.0f);
                }
            }

            // Optional strict fallback for Density-guided when RGB is independent of D (P4)
            float excessSSE = 0.0f;
            bool needExcess = ((OptFlags & (kOptFlagSelectiveRefine | kOptFlagAlwaysRefine | kOptFlagWriteDiag | kOptFlagDensityStrictFb)) != 0u);
            if (needExcess)
            {
                excessSSE = EvalAnalyticalExcessSSE_2x2x2(Ystar, q0, q1, cgQ, wVec, gDiag, gOff);
            }

            if ((OptFlags & kOptFlagEndpointDensity) != 0u && (OptFlags & kOptFlagDensityStrictFb) != 0u && !needPca)
            {
                float fbThresh = RefineThresholdSq * ((float)N * (3.0f + AlphaWeight));
                if (excessSSE > fbThresh)
                {
                    float4 axisW = ProjectedWeightedPCA_FromHY_2x2x2(Ystar, H, mean, sqrtW, hsumNode, span * sqrtW);
                    float pMin = 1e10f, pMax = -1e10f;
                    [unroll]
                    for (uint k = 0; k < 8u; ++k)
                    {
                        float pk = dot((Ystar[k] - mean) * sqrtW, axisW);
                        pMin = min(pMin, pk); pMax = max(pMax, pk);
                    }
                    float4 axisRaw = axisW / sqrtW;
                    uint cEp0 = PackRGBA8(saturate(mean + pMin * axisRaw));
                    uint cEp1 = PackRGBA8(saturate(mean + pMax * axisRaw));
                    float4 cq0 = UnpackRGBA8(cEp0), cq1 = UnpackRGBA8(cEp1);
                    float4 cDir = cq1 - cq0;
                    float4 cDirW = cDir * wVec;
                    float cDir2 = dot(cDir, cDirW);
                    uint cCgQ[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
                    if (cDir2 > 1e-8f)
                    {
                        float invC = 1.0f / cDir2;
                        [unroll]
                        for (uint k = 0; k < 8u; ++k)
                            cCgQ[k] = (uint)round(saturate(dot(Ystar[k] - cq0, cDirW) * invC) * 255.0f);
                    }
                    float pcaExcess = EvalAnalyticalExcessSSE_2x2x2(Ystar, cq0, cq1, cCgQ, wVec, gDiag, gOff);
                    if (pcaExcess < excessSSE)
                    {
                        ep0P = cEp0; ep1P = cEp1; q0 = cq0; q1 = cq1;
                        [unroll] for (uint k = 0; k < 8u; ++k) cgQ[k] = cCgQ[k];
                        excessSSE = pcaExcess;
                    }
                }
            }

            // P5: Selective Analytical Endpoint Refit (or Always Refine)
            if ((OptFlags & (kOptFlagSelectiveRefine | kOptFlagAlwaysRefine)) != 0u)
            {
                float refThresh = RefineThresholdSq * ((float)N * (3.0f + AlphaWeight));
                if ((OptFlags & kOptFlagAlwaysRefine) != 0u || excessSSE > refThresh)
                {
                    TryAnalyticalRefit_2x2x2(Ystar, H, wVec, gDiag, gOff, ep0P, ep1P, cgQ, excessSSE);
                }
                else if ((OptFlags & kOptFlagTrackStats) != 0u)
                {
                    uint dummy;
                    OptStatsOrDiag.InterlockedAdd(4u, 1u, dummy); // [1] = refine skip count
                }
            }

            diagAnalSSE = Emin + excessSSE;

#if OPT_FAST_ONLY
            uint cgW0 = cgQ[0] | (cgQ[1] << 8) | (cgQ[2] << 16) | (cgQ[3] << 24);
            uint cgW1 = cgQ[4] | (cgQ[5] << 8) | (cgQ[6] << 16) | (cgQ[7] << 24);
            OutputBlocks.Store4(baseOff, uint4(ep0P, ep1P, cgW0, cgW1));
        }
    }
#else
            // If non-fused mode (E2 isolation), skip writing here so all threads run 2nd pass scalar LS
            if ((OptFlags & kOptFlagNoFusion) == 0u)
            {
                uint cgW0 = cgQ[0] | (cgQ[1] << 8) | (cgQ[2] << 16) | (cgQ[3] << 24);
                uint cgW1 = cgQ[4] | (cgQ[5] << 8) | (cgQ[6] << 16) | (cgQ[7] << 24);
                OutputBlocks.Store4(baseOff, uint4(ep0P, ep1P, cgW0, cgW1));
            }
            else
            {
                gs_ep0Out = UnpackRGBA8(ep0P);
                gs_ep1Out = UnpackRGBA8(ep1P);
                gs_v0 = float4(asfloat(ep0P), asfloat(ep1P), 0.0f, 0.0f);
            }
        }
        else if ((OptFlags & kOptFlagNoFusion) != 0u)
        {
            gs_v0 = float4(asfloat(0xFFFFFFFFu), 0.0f, 0.0f, 0.0f);
        }
    }

    // Optional E2 non-fused isolation path (2nd voxel scan for scalar t + separable LS)
    if ((OptFlags & kOptFlagNoFusion) != 0u)
    {
        GroupMemoryBarrierWithGroupSync();
        if (asuint(gs_v0.x) != 0xFFFFFFFFu)
        {
            float4 q0 = gs_ep0Out;
            float4 q1 = gs_ep1Out;
            float4 dir = q1 - q0;
            float4 dirW = dir * wVec;
            float dir2 = dot(dir, dirW);
            float invDir2 = (dir2 > 1e-8f) ? (1.0f / dir2) : 0.0f;

            float lc[8] = { 0,0,0,0,0,0,0,0 };
            for (uint s = 0; s < voxPerThread; ++s)
            {
                uint li = tid * voxPerThread + s;
                uint lx = li & (OPT_B - 1u);
                uint ly = (li >> (OPT_B == 4 ? 2u : 3u)) & (OPT_B - 1u);
                uint lz = li >> (OPT_B == 4 ? 4u : 6u);
                float4 v = LoadOrGenVoxel(blockOrigin + uint3(lx, ly, lz));
                float t = saturate(dot(v - q0, dirW) * invDir2);
                float wx1 = (float)lx * invBm1, wx0 = 1.0f - wx1;
                float wy1 = (float)ly * invBm1, wy0 = 1.0f - wy1;
                float wz1 = (float)lz * invBm1, wz0 = 1.0f - wz1;
                lc[0] += t * wx0 * wy0 * wz0; lc[1] += t * wx1 * wy0 * wz0;
                lc[2] += t * wx0 * wy1 * wz0; lc[3] += t * wx1 * wy1 * wz0;
                lc[4] += t * wx0 * wy0 * wz1; lc[5] += t * wx1 * wy0 * wz1;
                lc[6] += t * wx0 * wy1 * wz1; lc[7] += t * wx1 * wy1 * wz1;
            }
            [unroll] for (uint k = 0; k < 8u; ++k) gs_cProj[tid][k] = lc[k];
            GroupMemoryBarrierWithGroupSync();
            if (tid == 0u)
            {
                float cSum[8] = { 0,0,0,0,0,0,0,0 };
                for (uint tId = 0; tId < OPT_THREADS; ++tId)
                    [unroll] for (uint k = 0; k < 8u; ++k) cSum[k] += gs_cProj[tId][k];
                ApplySym2x2x2_Float(cSum, giDiag, giOff);
                uint cQ[8];
                [unroll] for (uint k = 0; k < 8u; ++k) cQ[k] = (uint)round(saturate(cSum[k]) * 255.0f);
                uint w0 = cQ[0] | (cQ[1] << 8) | (cQ[2] << 16) | (cQ[3] << 24);
                uint w1 = cQ[4] | (cQ[5] << 8) | (cQ[6] << 16) | (cQ[7] << 24);
                OutputBlocks.Store4(baseOff, uint4(asuint(gs_v0.x), asuint(gs_v0.y), w0, w1));
            }
        }
    }

    // Optional P1 Analytical-vs-Exact-Full-Voxel Verification Diagnostic (ONLY when WRITE_DIAG set!)
    if ((OptFlags & kOptFlagWriteDiag) != 0u)
    {
        if (tid == 0u)
        {
            gs_ep0Out = float4(diagAnalSSE, 0.0f, 0.0f, 0.0f);
        }
        GroupMemoryBarrierWithGroupSync();
        uint4 written = OutputBlocks.Load4(baseOff);
        float4 dq0 = UnpackRGBA8(written.x);
        float4 dq1 = UnpackRGBA8(written.y);
        float lExact = 0.0f;
        for (uint s = 0; s < voxPerThread; ++s)
        {
            uint li = tid * voxPerThread + s;
            uint lx = li & (OPT_B - 1u);
            uint ly = (li >> (OPT_B == 4 ? 2u : 3u)) & (OPT_B - 1u);
            uint lz = li >> (OPT_B == 4 ? 4u : 6u);
            float4 v = LoadOrGenVoxel(blockOrigin + uint3(lx, ly, lz));
            float t = SampleCG2x2x2(written.zw, float3(lx, ly, lz) * invBm1);
            float4 rec = lerp(dq0, dq1, t);
            float4 diff = v - rec;
            lExact += dot(diff * diff, wVec);
        }
        gs_diagExact[tid] = lExact;
        GroupMemoryBarrierWithGroupSync();
        if (tid == 0u)
        {
            float exactTotal = 0.0f;
            for (uint i = 0; i < OPT_THREADS; ++i) exactTotal += gs_diagExact[i];
            // Write pair (analyticalSSE, exactFullVoxelSSE) at blockIdx * 8
            OptStatsOrDiag.Store2(blockIdx * 8u, uint2(asuint(gs_ep0Out.x), asuint(exactTotal)));
        }
    }
#endif
}

#else
// =========================================================================
// SPECIALIZED PATH B: OPT_G == 3 (M10: 27 nodes) & OPT_G == 4 (M9: 64 nodes)
// Single-pass X-streaming + Parallel Separable Y/Z + Parallel G^-1 + Zero-Gram PCA!
// =========================================================================
static const uint kK = OPT_G * OPT_G * OPT_G;
static const uint kMaxWaves = (OPT_THREADS + 15u) / 16u;

groupshared vfloat4 gs_hx[8][8][OPT_G]; // 3 KiB (G=3) or 4 KiB (G=4), half size in FP16!
groupshared float4  gs_H[kK];
groupshared float4  gs_Y1[kK];
groupshared float4  gs_Y2[kK];
groupshared float4  gs_Ystar[kK];

groupshared float4  gs_wSum[kMaxWaves];
groupshared float4  gs_wMin[kMaxWaves];
groupshared float4  gs_wMax[kMaxWaves];
groupshared float4  gs_wCovD[kMaxWaves];
groupshared float   gs_wSc[kMaxWaves];

#if !OPT_FAST_ONLY
// Tree fallback when USE_WAVE == 0 (stripped in OPT_FAST_ONLY for max SM occupancy!)
groupshared float4  gs_tSum[OPT_THREADS];
groupshared float4  gs_tMin[OPT_THREADS];
groupshared float4  gs_tMax[OPT_THREADS];
groupshared float4  gs_tCovD[OPT_THREADS];
groupshared float   gs_tSc[OPT_THREADS];
groupshared float   gs_covT[kK][11];
groupshared float   gs_pMinT[kK];
groupshared float   gs_pMaxT[kK];
groupshared float   gs_excessT[kK];
groupshared float   gs_diagExact[OPT_THREADS];
#endif

// Parallel PCA & P1 reduction scratch
groupshared float   gs_cov[kMaxWaves][11]; // 10 sym covariance + 1 projEnergy
groupshared float4  gs_sharedMean;
groupshared float4  gs_sharedMin;
groupshared float4  gs_sharedMax;
groupshared float4  gs_sharedCovD;
groupshared float   gs_sharedEmin;
groupshared float   gs_sharedSc;
groupshared float4  gs_sharedAxisW;
groupshared uint    gs_sharedEp0;
groupshared uint    gs_sharedEp1;
groupshared uint    gs_sharedCgQ[kK];
groupshared uint    gs_earlyFlag;
groupshared float   gs_pMinW[kMaxWaves];
groupshared float   gs_pMaxW[kMaxWaves];
groupshared float   gs_excessW[kMaxWaves];
groupshared float   gs_refA[kMaxWaves][3];
groupshared float4  gs_refR0[kMaxWaves];
groupshared float4  gs_refR1[kMaxWaves];

float GetW1D(uint i, uint g)
{
#if OPT_G == 3
    return kW_8_3[i][g];
#else
    return kW_8_4[i][g];
#endif
}

float GetG1D(uint r, uint c)
{
#if OPT_G == 3
    return kG_8_3[r][c];
#else
    return kG_8_4[r][c];
#endif
}

float GetGinv1D(uint r, uint c)
{
#if OPT_G == 3
    return kGinv_8_3[r][c];
#else
    return kGinv_8_4[r][c];
#endif
}

float GetHsum1D(uint g)
{
#if OPT_G == 3
    return kHsum_8_3[g];
#else
    return kHsum_8_4[g];
#endif
}

// Parallel 3-pass separable G * gs_Y1 -> gs_Y2 (reusing gs_Y1/gs_Y2 scratch for dY!)
// Caller fills gs_Y1[k] = dY[k] for k < kK, then calls this; result is in gs_Y2[k] = (G dY)[k].
void ApplyG3D_InGS(uint tid)
{
    GroupMemoryBarrierWithGroupSync();
    if (tid < kK)
    {
        uint gx = tid % (uint)OPT_G;
        uint gy = (tid / (uint)OPT_G) % (uint)OPT_G;
        uint gz = tid / ((uint)OPT_G * (uint)OPT_G);
        uint baseZY = (gz * (uint)OPT_G + gy) * (uint)OPT_G;
        float4 acc = 0.0f;
        [unroll] for (uint k = 0; k < (uint)OPT_G; ++k) acc += GetG1D(gx, k) * gs_Y1[baseZY + k];
        gs_Y2[tid] = acc;
    }
    GroupMemoryBarrierWithGroupSync();
    if (tid < kK)
    {
        uint gx = tid % (uint)OPT_G;
        uint gy = (tid / (uint)OPT_G) % (uint)OPT_G;
        uint gz = tid / ((uint)OPT_G * (uint)OPT_G);
        float4 acc = 0.0f;
        [unroll] for (uint k = 0; k < (uint)OPT_G; ++k) acc += GetG1D(gy, k) * gs_Y2[(gz * (uint)OPT_G + k) * (uint)OPT_G + gx];
        gs_Y1[tid] = acc;
    }
    GroupMemoryBarrierWithGroupSync();
    if (tid < kK)
    {
        uint gx = tid % (uint)OPT_G;
        uint gy = (tid / (uint)OPT_G) % (uint)OPT_G;
        uint gz = tid / ((uint)OPT_G * (uint)OPT_G);
        float4 acc = 0.0f;
        [unroll] for (uint k = 0; k < (uint)OPT_G; ++k) acc += GetG1D(gz, k) * gs_Y1[(k * (uint)OPT_G + gy) * (uint)OPT_G + gx];
        gs_Y2[tid] = acc;
    }
    GroupMemoryBarrierWithGroupSync();
}

// Evaluate exact P1 analytical excess SSE = <dY, G dY>_w in parallel across kK threads.
// Uses gs_Y1 and gs_Y2 as scratch; returns exact SSE to all threads via gs_excessW[0].
float EvalExcessSSE_InGS(uint tid, float4 q0, float4 q1, float4 wVec)
{
    float4 myDY = 0.0f;
    if (tid < kK)
    {
        float4 yq = lerp(q0, q1, (float)gs_sharedCgQ[tid] * (1.0f / 255.0f));
        myDY = yq - gs_Ystar[tid];
        gs_Y1[tid] = myDY;
    }
    ApplyG3D_InGS(tid);

    float myTerm = (tid < kK) ? dot(myDY * wVec, gs_Y2[tid]) : 0.0f;
#if OPT_FAST_ONLY
    {
        float wSum = WaveActiveSum(myTerm);
        uint laneCount = WaveGetLaneCount();
        uint waveId = tid / laneCount;
        uint numWaves = (OPT_THREADS + laneCount - 1u) / laneCount;
        if (WaveIsFirstLane()) gs_excessW[waveId] = wSum;
        GroupMemoryBarrierWithGroupSync();
        if (tid == 0u)
        {
            float tot = 0.0f;
            for (uint w = 0; w < numWaves; ++w) tot += gs_excessW[w];
            gs_excessW[0] = max(0.0f, tot);
        }
        GroupMemoryBarrierWithGroupSync();
        return gs_excessW[0];
    }
#else
    if ((OptFlags & kOptFlagUseWave) != 0u)
    {
        float wSum = WaveActiveSum(myTerm);
        uint laneCount = WaveGetLaneCount();
        uint waveId = tid / laneCount;
        uint numWaves = (OPT_THREADS + laneCount - 1u) / laneCount;
        if (WaveIsFirstLane()) gs_excessW[waveId] = wSum;
        GroupMemoryBarrierWithGroupSync();
        if (tid == 0u)
        {
            float tot = 0.0f;
            for (uint w = 0; w < numWaves; ++w) tot += gs_excessW[w];
            gs_excessW[0] = max(0.0f, tot);
        }
        GroupMemoryBarrierWithGroupSync();
        return gs_excessW[0];
    }
    else
    {
        if (tid < kK) gs_excessT[tid] = myTerm;
        GroupMemoryBarrierWithGroupSync();
        if (tid == 0u)
        {
            float tot = 0.0f;
            for (uint k = 0; k < kK; ++k) tot += gs_excessT[k];
            gs_excessW[0] = max(0.0f, tot);
        }
        GroupMemoryBarrierWithGroupSync();
        return gs_excessW[0];
    }
#endif
}

void WriteBlockOutput(uint tid, uint baseOff)
{
#if OPT_G == 4
    // 72 bytes = 18 uints (always 4-byte aligned)
    if (tid == 0u)
    {
        OutputBlocks.Store2(baseOff, uint2(gs_sharedEp0, gs_sharedEp1));
    }
    if (tid < 16u)
    {
        uint i = tid * 4u;
        uint packed = gs_sharedCgQ[i] | (gs_sharedCgQ[i + 1u] << 8) | (gs_sharedCgQ[i + 2u] << 16) | (gs_sharedCgQ[i + 3u] << 24);
        OutputBlocks.Store(baseOff + 8u + tid * 4u, packed);
    }
#else
    // G=3: 36B aligned or 35B tight
    if ((BlockStrideBytes & 3u) == 0u)
    {
        if (tid == 0u)
            OutputBlocks.Store2(baseOff, uint2(gs_sharedEp0, gs_sharedEp1));
        if (tid < 7u)
        {
            uint i = tid * 4u;
            uint b0 = gs_sharedCgQ[i];
            uint b1 = (i + 1u < 27u) ? gs_sharedCgQ[i + 1u] : 0u;
            uint b2 = (i + 2u < 27u) ? gs_sharedCgQ[i + 2u] : 0u;
            uint b3 = (i + 3u < 27u) ? gs_sharedCgQ[i + 3u] : 0u;
            OutputBlocks.Store(baseOff + 8u + tid * 4u, b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
    }
    else if (tid == 0u)
    {
        // Fast word-packed tight 35-byte ByteAddressBuffer write!
        // Packs all 35 bytes into 9 uint32s -> only 2 boundary atomics instead of 58!
        uint w[9];
        w[0] = gs_sharedEp0;
        w[1] = gs_sharedEp1;
        [unroll]
        for (uint j = 0; j < 6u; ++j)
        {
            uint i = j * 4u;
            w[2u + j] = gs_sharedCgQ[i] | (gs_sharedCgQ[i + 1u] << 8) | (gs_sharedCgQ[i + 2u] << 16) | (gs_sharedCgQ[i + 3u] << 24);
        }
        w[8] = gs_sharedCgQ[24] | (gs_sharedCgQ[25] << 8) | (gs_sharedCgQ[26] << 16);

        uint shift = (baseOff & 3u) * 8u;
        uint aligned = baseOff & ~3u;
        if (shift == 0u)
        {
            // Starts aligned: write 8 full aligned uints directly, 1 atomic for trailing 3 bytes!
            OutputBlocks.Store4(aligned, uint4(w[0], w[1], w[2], w[3]));
            OutputBlocks.Store4(aligned + 16u, uint4(w[4], w[5], w[6], w[7]));
            uint dummy;
            OutputBlocks.InterlockedAnd(aligned + 32u, 0xFF000000u, dummy);
            OutputBlocks.InterlockedOr(aligned + 32u, w[8] & 0x00FFFFFFu, dummy);
        }
        else
        {
            uint invSh = 32u - shift;
            uint maskLo = 0xFFFFFFFFu << shift;
            uint dummy;
            // First partial word (atomic)
            OutputBlocks.InterlockedAnd(aligned, ~maskLo, dummy);
            OutputBlocks.InterlockedOr(aligned, (w[0] << shift) & maskLo, dummy);
            // 7 completely owned interior aligned uints (direct Store, ZERO atomics!)
            [unroll]
            for (uint j = 0; j < 7u; ++j)
            {
                uint combined = (w[j] >> invSh) | (w[j + 1u] << shift);
                OutputBlocks.Store(aligned + 4u + j * 4u, combined);
            }
            // Tail bytes [aligned+32 .. baseOff+34]:
            //   o=1 -> aligned+32 has B[31..34] (full word, 0 extra bytes)
            //   o=2 -> aligned+32 has B[30..33] (full word), aligned+36 has B[34] (1 byte atomic)
            //   o=3 -> aligned+32 has B[29..32] (full word), aligned+36 has B[33..34] (2 bytes atomic)
            uint o = baseOff & 3u;
            uint tailWord8 = (w[7] >> invSh) | (w[8] << shift);
            OutputBlocks.Store(aligned + 32u, tailWord8);
            if (o > 1u)
            {
                uint hiBits = (o - 1u) * 8u;
                uint hiMask = (1u << hiBits) - 1u;
                OutputBlocks.InterlockedAnd(aligned + 36u, ~hiMask, dummy);
                OutputBlocks.InterlockedOr(aligned + 36u, (w[8] >> invSh) & hiMask, dummy);
            }
        }
    }
#endif
}

[numthreads(OPT_THREADS, 1, 1)]
void EncodeControlGridOptCS(uint3 groupId : SV_GroupID, uint tid : SV_GroupIndex)
{
    if (groupId.x >= BlocksX || groupId.y >= BlocksY || groupId.z >= BlocksZ)
        return;

    const uint3 blockOrigin = groupId * 8u;
    const uint3 outDim = (FullBlocksDim.x > 0u) ? FullBlocksDim : uint3(BlocksX, BlocksY, BlocksZ);
    const uint3 outCoord = groupId + BlockOffset;
    const uint blockIdx = (outCoord.z * outDim.y + outCoord.y) * outDim.x + outCoord.x;
    const uint baseOff = blockIdx * BlockStrideBytes;

    const float4 wVec = float4(1.0f, 1.0f, 1.0f, AlphaWeight);
    const float4 sqrtW = float4(1.0f, 1.0f, 1.0f, sqrt(AlphaWeight));
    const float  invN = 1.0f / 512.0f;
    const float4 kShift = float4(0.5f, 0.5f, 0.5f, 0.5f);

    // =========================================================================
    // Step 1: Single-pass X-contiguous voxel load + 1D X-projection + stats
    // =========================================================================
    float4 lSum = 0.0f;
    float4 lMin = float4(1e10f, 1e10f, 1e10f, 1e10f);
    float4 lMax = float4(-1e10f, -1e10f, -1e10f, -1e10f);
    float4 lSumXD = 0.0f;
    float  lSumSqW = 0.0f;

    // 64 rows of 8 X-voxels:
    //   OPT_THREADS=64  -> each thread processes 1 full row (y=tid&7, z=tid>>3) directly into gs_hx!
    //   OPT_THREADS=128 -> 2 threads per row (half-row each); wait: for simplicity and zero contention,
    //                      when OPT_THREADS>=64, threads 0..63 handle the 64 rows OR we split and combine!
    //   Better: for 64T, 1 thread/row (zero extra barrier!). For 128T/256T, 2/4 threads per row + wave sum!
#if OPT_THREADS == 32
    // 32 threads (1 single wave!) -> each thread handles 2 contiguous X-rows (16 voxels)!
    {
        [unroll]
        for (uint r = 0; r < 2u; ++r)
        {
            uint rowIdx = tid * 2u + r;
            uint ly = rowIdx & 7u;
            uint lz = rowIdx >> 3;
            float4 hx[OPT_G];
            [unroll] for (uint gx = 0; gx < (uint)OPT_G; ++gx) hx[gx] = 0.0f;

            [unroll]
            for (uint lx = 0; lx < 8u; ++lx)
            {
                vfloat4 vf = (vfloat4)LoadOrGenVoxel(blockOrigin + uint3(lx, ly, lz));
                float4 v = (float4)vf;
                lSum += v;
                lMin = min(lMin, v);
                lMax = max(lMax, v);
                float4 vs = v - kShift;
                lSumSqW += dot(vs * vs, wVec);
                lSumXD += vs * vs.w;

                [unroll]
                for (uint gx = 0; gx < (uint)OPT_G; ++gx)
                {
                    float w = GetW1D(lx, gx);
                    if (w != 0.0f) hx[gx] += v * w;
                }
            }
            [unroll]
            for (uint gx = 0; gx < (uint)OPT_G; ++gx) gs_hx[lz][ly][gx] = (vfloat4)hx[gx];
        }
    }
#elif OPT_THREADS == 64
    {
        uint ly = tid & 7u;
        uint lz = tid >> 3;
        float4 hx[OPT_G];
        [unroll] for (uint gx = 0; gx < (uint)OPT_G; ++gx) hx[gx] = 0.0f;

        [unroll]
        for (uint lx = 0; lx < 8u; ++lx)
        {
            vfloat4 vf = (vfloat4)LoadOrGenVoxel(blockOrigin + uint3(lx, ly, lz));
            float4 v = (float4)vf;
            lSum += v;
            lMin = min(lMin, v);
            lMax = max(lMax, v);
            float4 vs = v - kShift;
            lSumSqW += dot(vs * vs, wVec);
            lSumXD += vs * vs.w;

            [unroll]
            for (uint gx = 0; gx < (uint)OPT_G; ++gx)
            {
                float w = GetW1D(lx, gx);
                if (w != 0.0f) hx[gx] += v * w;
            }
        }
        [unroll]
        for (uint gx = 0; gx < (uint)OPT_G; ++gx) gs_hx[lz][ly][gx] = (vfloat4)hx[gx];
    }
#else
    // OPT_THREADS == 128 (2 threads/row) or 256 (4 threads/row)
    {
        const uint threadsPerRow = OPT_THREADS / 64u;
        const uint xChunk = 8u / threadsPerRow;
        uint rowIdx = tid / threadsPerRow;
        uint subIdx = tid % threadsPerRow;
        uint ly = rowIdx & 7u;
        uint lz = rowIdx >> 3;
        uint lxBase = subIdx * xChunk;

        float4 hx[OPT_G];
        [unroll] for (uint gx = 0; gx < (uint)OPT_G; ++gx) hx[gx] = 0.0f;

        [unroll]
        for (uint dx = 0; dx < xChunk; ++dx)
        {
            uint lx = lxBase + dx;
            vfloat4 vf = (vfloat4)LoadOrGenVoxel(blockOrigin + uint3(lx, ly, lz));
            float4 v = (float4)vf;
            lSum += v;
            lMin = min(lMin, v);
            lMax = max(lMax, v);
            float4 vs = v - kShift;
            lSumSqW += dot(vs * vs, wVec);
            lSumXD += vs * vs.w;

            [unroll]
            for (uint gx = 0; gx < (uint)OPT_G; ++gx)
            {
                float w = GetW1D(lx, gx);
                if (w != 0.0f) hx[gx] += v * w;
            }
        }

        // Threads sharing the same row are ALWAYS consecutive lanes within the same wave!
        uint laneId = WaveGetLaneIndex();
        uint rowBaseLane = laneId - subIdx;
        [unroll]
        for (uint gx = 0; gx < (uint)OPT_G; ++gx)
        {
            float4 rowSum = hx[gx];
            [unroll]
            for (uint s = 1u; s < threadsPerRow; ++s)
                rowSum += WaveReadLaneAt(hx[gx], rowBaseLane + s);
            if (subIdx == 0u)
                gs_hx[lz][ly][gx] = (vfloat4)rowSum;
        }
    }
#endif

    // Reduce block statistics (sum, min, max, covD, Sc)
#if OPT_FAST_ONLY
    {
        float4 wSum   = WaveActiveSum(lSum);
        float4 wMin   = WaveActiveMin(lMin);
        float4 wMax   = WaveActiveMax(lMax);
        float4 wCovD  = WaveActiveSum(lSumXD);
        float  wSc    = WaveActiveSum(lSumSqW);
        uint laneCount = WaveGetLaneCount();
        uint waveId = tid / laneCount;
        uint numWaves = (OPT_THREADS + laneCount - 1u) / laneCount;
        if (WaveIsFirstLane())
        {
            gs_wSum[waveId]  = wSum;
            gs_wMin[waveId]  = wMin;
            gs_wMax[waveId]  = wMax;
            gs_wCovD[waveId] = wCovD;
            gs_wSc[waveId]   = wSc;
        }
        GroupMemoryBarrierWithGroupSync(); // Barrier #1 (syncs gs_hx AND wave stats!)

        if (tid == 0u)
        {
            float4 s = gs_wSum[0], mn = gs_wMin[0], mx = gs_wMax[0], cd = gs_wCovD[0];
            float sc = gs_wSc[0];
            for (uint w = 1u; w < numWaves; ++w)
            {
                s += gs_wSum[w]; mn = min(mn, gs_wMin[w]); mx = max(mx, gs_wMax[w]);
                cd += gs_wCovD[w]; sc += gs_wSc[w];
            }
            float4 mean = s * invN;
            float4 meanS = mean - kShift;
            gs_sharedMean = mean;
            gs_sharedMin  = mn;
            gs_sharedMax  = mx;
            gs_sharedCovD = cd * invN - meanS * meanS.w;
            gs_sharedSc   = max(0.0f, sc - 512.0f * dot(meanS * meanS, wVec));
            float4 span = mx - mn;
            gs_earlyFlag = (max(max(span.x, span.y), max(span.z, span.w)) < 1e-4f) ? 1u : 0u;
        }
    }
#else
    if ((OptFlags & kOptFlagUseWave) != 0u)
    {
        float4 wSum   = WaveActiveSum(lSum);
        float4 wMin   = WaveActiveMin(lMin);
        float4 wMax   = WaveActiveMax(lMax);
        float4 wCovD  = WaveActiveSum(lSumXD);
        float  wSc    = WaveActiveSum(lSumSqW);
        uint laneCount = WaveGetLaneCount();
        uint waveId = tid / laneCount;
        uint numWaves = (OPT_THREADS + laneCount - 1u) / laneCount;
        if (WaveIsFirstLane())
        {
            gs_wSum[waveId]  = wSum;
            gs_wMin[waveId]  = wMin;
            gs_wMax[waveId]  = wMax;
            gs_wCovD[waveId] = wCovD;
            gs_wSc[waveId]   = wSc;
        }
        GroupMemoryBarrierWithGroupSync(); // Barrier #1 (syncs gs_hx AND wave stats!)

        if (tid == 0u)
        {
            float4 s = gs_wSum[0], mn = gs_wMin[0], mx = gs_wMax[0], cd = gs_wCovD[0];
            float sc = gs_wSc[0];
            for (uint w = 1u; w < numWaves; ++w)
            {
                s += gs_wSum[w]; mn = min(mn, gs_wMin[w]); mx = max(mx, gs_wMax[w]);
                cd += gs_wCovD[w]; sc += gs_wSc[w];
            }
            float4 mean = s * invN;
            float4 meanS = mean - kShift;
            gs_sharedMean = mean;
            gs_sharedMin  = mn;
            gs_sharedMax  = mx;
            gs_sharedCovD = cd * invN - meanS * meanS.w;
            gs_sharedSc   = max(0.0f, sc - 512.0f * dot(meanS * meanS, wVec));
            float4 span = mx - mn;
            gs_earlyFlag = (max(max(span.x, span.y), max(span.z, span.w)) < 1e-4f) ? 1u : 0u;
        }
    }
    else
    {
        gs_tSum[tid]  = lSum;
        gs_tMin[tid]  = lMin;
        gs_tMax[tid]  = lMax;
        gs_tCovD[tid] = lSumXD;
        gs_tSc[tid]   = lSumSqW;
        GroupMemoryBarrierWithGroupSync();
        [unroll]
        for (uint stride = OPT_THREADS >> 1; stride > 0u; stride >>= 1)
        {
            if (tid < stride)
            {
                gs_tSum[tid]  += gs_tSum[tid + stride];
                gs_tMin[tid]   = min(gs_tMin[tid], gs_tMin[tid + stride]);
                gs_tMax[tid]   = max(gs_tMax[tid], gs_tMax[tid + stride]);
                gs_tCovD[tid] += gs_tCovD[tid + stride];
                gs_tSc[tid]   += gs_tSc[tid + stride];
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (tid == 0u)
        {
            float4 mean = gs_tSum[0] * invN;
            float4 meanS = mean - kShift;
            gs_sharedMean = mean;
            gs_sharedMin  = gs_tMin[0];
            gs_sharedMax  = gs_tMax[0];
            gs_sharedCovD = gs_tCovD[0] * invN - meanS * meanS.w;
            gs_sharedSc   = max(0.0f, gs_tSc[0] - 512.0f * dot(meanS * meanS, wVec));
            float4 span = gs_tMax[0] - gs_tMin[0];
            gs_earlyFlag = (max(max(span.x, span.y), max(span.z, span.w)) < 1e-4f) ? 1u : 0u;
        }
    }
#endif

    // =========================================================================
    // Step 2: Parallel Y+Z Projection H[gz][gy][gx] (tid < kK)
    // =========================================================================
    if (tid < kK)
    {
        uint gx = tid % (uint)OPT_G;
        uint gy = (tid / (uint)OPT_G) % (uint)OPT_G;
        uint gz = tid / ((uint)OPT_G * (uint)OPT_G);

        float4 accZ = 0.0f;
        [unroll]
        for (uint lz = 0; lz < 8u; ++lz)
        {
            float wz = GetW1D(lz, gz);
            if (wz != 0.0f)
            {
                float4 accY = 0.0f;
                [unroll]
                for (uint ly = 0; ly < 8u; ++ly)
                {
                    float wy = GetW1D(ly, gy);
                    if (wy != 0.0f)
                        accY += (float4)gs_hx[lz][ly][gx] * wy;
                }
                accZ += accY * wz;
            }
        }
        gs_H[tid] = accZ;
    }
    GroupMemoryBarrierWithGroupSync(); // Barrier #2 (also syncs gs_earlyFlag!)

    // P5: Instant constant/empty block early exit!
    if (gs_earlyFlag != 0u)
    {
        if (tid == 0u)
        {
            uint cP = PackRGBA8(gs_sharedMean);
            gs_sharedEp0 = cP;
            gs_sharedEp1 = cP;
            if ((OptFlags & kOptFlagTrackStats) != 0u)
            {
                uint dummy;
                OptStatsOrDiag.InterlockedAdd(4u, 1u, dummy);
            }
        }
        if (tid < kK) gs_sharedCgQ[tid] = 0u;
        GroupMemoryBarrierWithGroupSync();
        WriteBlockOutput(tid, baseOff);
        return;
    }

    // =========================================================================
    // Step 3: Parallel Separable Solve Y* = G^-1 H (3 tiny 1D passes!)
    // =========================================================================
    if (tid < kK)
    {
        uint gx = tid % (uint)OPT_G;
        uint gy = (tid / (uint)OPT_G) % (uint)OPT_G;
        uint gz = tid / ((uint)OPT_G * (uint)OPT_G);
        uint baseZY = (gz * (uint)OPT_G + gy) * (uint)OPT_G;
        float4 acc = 0.0f;
        [unroll] for (uint k = 0; k < (uint)OPT_G; ++k) acc += GetGinv1D(gx, k) * gs_H[baseZY + k];
        gs_Y1[tid] = acc;
    }
    GroupMemoryBarrierWithGroupSync(); // Barrier #3

    if (tid < kK)
    {
        uint gx = tid % (uint)OPT_G;
        uint gy = (tid / (uint)OPT_G) % (uint)OPT_G;
        uint gz = tid / ((uint)OPT_G * (uint)OPT_G);
        float4 acc = 0.0f;
        [unroll] for (uint k = 0; k < (uint)OPT_G; ++k) acc += GetGinv1D(gy, k) * gs_Y1[(gz * (uint)OPT_G + k) * (uint)OPT_G + gx];
        gs_Y2[tid] = acc;
    }
    GroupMemoryBarrierWithGroupSync(); // Barrier #4

    float4 myYstar = 0.0f;
    float4 myH = 0.0f;
    float  myHsum = 0.0f;
    if (tid < kK)
    {
        uint gx = tid % (uint)OPT_G;
        uint gy = (tid / (uint)OPT_G) % (uint)OPT_G;
        uint gz = tid / ((uint)OPT_G * (uint)OPT_G);
        float4 acc = 0.0f;
        [unroll] for (uint k = 0; k < (uint)OPT_G; ++k) acc += GetGinv1D(gz, k) * gs_Y2[(k * (uint)OPT_G + gy) * (uint)OPT_G + gx];
        myYstar = acc;
        gs_Ystar[tid] = acc;
        myH = gs_H[tid];
        myHsum = GetHsum1D(gx) * GetHsum1D(gy) * GetHsum1D(gz);
    }

    // =========================================================================
    // Step 4: Parallel Zero-Gram Projected Weighted PCA + Exact Emin
    // =========================================================================
    float c11[11];
    [unroll] for (uint j = 0; j < 11u; ++j) c11[j] = 0.0f;
    if (tid < kK)
    {
        float4 mean = gs_sharedMean;
        float4 yc = (myYstar - mean) * sqrtW;
        float4 hc = (myH - myHsum * mean) * sqrtW;
        float4 rhs = ((OptFlags & kOptFlagUnweightedPca) != 0u) ? yc : hc;
        c11[0] = yc.x * rhs.x; c11[1] = yc.x * rhs.y; c11[2] = yc.x * rhs.z; c11[3] = yc.x * rhs.w;
        c11[4] = yc.y * rhs.y; c11[5] = yc.y * rhs.z; c11[6] = yc.y * rhs.w;
        c11[7] = yc.z * rhs.z; c11[8] = yc.z * rhs.w; c11[9] = yc.w * rhs.w;
        c11[10] = dot(yc, hc); // Exact projected energy <Y*_c, H_c>_w!
    }

#if OPT_FAST_ONLY
    {
        uint laneCount = WaveGetLaneCount();
        uint waveId = tid / laneCount;
        uint numWaves = (OPT_THREADS + laneCount - 1u) / laneCount;
        float wc[11];
        [unroll] for (uint j = 0; j < 11u; ++j) wc[j] = WaveActiveSum(c11[j]);
        if (WaveIsFirstLane())
        {
            [unroll] for (uint j = 0; j < 11u; ++j) gs_cov[waveId][j] = wc[j];
        }
        GroupMemoryBarrierWithGroupSync(); // Barrier #5
        if (tid == 0u)
        {
            float tot[11];
            [unroll] for (uint j = 0; j < 11u; ++j) tot[j] = gs_cov[0][j];
            for (uint w = 1u; w < numWaves; ++w)
                [unroll] for (uint j = 0; j < 11u; ++j) tot[j] += gs_cov[w][j];

            gs_sharedEmin = max(0.0f, gs_sharedSc - tot[10]);

            float4x4 C;
            C[0] = float4(tot[0], tot[1], tot[2], tot[3]);
            C[1] = float4(tot[1], tot[4], tot[5], tot[6]);
            C[2] = float4(tot[2], tot[5], tot[7], tot[8]);
            C[3] = float4(tot[3], tot[6], tot[8], tot[9]);
            gs_sharedAxisW = PrincipalAxis4x4(C, (gs_sharedMax - gs_sharedMin) * sqrtW);
        }
    }
#else
    if ((OptFlags & kOptFlagUseWave) != 0u)
    {
        uint laneCount = WaveGetLaneCount();
        uint waveId = tid / laneCount;
        uint numWaves = (OPT_THREADS + laneCount - 1u) / laneCount;
        float wc[11];
        [unroll] for (uint j = 0; j < 11u; ++j) wc[j] = WaveActiveSum(c11[j]);
        if (WaveIsFirstLane())
        {
            [unroll] for (uint j = 0; j < 11u; ++j) gs_cov[waveId][j] = wc[j];
        }
        GroupMemoryBarrierWithGroupSync(); // Barrier #5
        if (tid == 0u)
        {
            float tot[11];
            [unroll] for (uint j = 0; j < 11u; ++j) tot[j] = gs_cov[0][j];
            for (uint w = 1u; w < numWaves; ++w)
                [unroll] for (uint j = 0; j < 11u; ++j) tot[j] += gs_cov[w][j];

            gs_sharedEmin = max(0.0f, gs_sharedSc - tot[10]);

            float4x4 C;
            C[0] = float4(tot[0], tot[1], tot[2], tot[3]);
            C[1] = float4(tot[1], tot[4], tot[5], tot[6]);
            C[2] = float4(tot[2], tot[5], tot[7], tot[8]);
            C[3] = float4(tot[3], tot[6], tot[8], tot[9]);
            gs_sharedAxisW = PrincipalAxis4x4(C, (gs_sharedMax - gs_sharedMin) * sqrtW);
        }
    }
    else
    {
        if (tid < kK)
            [unroll] for (uint j = 0; j < 11u; ++j) gs_covT[tid][j] = c11[j];
        GroupMemoryBarrierWithGroupSync();
        if (tid == 0u)
        {
            float tot[11] = { 0,0,0,0,0,0,0,0,0,0,0 };
            for (uint k = 0; k < kK; ++k)
                [unroll] for (uint j = 0; j < 11u; ++j) tot[j] += gs_covT[k][j];
            gs_sharedEmin = max(0.0f, gs_sharedSc - tot[10]);
            float4x4 C;
            C[0] = float4(tot[0], tot[1], tot[2], tot[3]);
            C[1] = float4(tot[1], tot[4], tot[5], tot[6]);
            C[2] = float4(tot[2], tot[5], tot[7], tot[8]);
            C[3] = float4(tot[3], tot[6], tot[8], tot[9]);
            gs_sharedAxisW = PrincipalAxis4x4(C, (gs_sharedMax - gs_sharedMin) * sqrtW);
        }
    }
#endif
    GroupMemoryBarrierWithGroupSync(); // Barrier #6 (syncs gs_sharedEmin, gs_sharedAxisW, gs_Ystar)

    // =========================================================================
    // E8: P9 Temporal Reuse Check (if enabled)
    // =========================================================================
    if ((OptFlags & kOptFlagTemporalReuse) != 0u)
    {
        if (tid == 0u)
        {
            gs_sharedEp0 = LoadUnalignedU32(PrevOutputBlocks, baseOff);
            gs_sharedEp1 = LoadUnalignedU32(PrevOutputBlocks, baseOff + 4u);
        }
        if (tid < kK)
        {
            gs_sharedCgQ[tid] = LoadByteBAB(PrevOutputBlocks, baseOff + 8u + tid);
        }
        GroupMemoryBarrierWithGroupSync();
        float prevExcess = EvalExcessSSE_InGS(tid, UnpackRGBA8(gs_sharedEp0), UnpackRGBA8(gs_sharedEp1), wVec);
        float prevTotalSSE = gs_sharedEmin + prevExcess;
        float threshSSE = TemporalThresholdSq * (512.0f * (3.0f + AlphaWeight));
        if (prevTotalSSE <= threshSSE)
        {
            if (tid == 0u && (OptFlags & kOptFlagTrackStats) != 0u)
            {
                uint dummy;
                OptStatsOrDiag.InterlockedAdd(0u, 1u, dummy);
            }
            WriteBlockOutput(tid, baseOff);
            return;
        }
    }

    // =========================================================================
    // Step 5: Endpoints + Direct P3 Fitting Fusion c = proj(Y*)
    // =========================================================================
    bool usePcaEndpoints = true;
    if ((OptFlags & kOptFlagEndpointMinMax) != 0u)
    {
        if (tid == 0u)
        {
            gs_sharedEp0 = PackRGBA8(gs_sharedMin);
            gs_sharedEp1 = PackRGBA8(gs_sharedMax);
        }
        usePcaEndpoints = false;
    }
    else if ((OptFlags & kOptFlagEndpointDensity) != 0u)
    {
        if (tid == 0u)
        {
            float4 de0, de1;
            bool ok = ComputeDensityGuidedEndpoints(gs_sharedMean, gs_sharedCovD, gs_sharedMin.w, gs_sharedMax.w, de0, de1);
            gs_earlyFlag = ok ? 1u : 0u;
            if (ok)
            {
                gs_sharedEp0 = PackRGBA8(de0);
                gs_sharedEp1 = PackRGBA8(de1);
            }
        }
        GroupMemoryBarrierWithGroupSync();
        usePcaEndpoints = (gs_earlyFlag == 0u);
    }

    if (usePcaEndpoints)
    {
        float pMinL = 1e10f;
        float pMaxL = -1e10f;
        if (tid < kK)
        {
            float pk = dot((myYstar - gs_sharedMean) * sqrtW, gs_sharedAxisW);
            pMinL = pk;
            pMaxL = pk;
        }
#if OPT_FAST_ONLY
        {
            float wMn = WaveActiveMin(pMinL);
            float wMx = WaveActiveMax(pMaxL);
            uint laneCount = WaveGetLaneCount();
            uint waveId = tid / laneCount;
            uint numWaves = (OPT_THREADS + laneCount - 1u) / laneCount;
            if (WaveIsFirstLane()) { gs_pMinW[waveId] = wMn; gs_pMaxW[waveId] = wMx; }
            GroupMemoryBarrierWithGroupSync();
            if (tid == 0u)
            {
                float mn = gs_pMinW[0], mx = gs_pMaxW[0];
                for (uint w = 1u; w < numWaves; ++w) { mn = min(mn, gs_pMinW[w]); mx = max(mx, gs_pMaxW[w]); }
                float4 axisRaw = gs_sharedAxisW / sqrtW;
                gs_sharedEp0 = PackRGBA8(saturate(gs_sharedMean + mn * axisRaw));
                gs_sharedEp1 = PackRGBA8(saturate(gs_sharedMean + mx * axisRaw));
            }
        }
#else
        if ((OptFlags & kOptFlagUseWave) != 0u)
        {
            float wMn = WaveActiveMin(pMinL);
            float wMx = WaveActiveMax(pMaxL);
            uint laneCount = WaveGetLaneCount();
            uint waveId = tid / laneCount;
            uint numWaves = (OPT_THREADS + laneCount - 1u) / laneCount;
            if (WaveIsFirstLane()) { gs_pMinW[waveId] = wMn; gs_pMaxW[waveId] = wMx; }
            GroupMemoryBarrierWithGroupSync();
            if (tid == 0u)
            {
                float mn = gs_pMinW[0], mx = gs_pMaxW[0];
                for (uint w = 1u; w < numWaves; ++w) { mn = min(mn, gs_pMinW[w]); mx = max(mx, gs_pMaxW[w]); }
                float4 axisRaw = gs_sharedAxisW / sqrtW;
                gs_sharedEp0 = PackRGBA8(saturate(gs_sharedMean + mn * axisRaw));
                gs_sharedEp1 = PackRGBA8(saturate(gs_sharedMean + mx * axisRaw));
            }
        }
        else
        {
            if (tid < kK) { gs_pMinT[tid] = pMinL; gs_pMaxT[tid] = pMaxL; }
            GroupMemoryBarrierWithGroupSync();
            if (tid == 0u)
            {
                float mn = 1e10f, mx = -1e10f;
                for (uint k = 0; k < kK; ++k) { mn = min(mn, gs_pMinT[k]); mx = max(mx, gs_pMaxT[k]); }
                float4 axisRaw = gs_sharedAxisW / sqrtW;
                gs_sharedEp0 = PackRGBA8(saturate(gs_sharedMean + mn * axisRaw));
                gs_sharedEp1 = PackRGBA8(saturate(gs_sharedMean + mx * axisRaw));
            }
        }
#endif
    }
    GroupMemoryBarrierWithGroupSync();

    float4 q0 = UnpackRGBA8(gs_sharedEp0);
    float4 q1 = UnpackRGBA8(gs_sharedEp1);
    if (tid < kK)
    {
        float4 dir = q1 - q0;
        float4 dirW = dir * wVec;
        float dir2 = dot(dir, dirW);
        float ck = (dir2 > 1e-8f) ? saturate(dot(myYstar - q0, dirW) / dir2) : 0.0f;
        gs_sharedCgQ[tid] = (uint)round(ck * 255.0f);
    }
    GroupMemoryBarrierWithGroupSync();

    // =========================================================================
    // Step 6: P1 Excess SSE + P5 Selective Analytical Endpoint Refit
    // =========================================================================
    float excessSSE = 0.0f;
    if ((OptFlags & (kOptFlagSelectiveRefine | kOptFlagAlwaysRefine | kOptFlagWriteDiag)) != 0u)
    {
        excessSSE = EvalExcessSSE_InGS(tid, q0, q1, wVec);
    }

    if ((OptFlags & (kOptFlagSelectiveRefine | kOptFlagAlwaysRefine)) != 0u)
    {
        float refThresh = RefineThresholdSq * (512.0f * (3.0f + AlphaWeight));
        if ((OptFlags & kOptFlagAlwaysRefine) != 0u || excessSSE > refThresh)
        {
            // Parallel O(K) analytical 2x2 endpoint refit using G and H!
            float myA = 0.0f, myB = 0.0f;
            if (tid < kK)
            {
                myB = (float)gs_sharedCgQ[tid] * (1.0f / 255.0f);
                myA = 1.0f - myB;
                gs_Y1[tid] = float4(myA, myB, 0.0f, 0.0f);
            }
            ApplyG3D_InGS(tid); // gs_Y2[tid].xy = (G*a, G*b)!

            float lA00 = 0.0f, lA01 = 0.0f, lA11 = 0.0f;
            float4 lR0 = 0.0f, lR1 = 0.0f;
            if (tid < kK)
            {
                float ga = gs_Y2[tid].x;
                float gb = gs_Y2[tid].y;
                lA00 = myA * ga; lA01 = myA * gb; lA11 = myB * gb;
                lR0 = myA * myH; lR1 = myB * myH;
            }

            uint laneCount = WaveGetLaneCount();
            uint waveId = tid / laneCount;
            uint numWaves = (OPT_THREADS + laneCount - 1u) / laneCount;
            float wA00 = WaveActiveSum(lA00), wA01 = WaveActiveSum(lA01), wA11 = WaveActiveSum(lA11);
            float4 wR0 = WaveActiveSum(lR0), wR1 = WaveActiveSum(lR1);
            if (WaveIsFirstLane())
            {
                gs_refA[waveId][0] = wA00; gs_refA[waveId][1] = wA01; gs_refA[waveId][2] = wA11;
                gs_refR0[waveId] = wR0; gs_refR1[waveId] = wR1;
            }
            GroupMemoryBarrierWithGroupSync();

            uint oldEp0 = gs_sharedEp0;
            uint oldEp1 = gs_sharedEp1;
            uint oldCg = (tid < kK) ? gs_sharedCgQ[tid] : 0u;
            bool validDet = false;

            if (tid == 0u)
            {
                float A00 = 0, A01 = 0, A11 = 0;
                float4 R0 = 0, R1 = 0;
                for (uint w = 0; w < numWaves; ++w)
                {
                    A00 += gs_refA[w][0]; A01 += gs_refA[w][1]; A11 += gs_refA[w][2];
                    R0 += gs_refR0[w]; R1 += gs_refR1[w];
                }
                float det = A00 * A11 - A01 * A01;
                if (det > 1e-6f)
                {
                    float invDet = 1.0f / det;
                    gs_sharedEp0 = PackRGBA8(saturate((A11 * R0 - A01 * R1) * invDet));
                    gs_sharedEp1 = PackRGBA8(saturate((A00 * R1 - A01 * R0) * invDet));
                    gs_earlyFlag = 1u;
                }
                else
                {
                    gs_earlyFlag = 0u;
                }
            }
            GroupMemoryBarrierWithGroupSync();
            validDet = (gs_earlyFlag != 0u);
            if (validDet)
            {
                float4 cq0 = UnpackRGBA8(gs_sharedEp0);
                float4 cq1 = UnpackRGBA8(gs_sharedEp1);
                if (tid < kK)
                {
                    float4 dir = cq1 - cq0;
                    float4 dirW = dir * wVec;
                    float dir2 = dot(dir, dirW);
                    if (dir2 > 1e-8f)
                        gs_sharedCgQ[tid] = (uint)round(saturate(dot(myYstar - cq0, dirW) / dir2) * 255.0f);
                }
                GroupMemoryBarrierWithGroupSync();
                float candExcess = EvalExcessSSE_InGS(tid, cq0, cq1, wVec);
                if (candExcess >= excessSSE)
                {
                    // Revert cleanly if clamping prevented improvement
                    if (tid == 0u) { gs_sharedEp0 = oldEp0; gs_sharedEp1 = oldEp1; }
                    if (tid < kK) gs_sharedCgQ[tid] = oldCg;
                    GroupMemoryBarrierWithGroupSync();
                }
                else
                {
                    excessSSE = candExcess;
                }
            }
        }
        else if (tid == 0u && (OptFlags & kOptFlagTrackStats) != 0u)
        {
            uint dummy;
            OptStatsOrDiag.InterlockedAdd(4u, 1u, dummy);
        }
    }

    WriteBlockOutput(tid, baseOff);

#if !OPT_FAST_ONLY
    // Optional P1 Analytical-vs-Exact-Full-Voxel Verification Diagnostic (ONLY when WRITE_DIAG set!)
    if ((OptFlags & kOptFlagWriteDiag) != 0u)
    {
        float4 dq0 = UnpackRGBA8(gs_sharedEp0);
        float4 dq1 = UnpackRGBA8(gs_sharedEp1);
        float lExact = 0.0f;
        const uint voxPerT = 512u / OPT_THREADS;
        for (uint s = 0; s < voxPerT; ++s)
        {
            uint li = tid * voxPerT + s;
            uint lx = li & 7u;
            uint ly = (li >> 3) & 7u;
            uint lz = li >> 6;
            float4 v = LoadOrGenVoxel(blockOrigin + uint3(lx, ly, lz));
            float3 uvw = float3(lx, ly, lz) * (1.0f / 7.0f);
            float3 sc = uvw * (float)(OPT_G - 1u);
            uint3 g0 = min((uint3)floor(sc), (uint3)(OPT_G - 2u));
            uint3 g1 = g0 + 1u;
            float3 f = sc - float3(g0);
            uint g2 = OPT_G * OPT_G;
            float c000 = (float)gs_sharedCgQ[g0.z * g2 + g0.y * OPT_G + g0.x];
            float c100 = (float)gs_sharedCgQ[g0.z * g2 + g0.y * OPT_G + g1.x];
            float c010 = (float)gs_sharedCgQ[g0.z * g2 + g1.y * OPT_G + g0.x];
            float c110 = (float)gs_sharedCgQ[g0.z * g2 + g1.y * OPT_G + g1.x];
            float c001 = (float)gs_sharedCgQ[g1.z * g2 + g0.y * OPT_G + g0.x];
            float c101 = (float)gs_sharedCgQ[g1.z * g2 + g0.y * OPT_G + g1.x];
            float c011 = (float)gs_sharedCgQ[g1.z * g2 + g1.y * OPT_G + g0.x];
            float c111 = (float)gs_sharedCgQ[g1.z * g2 + g1.y * OPT_G + g1.x];
            float t = lerp(lerp(lerp(c000, c100, f.x), lerp(c010, c110, f.x), f.y),
                           lerp(lerp(c001, c101, f.x), lerp(c011, c111, f.x), f.y), f.z) * (1.0f / 255.0f);
            float4 diff = v - lerp(dq0, dq1, t);
            lExact += dot(diff * diff, wVec);
        }
        gs_diagExact[tid] = lExact;
        GroupMemoryBarrierWithGroupSync();
        if (tid == 0u)
        {
            float exactTotal = 0.0f;
            for (uint i = 0; i < OPT_THREADS; ++i) exactTotal += gs_diagExact[i];
            float analTotal = gs_sharedEmin + excessSSE;
            OptStatsOrDiag.Store2(blockIdx * 8u, uint2(asuint(analTotal), asuint(exactTotal)));
        }
    }
#endif
}
#endif
