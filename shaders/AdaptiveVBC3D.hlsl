// M12 Adaptive & Sparse VBC3D GPU Pipeline (Spec Section 8)
// 100% GPU-resident variable-length compression with ZERO CPU volume readback:
//   Pass 0: AdaptiveClearStatsCS
//   Pass 1: AdaptiveClassifyCS      (8^3 block classification & mode selection)
//   Pass 2: AdaptiveScanGroupsCS    (256-wide local exclusive prefix sum)
//   Pass 3: AdaptiveScanGroupSumsCS (group totals exclusive prefix sum)
//   Pass 4: AdaptiveAddGroupOffsetsCS (final BlockOffsetTable = uint2(offset, mode))
//   Pass 5: AdaptivePackCS          (variable-length payload packing)
//   Pass 6: AdaptiveDecodeCS        (optional Software Decode -> DecodedVolume)

#include "VBC3DExtCommon.hlsli"

Texture3D<float4>         SourceVolume      : register(t0);
StructuredBuffer<uint>    InBlockModes      : register(t1);
StructuredBuffer<uint>    InBlockSizes      : register(t2);
StructuredBuffer<uint>    InGroupSums       : register(t3);
StructuredBuffer<uint2>   InMetadata        : register(t4);
ByteAddressBuffer         InPayload         : register(t5);

RWStructuredBuffer<uint>  OutBlockModes     : register(u0);
RWStructuredBuffer<uint>  OutBlockSizes     : register(u1);
RWStructuredBuffer<uint>  OutGroupSums      : register(u2);
RWStructuredBuffer<uint2> OutMetadata       : register(u3);
RWByteAddressBuffer       OutPayload        : register(u4);
RWByteAddressBuffer       OutStats          : register(u5);
RWTexture3D<float4>       OutDecodedVolume  : register(u6);

cbuffer AdaptiveParams : register(b0)
{
    uint3 VolumeResolution;
    uint  BlocksX;

    uint  BlocksY;
    uint  BlocksZ;
    uint  TotalBlocks;
    uint  NumGroups;

    float ErrorThresholdSq;      // RMSE^2 threshold for RGBA (per-channel avg MSE)
    float AlphaWeight;
    uint  LossyEmpty;            // 0 = exact zero match only (Spec 8.3), 1 = density threshold
    float EmptyDensityThreshold;

    uint3 BlockOffset;
    uint  PayloadBaseOffset;

    uint3 FullBlocksDim;
    uint  PadTile1;
};

// Shared scratch for 8^3 block classification & packing
groupshared float4 gs_aSum[64];
groupshared float4 gs_aMin[64];
groupshared float4 gs_aMax[64];
groupshared float  gs_aCov[64][10];
groupshared float  gs_aFMin[64];
groupshared float  gs_aFMax[64];
groupshared float  gs_aErr[64];

groupshared float4 gs_aMean;
groupshared float4 gs_aAxisS;
groupshared float4 gs_aEp0;
groupshared float4 gs_aEp1;
groupshared uint   gs_aPack0;
groupshared uint   gs_aPack1;
groupshared uint   gs_aChosenMode;

groupshared float  gs_aT[512];
groupshared float  gs_aTmpX[256];
groupshared float  gs_aTmpY[128];
groupshared uint   gs_aCG[64];

// Shared scratch for 256-wide Blelloch prefix sum
groupshared uint   gs_scan[256];

float EvalP8(uint G, uint gIdx, uint bIdx)
{
    if (G == 2u) return kPinverse_8_2[gIdx][bIdx];
    if (G == 3u) return kPinverse_8_3[gIdx][bIdx];
    return kPinverse_8_4[gIdx][bIdx];
}

float SampleACG(uint G, float3 uvw)
{
    float3 s = saturate(uvw) * (float)(G - 1u);
    uint3 g0 = min((uint3)floor(s), (G - 2u).xxx);
    uint3 g1 = g0 + 1u;
    float3 f = s - float3(g0);
    uint g2 = G * G;
    float c000 = (float)gs_aCG[g0.z * g2 + g0.y * G + g0.x];
    float c100 = (float)gs_aCG[g0.z * g2 + g0.y * G + g1.x];
    float c010 = (float)gs_aCG[g0.z * g2 + g1.y * G + g0.x];
    float c110 = (float)gs_aCG[g0.z * g2 + g1.y * G + g1.x];
    float c001 = (float)gs_aCG[g1.z * g2 + g0.y * G + g0.x];
    float c101 = (float)gs_aCG[g1.z * g2 + g0.y * G + g1.x];
    float c011 = (float)gs_aCG[g1.z * g2 + g1.y * G + g0.x];
    float c111 = (float)gs_aCG[g1.z * g2 + g1.y * G + g1.x];
    float c00 = lerp(c000, c100, f.x);
    float c10 = lerp(c010, c110, f.x);
    float c01 = lerp(c001, c101, f.x);
    float c11 = lerp(c011, c111, f.x);
    return lerp(lerp(c00, c10, f.y), lerp(c01, c11, f.y), f.z) * (1.0 / 255.0);
}

void FitControlGrid8InGS(uint gi, uint G)
{
    // Pass X: 64 threads (z, y) -> G outputs
    uint z = gi >> 3;
    uint y = gi & 7u;
    uint rowBase = (z * 8u + y) * 8u;
    for (uint gx = 0; gx < G; ++gx)
    {
        float acc = 0.0;
        [unroll]
        for (uint x = 0; x < 8u; ++x) acc += EvalP8(G, gx, x) * gs_aT[rowBase + x];
        gs_aTmpX[(z * 8u + y) * G + gx] = acc;
    }
    GroupMemoryBarrierWithGroupSync();

    // Pass Y: 8 * G threads
    if (gi < 8u * G)
    {
        uint z2 = gi / G;
        uint gx = gi % G;
        for (uint gy = 0; gy < G; ++gy)
        {
            float acc = 0.0;
            [unroll]
            for (uint y2 = 0; y2 < 8u; ++y2) acc += EvalP8(G, gy, y2) * gs_aTmpX[(z2 * 8u + y2) * G + gx];
            gs_aTmpY[(z2 * G + gy) * G + gx] = acc;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Pass Z: G * G threads
    if (gi < G * G)
    {
        uint gy = gi / G;
        uint gx = gi % G;
        for (uint gz = 0; gz < G; ++gz)
        {
            float acc = 0.0;
            [unroll]
            for (uint z2 = 0; z2 < 8u; ++z2) acc += EvalP8(G, gz, z2) * gs_aTmpY[(z2 * G + gy) * G + gx];
            gs_aCG[(gz * G + gy) * G + gx] = (uint)round(saturate(acc) * 255.0);
        }
    }
    GroupMemoryBarrierWithGroupSync();
}

float ComputeCGErr8InGS(uint gi, uint3 gtid, float4 vCache[8], uint G)
{
    float localSq = 0.0;
    float4 q0 = gs_aEp0;
    float4 q1 = gs_aEp1;
    [unroll]
    for (uint k = 0; k < 8u; ++k)
    {
        uint3 loc = uint3(gtid.x * 2u + (k & 1u), gtid.y * 2u + ((k >> 1) & 1u), gtid.z * 2u + ((k >> 2) & 1u));
        float t = SampleACG(G, float3(loc) * (1.0 / 7.0));
        float4 d = lerp(q0, q1, t) - vCache[k];
        localSq += dot(d, d) * 0.25;
    }
    gs_aErr[gi] = localSq;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint s = 32; s > 0; s >>= 1)
    {
        if (gi < s) gs_aErr[gi] += gs_aErr[gi + s];
        GroupMemoryBarrierWithGroupSync();
    }
    return gs_aErr[0] * (1.0 / 512.0);
}

// =========================================================================
// Pass 0: Clear AdaptiveStatsBuffer (16 uints)
// =========================================================================
[numthreads(16, 1, 1)]
void AdaptiveClearStatsCS(uint3 id : SV_DispatchThreadID)
{
    if (id.x < 16u)
    {
        OutStats.Store(id.x * 4u, 0u);
    }
}

// =========================================================================
// Pass 1: Classify 8^3 block & select minimum-size mode meeting error threshold
// =========================================================================
[numthreads(4, 4, 4)]
void AdaptiveClassifyCS(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint gi : SV_GroupIndex)
{
    if (gid.x >= BlocksX || gid.y >= BlocksY || gid.z >= BlocksZ)
        return;

    const uint3 baseCoord = gid * 8u;
    const uint3 maxCoord = VolumeResolution - 1u;
    const float4 wVec = float4(1.0, 1.0, 1.0, max(AlphaWeight, 0.001));
    const float4 sqrtW = sqrt(wVec);

    float4 vCache[8];
    float4 lSum = 0.0, lMin = 1.0, lMax = 0.0;
    [unroll]
    for (uint k = 0; k < 8u; ++k)
    {
        uint3 loc = uint3(gtid.x * 2u + (k & 1u), gtid.y * 2u + ((k >> 1) & 1u), gtid.z * 2u + ((k >> 2) & 1u));
        float4 v = SourceVolume.Load(int4(min(baseCoord + loc, maxCoord), 0));
        vCache[k] = v;
        lSum += v;
        lMin = min(lMin, v);
        lMax = max(lMax, v);
    }

    gs_aSum[gi] = lSum;
    gs_aMin[gi] = lMin;
    gs_aMax[gi] = lMax;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint s = 32; s > 0; s >>= 1)
    {
        if (gi < s)
        {
            gs_aSum[gi] += gs_aSum[gi + s];
            gs_aMin[gi]  = min(gs_aMin[gi], gs_aMin[gi + s]);
            gs_aMax[gi]  = max(gs_aMax[gi], gs_aMax[gi + s]);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (gi == 0u)
    {
        gs_aMean = gs_aSum[0] * (1.0 / 512.0);
        gs_aChosenMode = 99u;

        // Mode 0: Empty (exact background=0 by default, or optional lossy density threshold)
        float4 mx = gs_aMax[0];
        bool isEmpty = (LossyEmpty == 0u)
            ? (max(max(mx.r, mx.g), max(mx.b, mx.a)) <= 1e-6)
            : (mx.a <= EmptyDensityThreshold);

        if (isEmpty)
        {
            gs_aChosenMode = 0u;
        }
        else
        {
            // Check exact constant
            float4 span = gs_aMax[0] - gs_aMin[0];
            if (dot(span, span) < 1e-10)
                gs_aChosenMode = 1u;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Check Mode 1 (Constant RGBA8) error against threshold if not already decided
    if (gs_aChosenMode == 99u)
    {
        float4 qMean = UnpackRGBA8(PackRGBA8(gs_aMean));
        float lSq = 0.0;
        [unroll]
        for (uint k = 0; k < 8u; ++k)
        {
            float4 d = qMean - vCache[k];
            lSq += dot(d, d) * 0.25;
        }
        gs_aErr[gi] = lSq;
        GroupMemoryBarrierWithGroupSync();
        [unroll]
        for (uint s = 32; s > 0; s >>= 1)
        {
            if (gi < s) gs_aErr[gi] += gs_aErr[gi + s];
            GroupMemoryBarrierWithGroupSync();
        }
        if (gi == 0u && (gs_aErr[0] * (1.0 / 512.0)) <= ErrorThresholdSq)
        {
            gs_aChosenMode = 1u;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // If still undecided, run PCA + evaluate CG 2^3 -> CG 3^3 -> CG 4^3 -> Subdivided 4^3 -> Raw
    if (gs_aChosenMode == 99u)
    {
        float4 mean = gs_aMean;
        float c00=0, c01=0, c02=0, c03=0, c11=0, c12=0, c13=0, c22=0, c23=0, c33=0;
        [unroll]
        for (uint k = 0; k < 8u; ++k)
        {
            float4 d = (vCache[k] - mean) * sqrtW;
            c00 += d.x*d.x; c01 += d.x*d.y; c02 += d.x*d.z; c03 += d.x*d.w;
            c11 += d.y*d.y; c12 += d.y*d.z; c13 += d.y*d.w;
            c22 += d.z*d.z; c23 += d.z*d.w; c33 += d.w*d.w;
        }
        gs_aCov[gi][0]=c00; gs_aCov[gi][1]=c01; gs_aCov[gi][2]=c02; gs_aCov[gi][3]=c03;
        gs_aCov[gi][4]=c11; gs_aCov[gi][5]=c12; gs_aCov[gi][6]=c13;
        gs_aCov[gi][7]=c22; gs_aCov[gi][8]=c23; gs_aCov[gi][9]=c33;
        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint s = 32; s > 0; s >>= 1)
        {
            if (gi < s)
            {
                [unroll] for (uint m = 0; m < 10; ++m) gs_aCov[gi][m] += gs_aCov[gi + s][m];
            }
            GroupMemoryBarrierWithGroupSync();
        }

        if (gi == 0u)
        {
            float4x4 C;
            C[0] = float4(gs_aCov[0][0], gs_aCov[0][1], gs_aCov[0][2], gs_aCov[0][3]);
            C[1] = float4(gs_aCov[0][1], gs_aCov[0][4], gs_aCov[0][5], gs_aCov[0][6]);
            C[2] = float4(gs_aCov[0][2], gs_aCov[0][5], gs_aCov[0][7], gs_aCov[0][8]);
            C[3] = float4(gs_aCov[0][3], gs_aCov[0][6], gs_aCov[0][8], gs_aCov[0][9]);

            float4 v = C[0];
            float peak = C[0][0];
            [unroll] for (uint r = 1; r < 4; ++r) if (C[r][r] > peak) { v = C[r]; peak = C[r][r]; }
            [unroll] for (uint it = 0; it < 4; ++it)
            {
                float nrm = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)));
                if (nrm < 1e-10) break;
                v = mul(C, v / nrm);
            }
            float vLen2 = dot(v, v);
            float4 span = gs_aMax[0] - gs_aMin[0];
            gs_aAxisS = (vLen2 > 1e-12) ? (v * rsqrt(vLen2)) : normalize(span * sqrtW + 1e-6);

            // Analytical residual screen: if perpendicular variance alone exceeds threshold,
            // no single-endpoint-pair Control Grid (2^3/3^3/4^3) can satisfy threshold -> jump straight to SubVBC/Raw!
            float totalVar = C[0][0] + C[1][1] + C[2][2] + C[3][3];
            float axisVar = dot(gs_aAxisS, mul(C, gs_aAxisS));
            float residualMseEst = max(0.0, totalVar - axisVar) / (512.0 * (3.0 + max(AlphaWeight, 0.001)));
            if (residualMseEst > ErrorThresholdSq * 1.35)
            {
                gs_aChosenMode = 98u; // Skip CG candidates, evaluate SubVBC 4^3 vs Raw
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if (gs_aChosenMode == 99u)
        {
            float4 axisS = gs_aAxisS;
            float pMin = 1e10, pMax = -1e10;
            [unroll]
            for (uint k = 0; k < 8u; ++k)
            {
                float p = dot((vCache[k] - mean) * sqrtW, axisS);
                pMin = min(pMin, p);
                pMax = max(pMax, p);
            }
            gs_aFMin[gi] = pMin;
            gs_aFMax[gi] = pMax;
            GroupMemoryBarrierWithGroupSync();
            [unroll]
            for (uint s = 32; s > 0; s >>= 1)
            {
                if (gi < s)
                {
                    gs_aFMin[gi] = min(gs_aFMin[gi], gs_aFMin[gi + s]);
                    gs_aFMax[gi] = max(gs_aFMax[gi], gs_aFMax[gi + s]);
                }
                GroupMemoryBarrierWithGroupSync();
            }

            if (gi == 0u)
            {
                float4 axisUn = axisS / sqrtW;
                gs_aPack0 = PackRGBA8(saturate(mean + gs_aFMin[0] * axisUn));
                gs_aPack1 = PackRGBA8(saturate(mean + gs_aFMax[0] * axisUn));
                gs_aEp0 = UnpackRGBA8(gs_aPack0);
                gs_aEp1 = UnpackRGBA8(gs_aPack1);
            }
            GroupMemoryBarrierWithGroupSync();

            float4 dir = gs_aEp1 - gs_aEp0;
            float4 wDir = dir * wVec;
            float denom = dot(dir, wDir);
            float invDenom = (denom > 1e-10) ? (1.0 / denom) : 0.0;
            [unroll]
            for (uint k = 0; k < 8u; ++k)
            {
                uint3 loc = uint3(gtid.x * 2u + (k & 1u), gtid.y * 2u + ((k >> 1) & 1u), gtid.z * 2u + ((k >> 2) & 1u));
                float t = (denom > 1e-10) ? saturate(dot(vCache[k] - gs_aEp0, wDir) * invDenom) : 0.0;
                gs_aT[(loc.z * 8u + loc.y) * 8u + loc.x] = t;
            }
            GroupMemoryBarrierWithGroupSync();

            // Candidate Mode 2: CG 2^3 (16B)
            FitControlGrid8InGS(gi, 2u);
            float err2 = ComputeCGErr8InGS(gi, gtid, vCache, 2u);
            if (err2 <= ErrorThresholdSq)
            {
                if (gi == 0u) gs_aChosenMode = 2u;
                GroupMemoryBarrierWithGroupSync();
            }
            else
            {
                // Candidate Mode 3: CG 3^3 (35B logical / 36B aligned)
                FitControlGrid8InGS(gi, 3u);
                float err3 = ComputeCGErr8InGS(gi, gtid, vCache, 3u);
                if (err3 <= ErrorThresholdSq)
                {
                    if (gi == 0u) gs_aChosenMode = 3u;
                    GroupMemoryBarrierWithGroupSync();
                }
                else
                {
                    // Candidate Mode 4: CG 4^3 (72B)
                    FitControlGrid8InGS(gi, 4u);
                    float err4 = ComputeCGErr8InGS(gi, gtid, vCache, 4u);
                    if (err4 <= ErrorThresholdSq)
                    {
                        if (gi == 0u) gs_aChosenMode = 4u;
                        GroupMemoryBarrierWithGroupSync();
                    }
                    else
                    {
                        if (gi == 0u) gs_aChosenMode = 98u;
                        GroupMemoryBarrierWithGroupSync();
                    }
                }
            }
        }

        // Candidate Mode 5 (Subdivided VBC3D 4^3, 256B) vs Mode 6 (Raw RGBA8, 2048B)
        if (gs_aChosenMode == 98u)
        {
            // 8 threads (gi < 8) evaluate the 8 subdivided 4x4x4 sub-blocks in parallel
            float subSq = 0.0;
            if (gi < 8u)
            {
                uint3 sub = uint3(gi & 1u, (gi >> 1) & 1u, (gi >> 2) & 1u);
                uint3 subBase = baseCoord + sub * 4u;
                float4 sMin = 1.0, sMax = 0.0, sMean = 0.0;
                float4 sv[64];
                [unroll]
                for (uint z = 0; z < 4u; ++z)
                {
                    [unroll]
                    for (uint y = 0; y < 4u; ++y)
                    {
                        [unroll]
                        for (uint x = 0; x < 4u; ++x)
                        {
                            uint li = (z << 4) | (y << 2) | x;
                            float4 v = SourceVolume.Load(int4(min(subBase + uint3(x, y, z), maxCoord), 0));
                            sv[li] = v;
                            sMean += v;
                            sMin = min(sMin, v);
                            sMax = max(sMax, v);
                        }
                    }
                }
                sMean *= (1.0 / 64.0);
                // Quick diagonal endpoint projection check for sub-block MSE
                float4 q0 = UnpackRGBA8(PackRGBA8(sMin));
                float4 q1 = UnpackRGBA8(PackRGBA8(sMax));
                float4 dir = q1 - q0;
                float denom = dot(dir, dir);
                float invD = (denom > 1e-10) ? (1.0 / denom) : 0.0;
                [unroll]
                for (uint i = 0; i < 64u; ++i)
                {
                    float t = (denom > 1e-10) ? saturate(dot(sv[i] - q0, dir) * invD) : 0.0;
                    uint q = (uint)round(t * 7.0);
                    float4 d = lerp(q0, q1, (float)q * (1.0 / 7.0)) - sv[i];
                    subSq += dot(d, d) * 0.25;
                }
            }
            gs_aErr[gi] = subSq;
            GroupMemoryBarrierWithGroupSync();
            if (gi == 0u)
            {
                float tot = 0.0;
                [unroll] for (uint s = 0; s < 8u; ++s) tot += gs_aErr[s];
                float subMse = tot * (1.0 / 512.0);
                // If Subdivided VBC3D meets 2x threshold (since full PCA in PackCS is even tighter than bbox), pick Mode 5 else Raw Mode 6
                gs_aChosenMode = (subMse <= ErrorThresholdSq * 1.5) ? 5u : 6u;
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    if (gi == 0u)
    {
        uint blockIdx = (gid.z * BlocksY + gid.y) * BlocksX + gid.x;
        uint m = gs_aChosenMode;
        uint alignedBytes = 0u;
        uint logicalBytes = 0u;
        if (m == 0u)      { alignedBytes = 0u;    logicalBytes = 0u;    }
        else if (m == 1u) { alignedBytes = 4u;    logicalBytes = 4u;    }
        else if (m == 2u) { alignedBytes = 16u;   logicalBytes = 16u;   }
        else if (m == 3u) { alignedBytes = 36u;   logicalBytes = 35u;   }
        else if (m == 4u) { alignedBytes = 72u;   logicalBytes = 72u;   }
        else if (m == 5u) { alignedBytes = 256u;  logicalBytes = 256u;  }
        else              { alignedBytes = 2048u; logicalBytes = 2048u; }

        OutBlockModes[blockIdx] = m;
        OutBlockSizes[blockIdx] = alignedBytes;

        uint dummy;
        OutStats.InterlockedAdd(4u, logicalBytes, dummy);        // [1] logicalPayloadBytes
        OutStats.InterlockedAdd((4u + m) * 4u, 1u, dummy);       // [4..10] modeCounts[0..6]
    }
}

// =========================================================================
// Pass 2: Local 256-wide exclusive prefix sum per group
// =========================================================================
[numthreads(256, 1, 1)]
void AdaptiveScanGroupsCS(uint3 id : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint val = (id.x < TotalBlocks) ? InBlockSizes[id.x] : 0u;
    gs_scan[gi] = val;
    GroupMemoryBarrierWithGroupSync();

    // Upsweep
    [unroll]
    for (uint offset = 1u; offset < 256u; offset <<= 1)
    {
        uint idx = (gi + 1u) * offset * 2u - 1u;
        if (idx < 256u)
            gs_scan[idx] += gs_scan[idx - offset];
        GroupMemoryBarrierWithGroupSync();
    }

    if (gi == 0u)
    {
        OutGroupSums[gid.x] = gs_scan[255];
        gs_scan[255] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    // Downsweep
    [unroll]
    for (uint offset = 128u; offset > 0u; offset >>= 1)
    {
        uint idx = (gi + 1u) * offset * 2u - 1u;
        if (idx < 256u)
        {
            uint t = gs_scan[idx - offset];
            gs_scan[idx - offset] = gs_scan[idx];
            gs_scan[idx] += t;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (id.x < TotalBlocks)
    {
        uint dstIdx = id.x;
        if (FullBlocksDim.x > 0u)
        {
            uint lx = id.x % BlocksX;
            uint ly = (id.x / BlocksX) % BlocksY;
            uint lz = id.x / (BlocksX * BlocksY);
            dstIdx = ((lz + BlockOffset.z) * FullBlocksDim.y + (ly + BlockOffset.y)) * FullBlocksDim.x + (lx + BlockOffset.x);
        }
        OutMetadata[dstIdx] = uint2(gs_scan[gi], InBlockModes[id.x]);
    }
}

// =========================================================================
// Pass 3: Exclusive prefix sum across group sums (supports up to 65536 groups)
// =========================================================================
[numthreads(1, 1, 1)]
void AdaptiveScanGroupSumsCS(uint3 id : SV_DispatchThreadID)
{
    uint running = 0u;
    for (uint g = 0u; g < NumGroups; ++g)
    {
        uint s = OutGroupSums[g];
        OutGroupSums[g] = running;
        running += s;
    }
    OutStats.Store(0u, running);      // [0] actualPayloadBytes
    OutStats.Store(8u, TotalBlocks);  // [2] totalBlocks
}

// =========================================================================
// Pass 4: Add group base offset to each block's metadata byteOffset
// =========================================================================
[numthreads(256, 1, 1)]
void AdaptiveAddGroupOffsetsCS(uint3 id : SV_DispatchThreadID, uint3 gid : SV_GroupID)
{
    if (id.x < TotalBlocks)
    {
        uint dstIdx = id.x;
        if (FullBlocksDim.x > 0u)
        {
            uint lx = id.x % BlocksX;
            uint ly = (id.x / BlocksX) % BlocksY;
            uint lz = id.x / (BlocksX * BlocksY);
            dstIdx = ((lz + BlockOffset.z) * FullBlocksDim.y + (ly + BlockOffset.y)) * FullBlocksDim.x + (lx + BlockOffset.x);
        }
        uint2 m = OutMetadata[dstIdx];
        m.x += InGroupSums[gid.x] + PayloadBaseOffset;
        OutMetadata[dstIdx] = m;
    }
}

// =========================================================================
// Pass 5: Encode & pack variable-length payload at final byteOffset
// =========================================================================
[numthreads(4, 4, 4)]
void AdaptivePackCS(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint gi : SV_GroupIndex)
{
    if (gid.x >= BlocksX || gid.y >= BlocksY || gid.z >= BlocksZ)
        return;

    uint3 fullB = (FullBlocksDim.x > 0u) ? FullBlocksDim : uint3(BlocksX, BlocksY, BlocksZ);
    uint3 gBlock = gid + BlockOffset;
    const uint blockIdx = (gBlock.z * fullB.y + gBlock.y) * fullB.x + gBlock.x;
    const uint2 meta = InMetadata[blockIdx];
    const uint byteOff = meta.x;
    const uint mode = meta.y;

    // Mode 0: Empty -> 0 bytes, nothing to write!
    if (mode == 0u) return;

    const uint3 baseCoord = gid * 8u;
    const uint3 maxCoord = VolumeResolution - 1u;

    // Mode 6: Raw RGBA8 (2048 bytes, 8 voxels per thread written in parallel!)
    if (mode == 6u)
    {
        [unroll]
        for (uint k = 0; k < 8u; ++k)
        {
            uint3 loc = uint3(gtid.x * 2u + (k & 1u), gtid.y * 2u + ((k >> 1) & 1u), gtid.z * 2u + ((k >> 2) & 1u));
            float4 v = SourceVolume.Load(int4(min(baseCoord + loc, maxCoord), 0));
            uint li = (loc.z << 6) | (loc.y << 3) | loc.x;
            OutPayload.Store(byteOff + li * 4u, PackRGBA8(v));
        }
        return;
    }

    // Mode 5: Subdivided VBC3D 4^3 (8 sub-blocks x 32B = 256B, 8 threads in parallel!)
    if (mode == 5u)
    {
        if (gi < 8u)
        {
            const float4 wVec = float4(1.0, 1.0, 1.0, max(AlphaWeight, 0.001));
            const float4 sqrtW = sqrt(wVec);
            uint3 sub = uint3(gi & 1u, (gi >> 1) & 1u, (gi >> 2) & 1u);
            uint3 subBase = baseCoord + sub * 4u;

            float4 sv[64];
            float4 mean = 0.0, mn = 1.0, mx = 0.0;
            [unroll]
            for (uint z = 0; z < 4u; ++z)
            {
                [unroll]
                for (uint y = 0; y < 4u; ++y)
                {
                    [unroll]
                    for (uint x = 0; x < 4u; ++x)
                    {
                        uint li = (z << 4) | (y << 2) | x;
                        float4 v = SourceVolume.Load(int4(min(subBase + uint3(x, y, z), maxCoord), 0));
                        sv[li] = v;
                        mean += v; mn = min(mn, v); mx = max(mx, v);
                    }
                }
            }
            mean *= (1.0 / 64.0);

            float4x4 C = (float4x4)0;
            [unroll]
            for (uint i = 0; i < 64u; ++i)
            {
                float4 d = (sv[i] - mean) * sqrtW;
                C[0] += d.x * d; C[1] += d.y * d; C[2] += d.z * d; C[3] += d.w * d;
            }
            float4 v = C[0]; float peak = C[0][0];
            [unroll] for (uint r = 1; r < 4; ++r) if (C[r][r] > peak) { v = C[r]; peak = C[r][r]; }
            [unroll] for (uint it = 0; it < 3; ++it)
            {
                float nrm = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)));
                if (nrm < 1e-10) break;
                v = mul(C, v / nrm);
            }
            float vLen2 = dot(v, v);
            float4 axisS = (vLen2 > 1e-12) ? (v * rsqrt(vLen2)) : normalize((mx - mn) * sqrtW + 1e-6);

            float pMin = 1e10, pMax = -1e10;
            [unroll]
            for (uint i = 0; i < 64u; ++i)
            {
                float p = dot((sv[i] - mean) * sqrtW, axisS);
                pMin = min(pMin, p); pMax = max(pMax, p);
            }
            float4 axisUn = axisS / sqrtW;
            uint p0 = PackRGBA8(saturate(mean + pMin * axisUn));
            uint p1 = PackRGBA8(saturate(mean + pMax * axisUn));
            float4 q0 = UnpackRGBA8(p0), q1 = UnpackRGBA8(p1);
            float4 dir = q1 - q0;
            float4 wDir = dir * wVec;
            float denom = dot(dir, wDir);
            float invD = (denom > 1e-10) ? (1.0 / denom) : 0.0;

            VBC3DBlock blk = (VBC3DBlock)0;
            blk.Endpoint0 = p0;
            blk.Endpoint1 = p1;
            [unroll]
            for (uint i = 0; i < 64u; ++i)
            {
                float t = (denom > 1e-10) ? saturate(dot(sv[i] - q0, wDir) * invD) : 0.0;
                VBC3DSetIndex(blk, i, (uint)round(t * 7.0));
            }
            uint subOff = byteOff + gi * 32u;
            OutPayload.Store4(subOff, uint4(blk.Endpoint0, blk.Endpoint1, blk.Indices[0], blk.Indices[1]));
            OutPayload.Store4(subOff + 16u, uint4(blk.Indices[2], blk.Indices[3], blk.Indices[4], blk.Indices[5]));
        }
        return;
    }

    // Modes 1, 2, 3, 4: load voxels cooperatively
    const float4 wVec = float4(1.0, 1.0, 1.0, max(AlphaWeight, 0.001));
    const float4 sqrtW = sqrt(wVec);
    float4 vCache[8];
    float4 lSum = 0.0, lMin = 1.0, lMax = 0.0;
    [unroll]
    for (uint k = 0; k < 8u; ++k)
    {
        uint3 loc = uint3(gtid.x * 2u + (k & 1u), gtid.y * 2u + ((k >> 1) & 1u), gtid.z * 2u + ((k >> 2) & 1u));
        float4 v = SourceVolume.Load(int4(min(baseCoord + loc, maxCoord), 0));
        vCache[k] = v;
        lSum += v; lMin = min(lMin, v); lMax = max(lMax, v);
    }
    gs_aSum[gi] = lSum; gs_aMin[gi] = lMin; gs_aMax[gi] = lMax;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint s = 32; s > 0; s >>= 1)
    {
        if (gi < s)
        {
            gs_aSum[gi] += gs_aSum[gi + s];
            gs_aMin[gi]  = min(gs_aMin[gi], gs_aMin[gi + s]);
            gs_aMax[gi]  = max(gs_aMax[gi], gs_aMax[gi + s]);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // Mode 1: Constant RGBA8 (4 bytes)
    if (mode == 1u)
    {
        if (gi == 0u)
        {
            OutPayload.Store(byteOff, PackRGBA8(gs_aSum[0] * (1.0 / 512.0)));
        }
        return;
    }

    // Modes 2 (CG 2^3), 3 (CG 3^3), 4 (CG 4^3)
    if (gi == 0u) gs_aMean = gs_aSum[0] * (1.0 / 512.0);
    GroupMemoryBarrierWithGroupSync();

    float4 mean = gs_aMean;
    float c00=0, c01=0, c02=0, c03=0, c11=0, c12=0, c13=0, c22=0, c23=0, c33=0;
    [unroll]
    for (uint k = 0; k < 8u; ++k)
    {
        float4 d = (vCache[k] - mean) * sqrtW;
        c00 += d.x*d.x; c01 += d.x*d.y; c02 += d.x*d.z; c03 += d.x*d.w;
        c11 += d.y*d.y; c12 += d.y*d.z; c13 += d.y*d.w;
        c22 += d.z*d.z; c23 += d.z*d.w; c33 += d.w*d.w;
    }
    gs_aCov[gi][0]=c00; gs_aCov[gi][1]=c01; gs_aCov[gi][2]=c02; gs_aCov[gi][3]=c03;
    gs_aCov[gi][4]=c11; gs_aCov[gi][5]=c12; gs_aCov[gi][6]=c13;
    gs_aCov[gi][7]=c22; gs_aCov[gi][8]=c23; gs_aCov[gi][9]=c33;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint s = 32; s > 0; s >>= 1)
    {
        if (gi < s)
        {
            [unroll] for (uint m = 0; m < 10; ++m) gs_aCov[gi][m] += gs_aCov[gi + s][m];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (gi == 0u)
    {
        float4x4 C;
        C[0] = float4(gs_aCov[0][0], gs_aCov[0][1], gs_aCov[0][2], gs_aCov[0][3]);
        C[1] = float4(gs_aCov[0][1], gs_aCov[0][4], gs_aCov[0][5], gs_aCov[0][6]);
        C[2] = float4(gs_aCov[0][2], gs_aCov[0][5], gs_aCov[0][7], gs_aCov[0][8]);
        C[3] = float4(gs_aCov[0][3], gs_aCov[0][6], gs_aCov[0][8], gs_aCov[0][9]);
        float4 v = C[0]; float peak = C[0][0];
        [unroll] for (uint r = 1; r < 4; ++r) if (C[r][r] > peak) { v = C[r]; peak = C[r][r]; }
        [unroll] for (uint it = 0; it < 4; ++it)
        {
            float nrm = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)));
            if (nrm < 1e-10) break;
            v = mul(C, v / nrm);
        }
        float vLen2 = dot(v, v);
        gs_aAxisS = (vLen2 > 1e-12) ? (v * rsqrt(vLen2)) : normalize((gs_aMax[0] - gs_aMin[0]) * sqrtW + 1e-6);
    }
    GroupMemoryBarrierWithGroupSync();

    float pMin = 1e10, pMax = -1e10;
    [unroll]
    for (uint k = 0; k < 8u; ++k)
    {
        float p = dot((vCache[k] - mean) * sqrtW, gs_aAxisS);
        pMin = min(pMin, p); pMax = max(pMax, p);
    }
    gs_aFMin[gi] = pMin; gs_aFMax[gi] = pMax;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint s = 32; s > 0; s >>= 1)
    {
        if (gi < s)
        {
            gs_aFMin[gi] = min(gs_aFMin[gi], gs_aFMin[gi + s]);
            gs_aFMax[gi] = max(gs_aFMax[gi], gs_aFMax[gi + s]);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (gi == 0u)
    {
        float4 axisUn = gs_aAxisS / sqrtW;
        gs_aPack0 = PackRGBA8(saturate(mean + gs_aFMin[0] * axisUn));
        gs_aPack1 = PackRGBA8(saturate(mean + gs_aFMax[0] * axisUn));
        gs_aEp0 = UnpackRGBA8(gs_aPack0);
        gs_aEp1 = UnpackRGBA8(gs_aPack1);
    }
    GroupMemoryBarrierWithGroupSync();

    float4 dir = gs_aEp1 - gs_aEp0;
    float4 wDir = dir * wVec;
    float denom = dot(dir, wDir);
    float invD = (denom > 1e-10) ? (1.0 / denom) : 0.0;
    [unroll]
    for (uint k = 0; k < 8u; ++k)
    {
        uint3 loc = uint3(gtid.x * 2u + (k & 1u), gtid.y * 2u + ((k >> 1) & 1u), gtid.z * 2u + ((k >> 2) & 1u));
        float t = (denom > 1e-10) ? saturate(dot(vCache[k] - gs_aEp0, wDir) * invD) : 0.0;
        gs_aT[(loc.z * 8u + loc.y) * 8u + loc.x] = t;
    }
    GroupMemoryBarrierWithGroupSync();

    uint G = (mode == 2u) ? 2u : ((mode == 3u) ? 3u : 4u);
    FitControlGrid8InGS(gi, G);

    if (gi == 0u)
    {
        if (mode == 2u) // 16B
        {
            uint w0 = gs_aCG[0] | (gs_aCG[1] << 8) | (gs_aCG[2] << 16) | (gs_aCG[3] << 24);
            uint w1 = gs_aCG[4] | (gs_aCG[5] << 8) | (gs_aCG[6] << 16) | (gs_aCG[7] << 24);
            OutPayload.Store4(byteOff, uint4(gs_aPack0, gs_aPack1, w0, w1));
        }
        else if (mode == 3u) // 36B aligned (27 control points + 1 pad byte)
        {
            OutPayload.Store2(byteOff, uint2(gs_aPack0, gs_aPack1));
            for (uint w = 0; w < 6u; ++w)
            {
                uint i = w * 4u;
                OutPayload.Store(byteOff + 8u + i, gs_aCG[i] | (gs_aCG[i + 1] << 8) | (gs_aCG[i + 2] << 16) | (gs_aCG[i + 3] << 24));
            }
            OutPayload.Store(byteOff + 32u, gs_aCG[24] | (gs_aCG[25] << 8) | (gs_aCG[26] << 16));
        }
        else // mode 4: 72B
        {
            OutPayload.Store2(byteOff, uint2(gs_aPack0, gs_aPack1));
            for (uint i = 0; i < 64u; i += 16u)
            {
                uint4 pack;
                pack.x = gs_aCG[i + 0]  | (gs_aCG[i + 1]  << 8) | (gs_aCG[i + 2]  << 16) | (gs_aCG[i + 3]  << 24);
                pack.y = gs_aCG[i + 4]  | (gs_aCG[i + 5]  << 8) | (gs_aCG[i + 6]  << 16) | (gs_aCG[i + 7]  << 24);
                pack.z = gs_aCG[i + 8]  | (gs_aCG[i + 9]  << 8) | (gs_aCG[i + 10] << 16) | (gs_aCG[i + 11] << 24);
                pack.w = gs_aCG[i + 12] | (gs_aCG[i + 13] << 8) | (gs_aCG[i + 14] << 16) | (gs_aCG[i + 15] << 24);
                OutPayload.Store4(byteOff + 8u + i, pack);
            }
        }
    }
}

// =========================================================================
// Pass 6: Software Decode into RGBA8 Texture3D
// =========================================================================
[numthreads(8, 8, 4)]
void AdaptiveDecodeCS(uint3 id : SV_DispatchThreadID)
{
    if (any(id >= VolumeResolution))
        return;

    uint3 blocksDim8 = uint3(BlocksX, BlocksY, BlocksZ);
    OutDecodedVolume[id] = DecodeAdaptiveVoxel(InMetadata, InPayload, id, VolumeResolution, blocksDim8);
}
