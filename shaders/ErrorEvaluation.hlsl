// Quality Evaluation Compute Shaders (Extended for Density PSNR & Non-Empty Region PSNR)

#include "VolumeSampling.hlsli"

struct ErrorAccum
{
    float SumAbs;
    float SumSq;
    float SumAlphaSq;
    float MaxErr;
    float SumTempAbs;
    float MaxTempErr;
    float Count;
    float NonEmptySumSq;
    float NonEmptyCount;
    float Pad0;
    float Pad1;
    float Pad2;
};

Texture3D<float4> SourceVolumeTex     : register(t1);
Texture3D<float4> PrevSourceVolumeTex : register(t2);
Texture3D<float4> PrevDecodedTex      : register(t3);

Texture2D<float4> BaselineImgTex      : register(t4);
Texture2D<float4> CompressedImgTex    : register(t5);

RWStructuredBuffer<ErrorAccum> PartialOut : register(u0);
RWTexture2D<float4> DifferenceImgOut      : register(u1);

cbuffer EvalParams : register(b0)
{
    uint3  VolumeResolution;
    uint   EnableTemporal;

    uint3  BlocksDim;
    float  ErrorGain;

    uint2  RenderResolution;
    uint   HeatmapMode;
    uint   BlockStrideBytes;

    float2 UVScale;
    float2 Pad1;

    uint3  TileVoxelOffset;
    uint   PadTile0;
    uint3  FullVolumeResolution;
    uint   PadTile1;
};

groupshared float gs_sumAbs[256];
groupshared float gs_sumSq[256];
groupshared float gs_sumAlphaSq[256];
groupshared float gs_maxErr[256];
groupshared float gs_sumTempAbs[256];
groupshared float gs_maxTempErr[256];
groupshared float gs_count[256];
groupshared float gs_neSumSq[256];
groupshared float gs_neCount[256];

[numthreads(8, 8, 4)]
void EvalVolumeErrorCS(uint3 id : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    float sAbs = 0.0, sSq = 0.0, sAlphaSq = 0.0, mErr = 0.0;
    float sTemp = 0.0, mTemp = 0.0, cnt = 0.0, neSq = 0.0, neCnt = 0.0;

    if (all(id < VolumeResolution))
    {
        uint3 fullRes = (FullVolumeResolution.x > 0u) ? FullVolumeResolution : VolumeResolution;
        float4 src = SourceVolumeTex.Load(int4(id, 0));
        float4 dec = LoadVolumeVoxelCenter(id + TileVoxelOffset, fullRes, BlocksDim, UVScale, BlockStrideBytes);
        float4 d = abs(dec - src);

        sAbs = (d.r + d.g + d.b + d.a) * 0.25;
        sSq  = dot(d, d) * 0.25;
        sAlphaSq = d.a * d.a;
        mErr = max(max(d.r, d.g), max(d.b, d.a));
        cnt = 1.0;

        if (src.a > 0.001 || dec.a > 0.001)
        {
            neSq = sSq;
            neCnt = 1.0;
        }

        if (EnableTemporal != 0u)
        {
            float4 prevSrc = PrevSourceVolumeTex.Load(int4(id, 0));
            float4 prevDec = PrevDecodedTex.Load(int4(id, 0));
            float4 td = abs((dec - prevDec) - (src - prevSrc));
            sTemp = (td.r + td.g + td.b + td.a) * 0.25;
            mTemp = max(max(td.r, td.g), max(td.b, td.a));
        }
    }

    gs_sumAbs[gi]     = sAbs;
    gs_sumSq[gi]      = sSq;
    gs_sumAlphaSq[gi] = sAlphaSq;
    gs_maxErr[gi]     = mErr;
    gs_sumTempAbs[gi] = sTemp;
    gs_maxTempErr[gi] = mTemp;
    gs_count[gi]      = cnt;
    gs_neSumSq[gi]    = neSq;
    gs_neCount[gi]    = neCnt;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint stride = 128; stride > 0; stride >>= 1)
    {
        if (gi < stride)
        {
            gs_sumAbs[gi]     += gs_sumAbs[gi + stride];
            gs_sumSq[gi]      += gs_sumSq[gi + stride];
            gs_sumAlphaSq[gi] += gs_sumAlphaSq[gi + stride];
            gs_maxErr[gi]      = max(gs_maxErr[gi], gs_maxErr[gi + stride]);
            gs_sumTempAbs[gi] += gs_sumTempAbs[gi + stride];
            gs_maxTempErr[gi]  = max(gs_maxTempErr[gi], gs_maxTempErr[gi + stride]);
            gs_count[gi]      += gs_count[gi + stride];
            gs_neSumSq[gi]    += gs_neSumSq[gi + stride];
            gs_neCount[gi]    += gs_neCount[gi + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (gi == 0u)
    {
        uint gx = (VolumeResolution.x + 7u) / 8u;
        uint gy = (VolumeResolution.y + 7u) / 8u;
        uint outIdx = (gid.z * gy + gid.y) * gx + gid.x;

        ErrorAccum acc = (ErrorAccum)0;
        acc.SumAbs        = gs_sumAbs[0];
        acc.SumSq         = gs_sumSq[0];
        acc.SumAlphaSq    = gs_sumAlphaSq[0];
        acc.MaxErr        = gs_maxErr[0];
        acc.SumTempAbs    = gs_sumTempAbs[0];
        acc.MaxTempErr    = gs_maxTempErr[0];
        acc.Count         = gs_count[0];
        acc.NonEmptySumSq = gs_neSumSq[0];
        acc.NonEmptyCount = gs_neCount[0];
        PartialOut[outIdx] = acc;
    }
}

float3 HeatmapColor(float t)
{
    t = saturate(t);
    const float3 c0 = float3(0.05, 0.08, 0.28);
    const float3 c1 = float3(0.08, 0.62, 0.88);
    const float3 c2 = float3(0.38, 0.92, 0.30);
    const float3 c3 = float3(0.98, 0.80, 0.10);
    const float3 c4 = float3(0.95, 0.14, 0.08);
    if (t < 0.25) return lerp(c0, c1, t * 4.0);
    if (t < 0.50) return lerp(c1, c2, (t - 0.25) * 4.0);
    if (t < 0.75) return lerp(c2, c3, (t - 0.50) * 4.0);
    return lerp(c3, c4, (t - 0.75) * 4.0);
}

[numthreads(16, 16, 1)]
void EvalImageDiffCS(uint3 id : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    float sAbs = 0.0, sSq = 0.0, mErr = 0.0, cnt = 0.0;

    if (id.x < RenderResolution.x && id.y < RenderResolution.y)
    {
        float3 baseCol = BaselineImgTex.Load(int3(id.xy, 0)).rgb;
        float3 compCol = CompressedImgTex.Load(int3(id.xy, 0)).rgb;
        float3 d = abs(compCol - baseCol);

        sAbs = (d.r + d.g + d.b) / 3.0;
        sSq  = dot(d, d) / 3.0;
        mErr = max(max(d.r, d.g), d.b);
        cnt  = 1.0;

        float3 vis = (HeatmapMode != 0u) ? HeatmapColor(sqrt(sSq) * ErrorGain) : saturate(d * ErrorGain);
        DifferenceImgOut[id.xy] = float4(vis, 1.0);
    }

    gs_sumAbs[gi] = sAbs;
    gs_sumSq[gi]  = sSq;
    gs_maxErr[gi] = mErr;
    gs_count[gi]  = cnt;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint stride = 128; stride > 0; stride >>= 1)
    {
        if (gi < stride)
        {
            gs_sumAbs[gi] += gs_sumAbs[gi + stride];
            gs_sumSq[gi]  += gs_sumSq[gi + stride];
            gs_maxErr[gi]  = max(gs_maxErr[gi], gs_maxErr[gi + stride]);
            gs_count[gi]  += gs_count[gi + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (gi == 0u)
    {
        uint gx = (RenderResolution.x + 15u) / 16u;
        uint outIdx = gid.y * gx + gid.x;
        ErrorAccum acc = (ErrorAccum)0;
        acc.SumAbs = gs_sumAbs[0];
        acc.SumSq  = gs_sumSq[0];
        acc.MaxErr = gs_maxErr[0];
        acc.Count  = gs_count[0];
        PartialOut[outIdx] = acc;
    }
}
