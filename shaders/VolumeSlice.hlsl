// Volume Slice Viewer Compute Shader (supports all modes M0..M12)

#include "VolumeSampling.hlsli"

Texture3D<float4> ReferenceSourceVolume : register(t1);
RWTexture2D<float4> OutputSliceImage : register(u0);

cbuffer SliceParams : register(b0)
{
    uint2  RenderResolution;
    uint   SliceAxis;    // 0=XY, 1=YZ, 2=ZX
    float  SlicePosition;// [0, 1]

    uint3  VolumeResolution;
    uint   ChannelMode;  // 0=RGB, 1=R, 2=G, 3=B, 4=Alpha/Density, 5=Error

    uint3  BlocksDim;
    float  ErrorGain;

    float2 UVScale;
    uint   BlockStrideBytes;
    uint   Pad0;
};

float3 TurboHeatmap(float t)
{
    t = saturate(t);
    const float3 c0 = float3(0.08, 0.12, 0.35);
    const float3 c1 = float3(0.10, 0.65, 0.85);
    const float3 c2 = float3(0.45, 0.90, 0.25);
    const float3 c3 = float3(0.98, 0.78, 0.12);
    const float3 c4 = float3(0.92, 0.15, 0.10);
    if (t < 0.25) return lerp(c0, c1, t * 4.0);
    if (t < 0.50) return lerp(c1, c2, (t - 0.25) * 4.0);
    if (t < 0.75) return lerp(c2, c3, (t - 0.50) * 4.0);
    return lerp(c3, c4, (t - 0.75) * 4.0);
}

[numthreads(8, 8, 1)]
void RenderSliceCS(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= RenderResolution.x || id.y >= RenderResolution.y)
        return;

    float2 sizeF = float2(RenderResolution);
    float side = min(sizeF.x, sizeF.y);
    float2 offset = (sizeF - side) * 0.5;
    float2 uv = (float2(id.xy) + 0.5 - offset) / side;

    if (any(uv < 0.0) || any(uv > 1.0))
    {
        OutputSliceImage[id.xy] = float4(0.05, 0.05, 0.07, 1.0);
        return;
    }

    float3 uvw;
    if (SliceAxis == 0u)      uvw = float3(uv.x, 1.0 - uv.y, SlicePosition);
    else if (SliceAxis == 1u) uvw = float3(SlicePosition, 1.0 - uv.y, uv.x);
    else                      uvw = float3(uv.x, SlicePosition, 1.0 - uv.y);

    uint3 vCoord = min((uint3)floor(uvw * float3(VolumeResolution)), VolumeResolution - 1u);
    float4 val = LoadVolumeVoxelCenter(vCoord, VolumeResolution, BlocksDim, UVScale, BlockStrideBytes);

    float3 outColor = val.rgb;
    if (ChannelMode == 0u)      outColor = lerp(float3(0.04, 0.05, 0.07), val.rgb, val.a);
    else if (ChannelMode == 1u) outColor = val.rrr;
    else if (ChannelMode == 2u) outColor = val.ggg;
    else if (ChannelMode == 3u) outColor = val.bbb;
    else if (ChannelMode == 4u) outColor = val.aaa;
    else if (ChannelMode == 5u)
    {
        float4 refVal = ReferenceSourceVolume.Load(int4(vCoord, 0));
        float err = length(val - refVal) * 0.5;
        outColor = TurboHeatmap(err * ErrorGain);
    }

    OutputSliceImage[id.xy] = float4(outColor, 1.0);
}
