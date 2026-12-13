// Emission-Absorption Volume Raymarching Compute Shader (Spec Section 6 & Additional Spec Section 3)
// Identical integration loop across all modes; only SampleVolumeCached() changes via SAMPLE_MODE.

#include "VolumeSampling.hlsli"

RWTexture2D<float4> OutputImage : register(u0);
RWByteAddressBuffer DebugCounters : register(u1); // [0]=fastHits, [1]=slowHits, [2]=cacheHits, [3]=totalLookups

cbuffer RaymarchParams : register(b0)
{
    uint2  RenderResolution;
    uint   MaxSteps;
    float  StepLength;

    uint3  VolumeResolution;
    float  DensityScale;

    uint3  BlocksDim;
    float  EarlyTermination;

    float3 CameraPos;
    float  TanHalfFovY;

    float3 CameraRight;
    float  AspectRatio;

    float3 CameraUp;
    uint   BlockStrideBytes;

    float3 CameraForward;
    uint   DirectOptFlags;

    float3 BackgroundColor;
    float  Pad2;

    float2 UVScale;
    float2 Pad3;
};

bool IntersectAABB(float3 rayOrigin, float3 rayDir, float3 boxMin, float3 boxMax, out float tEnter, out float tExit)
{
    float3 safeDir = select(abs(rayDir) > 1e-7, rayDir, select(rayDir >= 0.0, 1e-7.xxx, (-1e-7).xxx));
    float3 invDir = 1.0 / safeDir;
    float3 t0 = (boxMin - rayOrigin) * invDir;
    float3 t1 = (boxMax - rayOrigin) * invDir;
    float3 tMin = min(t0, t1);
    float3 tMax = max(t0, t1);

    tEnter = max(max(tMin.x, tMin.y), max(tMin.z, 0.0));
    tExit  = min(min(tMax.x, tMax.y), tMax.z);
    return tExit > tEnter;
}

[numthreads(8, 8, 1)]
void RaymarchCS(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= RenderResolution.x || id.y >= RenderResolution.y)
        return;

    float2 ndc = (float2(id.xy) + 0.5) / float2(RenderResolution) * 2.0 - 1.0;
    ndc.y = -ndc.y;

    float3 rayDir = normalize(
        CameraForward +
        CameraRight * (ndc.x * AspectRatio * TanHalfFovY) +
        CameraUp * (ndc.y * TanHalfFovY));

    const float3 boxMin = float3(-0.5, -0.5, -0.5);
    const float3 boxMax = float3( 0.5,  0.5,  0.5);

    float rayT = 0.0;
    float rayExit = 0.0;
    if (!IntersectAABB(CameraPos, rayDir, boxMin, boxMax, rayT, rayExit))
    {
        OutputImage[id.xy] = float4(BackgroundColor, 1.0);
        return;
    }

    RayBlockCache cache = InitRayBlockCache();
    float3 color = 0.0;
    float T = 1.0;

    [loop]
    for (uint i = 0; i < MaxSteps && rayT < rayExit; ++i)
    {
        float ds = min(StepLength, rayExit - rayT);
        float3 samplePos = CameraPos + rayDir * (rayT + 0.5 * ds);
        float3 uvw = samplePos - boxMin;

        float4 v = SampleVolumeCached(uvw, VolumeResolution, BlocksDim, UVScale, BlockStrideBytes, DirectOptFlags, cache);
        float opacity = 1.0 - exp(-v.a * DensityScale * ds);
        color += T * opacity * v.rgb;
        T *= (1.0 - opacity);
        if (T < EarlyTermination)
            break;
        rayT += ds;
    }

    color += T * BackgroundColor;
    OutputImage[id.xy] = float4(color, 1.0);

    // Optional debug telemetry counters (STRICTLY disabled during pure benchmarks per Spec 10.1)
    if ((DirectOptFlags & 16u) != 0u)
    {
        uint wf = WaveActiveSum(cache.fastHits);
        uint ws = WaveActiveSum(cache.slowHits);
        uint wc = WaveActiveSum(cache.cacheHits);
        uint wt = WaveActiveSum(cache.totalLookups);
        if (WaveIsFirstLane())
        {
            uint dummy;
            if (wf > 0u) DebugCounters.InterlockedAdd(0u, wf, dummy);
            if (ws > 0u) DebugCounters.InterlockedAdd(4u, ws, dummy);
            if (wc > 0u) DebugCounters.InterlockedAdd(8u, wc, dummy);
            if (wt > 0u) DebugCounters.InterlockedAdd(12u, wt, dummy);
        }
    }
}

[numthreads(4, 1, 1)]
void ClearDirectCountersCS(uint3 id : SV_DispatchThreadID)
{
    if (id.x < 4u)
    {
        DebugCounters.Store(id.x * 4u, 0u);
    }
}
