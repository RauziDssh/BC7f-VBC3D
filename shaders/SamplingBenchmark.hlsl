// Sampling Benchmark Compute Shader (supports all modes M0..M12)
// Evaluates identical coherent 3D ray-like coordinate walks with per-ray block cache.

#include "VolumeSampling.hlsli"

RWStructuredBuffer<uint> OutputChecksums : register(u0);

cbuffer SamplingBenchParams : register(b0)
{
    uint3  VolumeResolution;
    uint   SamplesPerThread;

    uint3  BlocksDim;
    uint   Seed;

    float2 UVScale;
    uint   TotalGroups;
    uint   BlockStrideBytes;

    uint   DirectOptFlags;
    uint3  Pad0;
};

uint HashU32(uint x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

groupshared uint gs_checksum[64];

[numthreads(64, 1, 1)]
void SamplingBenchmarkCS(uint3 id : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint h0 = HashU32(id.x * 3u + Seed + 17u);
    uint h1 = HashU32(id.x * 3u + Seed + 41u);
    uint h2 = HashU32(id.x * 3u + Seed + 89u);

    float3 pos = float3(
        (float)(h0 & 0xFFFFu) / 65535.0,
        (float)(h1 & 0xFFFFu) / 65535.0,
        (float)(h2 & 0xFFFFu) / 65535.0);

    float3 stepDir = normalize(float3(
        (float)((h0 >> 16) & 0xFFFFu) / 32767.5 - 1.0,
        (float)((h1 >> 16) & 0xFFFFu) / 32767.5 - 1.0,
        (float)((h2 >> 16) & 0xFFFFu) / 32767.5 - 1.0)) * (1.0 / (float)max(VolumeResolution.x, 1u));

    RayBlockCache cache = InitRayBlockCache();
    float4 acc = 0.0;
    [loop]
    for (uint s = 0; s < SamplesPerThread; ++s)
    {
        float3 uvw = frac(pos + stepDir * (float)s);
        acc += SampleVolumeCached(uvw, VolumeResolution, BlocksDim, UVScale, BlockStrideBytes, DirectOptFlags, cache);
    }

    uint localHash = asuint(acc.r) ^ (asuint(acc.g) * 16777619u) ^ (asuint(acc.b) * 2166136261u) ^ asuint(acc.a);
    gs_checksum[gi] = localHash;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint stride = 32; stride > 0; stride >>= 1)
    {
        if (gi < stride) gs_checksum[gi] ^= gs_checksum[gi + stride];
        GroupMemoryBarrierWithGroupSync();
    }

    if (gi == 0u && gid.x < TotalGroups)
    {
        OutputChecksums[gid.x] = gs_checksum[0];
    }
}
