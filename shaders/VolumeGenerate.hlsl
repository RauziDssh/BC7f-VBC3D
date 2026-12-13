// Dynamic 3D Volume Generator Compute Shader (Spec Section 4.2)

RWTexture3D<float4> SourceVolume : register(u0);

cbuffer GenerateParams : register(b0)
{
    uint3 VolumeResolution;
    uint  Pattern;
    float Time;
    float Density;
    float NoiseScale;
    uint  Octaves;
    float Speed;
    uint  Seed;
    uint  EmptyConstant;
    float Pad0;
    float4 ConstantValue;
    uint3 TileVoxelOffset;
    uint  PadTile0;
    uint3 FullVolumeResolution;
    uint  PadTile1;
};

uint HashUint(uint x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

float Hash31(int3 p, uint seed)
{
    uint h = HashUint((uint)p.x * 374761393u ^ (uint)p.y * 668265263u ^ (uint)p.z * 2147483647u ^ seed * 1597334677u);
    return (float)(h & 0x00FFFFFFu) / 16777216.0;
}

float ValueNoise3D(float3 p, uint seed)
{
    int3 i = (int3)floor(p);
    float3 f = frac(p);
    float3 u = f * f * (3.0 - 2.0 * f);

    float n000 = Hash31(i + int3(0, 0, 0), seed);
    float n100 = Hash31(i + int3(1, 0, 0), seed);
    float n010 = Hash31(i + int3(0, 1, 0), seed);
    float n110 = Hash31(i + int3(1, 1, 0), seed);
    float n001 = Hash31(i + int3(0, 0, 1), seed);
    float n101 = Hash31(i + int3(1, 0, 1), seed);
    float n011 = Hash31(i + int3(0, 1, 1), seed);
    float n111 = Hash31(i + int3(1, 1, 1), seed);

    float nx00 = lerp(n000, n100, u.x);
    float nx10 = lerp(n010, n110, u.x);
    float nx01 = lerp(n001, n101, u.x);
    float nx11 = lerp(n011, n111, u.x);
    float nxy0 = lerp(nx00, nx10, u.y);
    float nxy1 = lerp(nx01, nx11, u.y);
    return lerp(nxy0, nxy1, u.z);
}

float FBM(float3 p, uint octaves, uint seed)
{
    float value = 0.0;
    float amp = 0.5;
    float freq = 1.0;
    uint clampedOct = clamp(octaves, 1u, 8u);
    [loop]
    for (uint o = 0; o < clampedOct; ++o)
    {
        value += amp * ValueNoise3D(p * freq, seed + o * 97u);
        freq *= 2.02;
        amp *= 0.5;
    }
    return value;
}

float4 EvaluateVolume(float3 uvw, uint3 voxelId, float t)
{
    float3 p = uvw * 2.0 - 1.0; // [-1, 1]
    float r = length(p);

    // 0: Animated Smoke (3D FBM noise, default)
    if (Pattern == 0u)
    {
        float3 flow = float3(0.0, -t * 0.45, t * 0.15);
        float3 q = uvw * NoiseScale + flow;
        float n = FBM(q, Octaves, Seed);
        float radialFalloff = smoothstep(0.95, 0.25, length(p * float3(1.15, 0.9, 1.15)));
        float d = saturate((n * 1.45 - 0.35) * radialFalloff * Density);
        // Warm core to cool outer plume
        float heat = saturate(smoothstep(0.65, 0.1, r) * n * 1.4);
        float3 col = lerp(float3(0.32, 0.42, 0.58), float3(1.0, 0.52, 0.18), heat);
        col = lerp(col, float3(0.95, 0.94, 0.92), saturate(d * 0.65));
        return float4(col, d);
    }

    // 1: Moving Spheres
    if (Pattern == 1u)
    {
        float3 colAcc = 0.0;
        float dAcc = 0.0;
        float3 colors[4] = {
            float3(0.95, 0.25, 0.20),
            float3(0.20, 0.85, 0.35),
            float3(0.20, 0.45, 0.98),
            float3(0.95, 0.78, 0.18)
        };
        [unroll]
        for (uint i = 0; i < 4; ++i)
        {
            float phase = (float)i * 1.5707963 + (float)(Seed % 17u) * 0.37;
            float3 center = float3(
                0.45 * sin(t * (0.9 + 0.15 * i) + phase),
                0.40 * cos(t * (0.7 + 0.2 * i) + phase * 1.3),
                0.45 * sin(t * (0.8 + 0.1 * i) + phase * 2.1));
            float radius = 0.28 + 0.06 * sin(t * 1.8 + phase);
            float dist = length(p - center);
            float sphereD = smoothstep(radius, radius * 0.55, dist);
            colAcc += colors[i] * sphereD;
            dAcc += sphereD;
        }
        float d = saturate(dAcc * Density);
        float3 col = (dAcc > 1e-4) ? saturate(colAcc / dAcc) : float3(0.0, 0.0, 0.0);
        return float4(col, d);
    }

    // 2: Metaballs
    if (Pattern == 2u)
    {
        float field = 0.0;
        float3 colWeighted = 0.0;
        float3 palette[5] = {
            float3(0.95, 0.35, 0.55),
            float3(0.25, 0.88, 0.82),
            float3(0.98, 0.68, 0.22),
            float3(0.55, 0.40, 0.98),
            float3(0.45, 0.95, 0.38)
        };
        [unroll]
        for (uint i = 0; i < 5; ++i)
        {
            float ph = (float)i * 1.256637 + (float)(Seed % 31u) * 0.21;
            float3 c = float3(
                0.48 * cos(t * (0.8 + 0.12 * i) + ph),
                0.48 * sin(t * (0.65 + 0.18 * i) + ph * 1.7),
                0.42 * cos(t * (0.95 + 0.09 * i) - ph * 0.8));
            float d2 = dot(p - c, p - c) + 0.035;
            float contrib = 0.055 / d2;
            field += contrib;
            colWeighted += palette[i] * contrib;
        }
        float d = saturate(smoothstep(1.1, 2.2, field) * Density);
        float3 col = saturate(colWeighted / max(field, 1e-4));
        return float4(col, d);
    }

    // 3: Vortex
    if (Pattern == 3u)
    {
        float y = p.y;
        float angle = atan2(p.z, p.x);
        float cylR = length(p.xz);
        float twist = angle + y * 5.0 - t * 2.4;
        float arm = 0.5 + 0.5 * sin(twist * 3.0 + cylR * 6.0);
        float funnelR = 0.22 + 0.45 * saturate((y + 1.0) * 0.5);
        float shell = exp(-pow((cylR - funnelR) / 0.18, 2.0));
        float n = FBM(float3(cos(twist) * 1.5, y * 2.5 - t * 0.8, sin(twist) * 1.5) * (NoiseScale * 0.4), Octaves, Seed);
        float d = saturate(shell * (0.45 + 0.75 * arm * n) * smoothstep(1.0, 0.8, abs(y)) * Density);
        float3 col = lerp(float3(0.15, 0.55, 0.95), float3(0.92, 0.96, 1.0), saturate(arm * 0.7 + (y + 1.0) * 0.2));
        return float4(col, d);
    }

    // 4: Gradient X
    if (Pattern == 4u)
    {
        float g = frac(uvw.x + t * 0.08);
        return float4(g, 1.0 - g, 0.5 * g + 0.25, saturate(g * Density));
    }

    // 5: Gradient Y
    if (Pattern == 5u)
    {
        float g = frac(uvw.y + t * 0.08);
        return float4(0.5 * g + 0.25, g, 1.0 - g, saturate(g * Density));
    }

    // 6: Gradient Z
    if (Pattern == 6u)
    {
        float g = frac(uvw.z + t * 0.08);
        return float4(1.0 - g, 0.5 * g + 0.25, g, saturate(g * Density));
    }

    // 7: Checkerboard (high-frequency discontinuous boundaries)
    if (Pattern == 7u)
    {
        float freq = max(2.0, round(NoiseScale * 4.0));
        int3 cell = (int3)floor(uvw * freq + float3(t * 0.35, 0.0, 0.0));
        uint parity = (uint)((cell.x + cell.y + cell.z) & 1);
        float3 col = parity ? float3(0.95, 0.92, 0.20) : float3(0.15, 0.22, 0.88);
        float a = parity ? saturate(0.85 * Density) : saturate(0.12 * Density);
        return float4(col, a);
    }

    // 8: Random Noise (worst-case for block compression)
    if (Pattern == 8u)
    {
        uint frameSeed = Seed + (uint)(floor(t * 60.0)) * 7919u;
        float r0 = Hash31((int3)voxelId, frameSeed + 11u);
        float g0 = Hash31((int3)voxelId, frameSeed + 23u);
        float b0 = Hash31((int3)voxelId, frameSeed + 37u);
        float a0 = Hash31((int3)voxelId, frameSeed + 53u) * Density;
        return float4(r0, g0, b0, saturate(a0));
    }

    // 9: Constant / Empty
    if (EmptyConstant != 0u)
    {
        return float4(0.0, 0.0, 0.0, 0.0);
    }
    return float4(ConstantValue.rgb, saturate(ConstantValue.a * Density));
}

[numthreads(8, 8, 4)]
void GenerateVolumeCS(uint3 id : SV_DispatchThreadID)
{
    if (any(id >= VolumeResolution))
        return;

    uint3 fullRes = (FullVolumeResolution.x > 0u) ? FullVolumeResolution : VolumeResolution;
    uint3 globalId = id + TileVoxelOffset;
    float3 uvw = (float3(globalId) + 0.5) / float3(fullRes);
    SourceVolume[id] = saturate(EvaluateVolume(uvw, globalId, Time * Speed));
}
