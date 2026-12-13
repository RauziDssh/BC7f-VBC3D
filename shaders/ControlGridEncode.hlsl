// VBC3D Control Grid Analytical Encoder Compute Shader (Spec Section 6)
// Supports:
//   M8:  Block 4^3 / Control Grid 2^3 (16 bytes, 16:1)
//   M9:  Block 8^3 / Control Grid 4^3 (72 bytes, 28.44:1)
//   M10: Block 8^3 / Control Grid 3^3 (35 bytes tight or 36 bytes aligned, 58.51:1)
//   M11: Block 8^3 / Control Grid 2^3 (16 bytes, 128:1)
//
// FittingMethod:
//   0 = Direct Sampling at control grid nodes
//   1 = Separable 1D Least Squares Fitting (P_z x P_y x P_x, no runtime inversion)
//   2 = Least Squares Fitting + Post-Quantization Error Correction
//
// Uses 1 threadgroup [numthreads(4, 4, 4)] (64 threads) per block for fast cooperative
// covariance, PCA, separable LS projection, and parallel post-quantization refinement.

#include "VBC3DExtCommon.hlsli"

Texture3D<float4> SourceVolume : register(t0);
RWByteAddressBuffer OutputBlocks : register(u0);

cbuffer ControlGridEncodeParams : register(b0)
{
    uint3 VolumeResolution;
    uint  BlocksX;
    uint  BlocksY;
    uint  BlocksZ;
    uint  BlockSize;        // 4 or 8
    uint  GridSize;         // 2, 3, or 4
    uint  BlockStrideBytes; // 16, 35, 36, or 72
    uint  FittingMethod;    // 0=Direct, 1=LS, 2=LS+QuantRefine
    float AlphaWeight;
    uint  Pad0;
    uint3 BlockOffset;
    uint  PadTile0;
    uint3 FullBlocksDim;
    uint  PadTile1;
};

groupshared float4 gs_vec4[64];
groupshared float4 gs_min4[64];
groupshared float4 gs_max4[64];
groupshared float  gs_cov[64][10]; // Upper triangle of symmetric 4x4 covariance
groupshared float  gs_fmin[64];
groupshared float  gs_fmax[64];

groupshared float4 gs_mean;
groupshared float4 gs_axisScaled;
groupshared float4 gs_ep0;
groupshared float4 gs_ep1;
groupshared uint   gs_packedEp0;
groupshared uint   gs_packedEp1;
groupshared uint   gs_isConstant;

groupshared float  gs_t[512];    // Scalar index field for up to 8x8x8 = 512 voxels
groupshared float  gs_tmpX[256]; // Max 8 * 8 * 4 = 256
groupshared float  gs_tmpY[128]; // Max 8 * 4 * 4 = 128
groupshared float  gs_cgF[64];   // Max 4 * 4 * 4 = 64 control points
groupshared uint   gs_cgQ[64];   // Quantized 8-bit UNORM control points

float EvalPWeight(uint B, uint G, uint gIdx, uint bIdx)
{
    if (B == 4u) return kPinverse_4_2[gIdx][bIdx];
    if (G == 2u) return kPinverse_8_2[gIdx][bIdx];
    if (G == 3u) return kPinverse_8_3[gIdx][bIdx];
    return kPinverse_8_4[gIdx][bIdx];
}

float EvalCGTrilinearGS(uint G, float3 uvw)
{
    float3 s = saturate(uvw) * (float)(G - 1u);
    uint3 g0 = min((uint3)floor(s), (G - 2u).xxx);
    uint3 g1 = g0 + 1u;
    float3 f = s - float3(g0);
    uint g2 = G * G;
    float c000 = (float)gs_cgQ[g0.z * g2 + g0.y * G + g0.x];
    float c100 = (float)gs_cgQ[g0.z * g2 + g0.y * G + g1.x];
    float c010 = (float)gs_cgQ[g0.z * g2 + g1.y * G + g0.x];
    float c110 = (float)gs_cgQ[g0.z * g2 + g1.y * G + g1.x];
    float c001 = (float)gs_cgQ[g1.z * g2 + g0.y * G + g0.x];
    float c101 = (float)gs_cgQ[g1.z * g2 + g0.y * G + g1.x];
    float c011 = (float)gs_cgQ[g1.z * g2 + g1.y * G + g0.x];
    float c111 = (float)gs_cgQ[g1.z * g2 + g1.y * G + g1.x];
    float c00 = lerp(c000, c100, f.x);
    float c10 = lerp(c010, c110, f.x);
    float c01 = lerp(c001, c101, f.x);
    float c11 = lerp(c011, c111, f.x);
    return lerp(lerp(c00, c10, f.y), lerp(c01, c11, f.y), f.z) * (1.0 / 255.0);
}

// 1D tent basis weight of control point gIdx at voxel position u in [0, 1]
float Basis1D(uint G, uint gIdx, float u)
{
    float s = u * (float)(G - 1u);
    return max(0.0, 1.0 - abs(s - (float)gIdx));
}

[numthreads(4, 4, 4)]
void EncodeControlGridCS(
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID,
    uint  gi : SV_GroupIndex)
{
    if (gid.x >= BlocksX || gid.y >= BlocksY || gid.z >= BlocksZ)
        return;

    const uint B = BlockSize;
    const uint G = GridSize;
    const uint voxelCount = B * B * B; // 64 or 512
    const uint3 baseCoord = gid * B;
    const uint3 maxCoord = VolumeResolution - 1u;

    const float4 wVec = float4(1.0, 1.0, 1.0, max(AlphaWeight, 0.001));
    const float4 sqrtW = sqrt(wVec);

    // Step 1: Load voxels & compute local mean, min, max
    float4 localSum = 0.0;
    float4 localMin = 1.0;
    float4 localMax = 0.0;

    float4 vCache[8]; // 1 voxel for B=4, 8 voxels for B=8
    const uint perThread = (B == 4u) ? 1u : 8u;

    for (uint k = 0; k < perThread; ++k)
    {
        uint3 loc = (B == 4u) ? gtid : uint3(gtid.x * 2u + (k & 1u), gtid.y * 2u + ((k >> 1) & 1u), gtid.z * 2u + ((k >> 2) & 1u));
        float4 v = SourceVolume.Load(int4(min(baseCoord + loc, maxCoord), 0));
        vCache[k] = v;
        localSum += v;
        localMin = min(localMin, v);
        localMax = max(localMax, v);
    }

    gs_vec4[gi] = localSum;
    gs_min4[gi] = localMin;
    gs_max4[gi] = localMax;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint stride = 32; stride > 0; stride >>= 1)
    {
        if (gi < stride)
        {
            gs_vec4[gi] += gs_vec4[gi + stride];
            gs_min4[gi]  = min(gs_min4[gi], gs_min4[gi + stride]);
            gs_max4[gi]  = max(gs_max4[gi], gs_max4[gi + stride]);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (gi == 0u)
    {
        gs_mean = gs_vec4[0] / (float)voxelCount;
        float4 span = gs_max4[0] - gs_min4[0];
        gs_isConstant = (dot(span * span, wVec) < 1e-10) ? 1u : 0u;
        if (gs_isConstant != 0u)
        {
            uint p = PackRGBA8(gs_mean);
            gs_packedEp0 = p;
            gs_packedEp1 = p;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Uniform / constant block fast path (zero-division safe per Spec 6.3)
    if (gs_isConstant != 0u)
    {
        if (gi == 0u)
        {
            uint3 fullB = (FullBlocksDim.x > 0u) ? FullBlocksDim : uint3(BlocksX, BlocksY, BlocksZ);
        uint3 gBlock = gid + BlockOffset;
        uint blockIdx = (gBlock.z * fullB.y + gBlock.y) * fullB.x + gBlock.x;
            uint baseOff = blockIdx * BlockStrideBytes;
            if (BlockStrideBytes == 16u)
            {
                OutputBlocks.Store4(baseOff, uint4(gs_packedEp0, gs_packedEp1, 0u, 0u));
            }
            else if (BlockStrideBytes == 72u)
            {
                OutputBlocks.Store2(baseOff, uint2(gs_packedEp0, gs_packedEp1));
                for (uint w = 0; w < 16u; w += 4u) OutputBlocks.Store4(baseOff + 8u + w * 4u, uint4(0u, 0u, 0u, 0u));
            }
            else if (BlockStrideBytes == 36u)
            {
                OutputBlocks.Store2(baseOff, uint2(gs_packedEp0, gs_packedEp1));
                for (uint w = 0; w < 7u; ++w) OutputBlocks.Store(baseOff + 8u + w * 4u, 0u);
            }
            else // Tight 35-byte ByteAddressBuffer
            {
                StoreUnalignedU32AtomicBAB(OutputBlocks, baseOff, gs_packedEp0);
                StoreUnalignedU32AtomicBAB(OutputBlocks, baseOff + 4u, gs_packedEp1);
                for (uint b = 0; b < 27u; ++b) StoreByteAtomicBAB(OutputBlocks, baseOff + 8u + b, 0u);
            }
        }
        return;
    }

    // Step 2: Weighted 4x4 covariance matrix reduction
    float4 mean = gs_mean;
    float c00 = 0, c01 = 0, c02 = 0, c03 = 0, c11 = 0, c12 = 0, c13 = 0, c22 = 0, c23 = 0, c33 = 0;
    for (uint k = 0; k < perThread; ++k)
    {
        float4 d = (vCache[k] - mean) * sqrtW;
        c00 += d.x * d.x; c01 += d.x * d.y; c02 += d.x * d.z; c03 += d.x * d.w;
        c11 += d.y * d.y; c12 += d.y * d.z; c13 += d.y * d.w;
        c22 += d.z * d.z; c23 += d.z * d.w;
        c33 += d.w * d.w;
    }
    gs_cov[gi][0] = c00; gs_cov[gi][1] = c01; gs_cov[gi][2] = c02; gs_cov[gi][3] = c03;
    gs_cov[gi][4] = c11; gs_cov[gi][5] = c12; gs_cov[gi][6] = c13;
    gs_cov[gi][7] = c22; gs_cov[gi][8] = c23; gs_cov[gi][9] = c33;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint stride = 32; stride > 0; stride >>= 1)
    {
        if (gi < stride)
        {
            [unroll]
            for (uint m = 0; m < 10; ++m) gs_cov[gi][m] += gs_cov[gi + stride][m];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // Step 3: Principal axis via 4 power iterations on thread 0
    if (gi == 0u)
    {
        float4x4 C;
        C[0] = float4(gs_cov[0][0], gs_cov[0][1], gs_cov[0][2], gs_cov[0][3]);
        C[1] = float4(gs_cov[0][1], gs_cov[0][4], gs_cov[0][5], gs_cov[0][6]);
        C[2] = float4(gs_cov[0][2], gs_cov[0][5], gs_cov[0][7], gs_cov[0][8]);
        C[3] = float4(gs_cov[0][3], gs_cov[0][6], gs_cov[0][8], gs_cov[0][9]);

        float4 v = C[0];
        float peak = C[0][0];
        [unroll]
        for (uint r = 1; r < 4; ++r)
        {
            if (C[r][r] > peak) { v = C[r]; peak = C[r][r]; }
        }
        [unroll]
        for (uint it = 0; it < 4; ++it)
        {
            float nrm = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)));
            if (nrm < 1e-10) break;
            v = mul(C, v / nrm);
        }
        float vLen2 = dot(v, v);
        float4 span = gs_max4[0] - gs_min4[0];
        gs_axisScaled = (vLen2 > 1e-12) ? (v * rsqrt(vLen2)) : normalize(span * sqrtW + 1e-6);
    }
    GroupMemoryBarrierWithGroupSync();

    // Step 4: Project all voxels to find endpoint range
    float4 axisS = gs_axisScaled;
    float pMin = 1e10, pMax = -1e10;
    for (uint k = 0; k < perThread; ++k)
    {
        float p = dot((vCache[k] - mean) * sqrtW, axisS);
        pMin = min(pMin, p);
        pMax = max(pMax, p);
    }
    gs_fmin[gi] = pMin;
    gs_fmax[gi] = pMax;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint stride = 32; stride > 0; stride >>= 1)
    {
        if (gi < stride)
        {
            gs_fmin[gi] = min(gs_fmin[gi], gs_fmin[gi + stride]);
            gs_fmax[gi] = max(gs_fmax[gi], gs_fmax[gi + stride]);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // Step 5: Quantize endpoints to RGBA8
    if (gi == 0u)
    {
        float4 axisUn = axisS / sqrtW;
        float4 ep0F = saturate(mean + gs_fmin[0] * axisUn);
        float4 ep1F = saturate(mean + gs_fmax[0] * axisUn);
        gs_packedEp0 = PackRGBA8(ep0F);
        gs_packedEp1 = PackRGBA8(ep1F);
        gs_ep0 = UnpackRGBA8(gs_packedEp0);
        gs_ep1 = UnpackRGBA8(gs_packedEp1);
    }
    GroupMemoryBarrierWithGroupSync();

    // Step 6: Project every voxel onto quantized [ep0, ep1] -> scalar index field gs_t[0..B^3-1]
    float4 q0 = gs_ep0;
    float4 q1 = gs_ep1;
    float4 dir = q1 - q0;
    float4 wDir = dir * wVec;
    float denom = dot(dir, wDir);
    float invDenom = (denom > 1e-10) ? (1.0 / denom) : 0.0;

    for (uint k = 0; k < perThread; ++k)
    {
        uint3 loc = (B == 4u) ? gtid : uint3(gtid.x * 2u + (k & 1u), gtid.y * 2u + ((k >> 1) & 1u), gtid.z * 2u + ((k >> 2) & 1u));
        float t = (denom > 1e-10) ? saturate(dot(vCache[k] - q0, wDir) * invDenom) : 0.0;
        uint li = (loc.z * B + loc.y) * B + loc.x;
        gs_t[li] = t;
    }
    GroupMemoryBarrierWithGroupSync();

    // Step 7: Fit Control Grid (Direct Sampling vs Separable 1D Least Squares)
    const uint numCG = G * G * G;
    if (FittingMethod == 0u)
    {
        // Direct sampling at control point locations
        if (gi < numCG)
        {
            uint gz = gi / (G * G);
            uint gy = (gi / G) % G;
            uint gx = gi % G;
            float3 pos = float3(gx, gy, gz) * ((float)(B - 1u) / (float)(G - 1u));
            uint3 i0 = min((uint3)floor(pos), (B - 2u).xxx);
            uint3 i1 = i0 + 1u;
            float3 f = pos - float3(i0);
            float t000 = gs_t[(i0.z * B + i0.y) * B + i0.x];
            float t100 = gs_t[(i0.z * B + i0.y) * B + i1.x];
            float t010 = gs_t[(i0.z * B + i1.y) * B + i0.x];
            float t110 = gs_t[(i0.z * B + i1.y) * B + i1.x];
            float t001 = gs_t[(i1.z * B + i0.y) * B + i0.x];
            float t101 = gs_t[(i1.z * B + i0.y) * B + i1.x];
            float t011 = gs_t[(i1.z * B + i1.y) * B + i0.x];
            float t111 = gs_t[(i1.z * B + i1.y) * B + i1.x];
            float c00 = lerp(t000, t100, f.x);
            float c10 = lerp(t010, t110, f.x);
            float c01 = lerp(t001, t101, f.x);
            float c11 = lerp(t011, t111, f.x);
            float val = lerp(lerp(c00, c10, f.y), lerp(c01, c11, f.y), f.z);
            gs_cgF[gi] = val;
            gs_cgQ[gi] = (uint)round(saturate(val) * 255.0);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    else
    {
        // Separable 1D Least Squares: P_x -> P_y -> P_z
        // Pass X: B*B threads (gi < B*B), each computes G outputs along X
        if (gi < B * B)
        {
            uint z = gi / B;
            uint y = gi % B;
            uint rowBase = (z * B + y) * B;
            for (uint gx = 0; gx < G; ++gx)
            {
                float acc = 0.0;
                for (uint x = 0; x < B; ++x)
                    acc += EvalPWeight(B, G, gx, x) * gs_t[rowBase + x];
                gs_tmpX[(z * B + y) * G + gx] = acc;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // Pass Y: B*G threads (gi < B*G), each computes G outputs along Y
        if (gi < B * G)
        {
            uint z = gi / G;
            uint gx = gi % G;
            for (uint gy = 0; gy < G; ++gy)
            {
                float acc = 0.0;
                for (uint y = 0; y < B; ++y)
                    acc += EvalPWeight(B, G, gy, y) * gs_tmpX[(z * B + y) * G + gx];
                gs_tmpY[(z * G + gy) * G + gx] = acc;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // Pass Z: G*G threads (gi < G*G), each computes G outputs along Z
        if (gi < G * G)
        {
            uint gy = gi / G;
            uint gx = gi % G;
            for (uint gz = 0; gz < G; ++gz)
            {
                float acc = 0.0;
                for (uint z = 0; z < B; ++z)
                    acc += EvalPWeight(B, G, gz, z) * gs_tmpY[(z * G + gy) * G + gx];
                uint cgIdx = (gz * G + gy) * G + gx;
                gs_cgF[cgIdx] = acc;
                gs_cgQ[cgIdx] = (uint)round(saturate(acc) * 255.0);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // Step 8: Post-quantization error correction (FittingMethod == 2)
        // Compute quantized reconstruction residual in parallel across all 64 threads,
        // then apply 1-step separable residual projection P_z x P_y x P_x in O(B) instead of O(B^3)!
        if (FittingMethod == 2u)
        {
            float invBm1 = 1.0 / (float)(B - 1u);
            for (uint k = 0; k < perThread; ++k)
            {
                uint3 loc = (B == 4u) ? gtid : uint3(gtid.x * 2u + (k & 1u), gtid.y * 2u + ((k >> 1) & 1u), gtid.z * 2u + ((k >> 2) & 1u));
                uint li = (loc.z * B + loc.y) * B + loc.x;
                float reconT = EvalCGTrilinearGS(G, float3(loc) * invBm1);
                gs_t[li] = gs_t[li] - reconT; // residual
            }
            GroupMemoryBarrierWithGroupSync();

            // Separable 1D LS projection of residual onto control points!
            if (gi < B * B)
            {
                uint z = gi / B, y = gi % B;
                uint rowBase = (z * B + y) * B;
                for (uint gx = 0; gx < G; ++gx)
                {
                    float acc = 0.0;
                    for (uint x = 0; x < B; ++x) acc += EvalPWeight(B, G, gx, x) * gs_t[rowBase + x];
                    gs_tmpX[(z * B + y) * G + gx] = acc;
                }
            }
            GroupMemoryBarrierWithGroupSync();

            if (gi < B * G)
            {
                uint z = gi / G, gx = gi % G;
                for (uint gy = 0; gy < G; ++gy)
                {
                    float acc = 0.0;
                    for (uint y = 0; y < B; ++y) acc += EvalPWeight(B, G, gy, y) * gs_tmpX[(z * B + y) * G + gx];
                    gs_tmpY[(z * G + gy) * G + gx] = acc;
                }
            }
            GroupMemoryBarrierWithGroupSync();

            if (gi < G * G)
            {
                uint gy = gi / G, gx = gi % G;
                for (uint gz = 0; gz < G; ++gz)
                {
                    float acc = 0.0;
                    for (uint z = 0; z < B; ++z) acc += EvalPWeight(B, G, gz, z) * gs_tmpY[(z * G + gy) * G + gx];
                    uint cgIdx = (gz * G + gy) * G + gx;
                    int deltaQ = clamp((int)round(acc * 255.0), -4, 4);
                    gs_cgQ[cgIdx] = (uint)clamp((int)gs_cgQ[cgIdx] + deltaQ, 0, 255);
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    // Step 9: Pack & store block to GPU buffer (Thread 0)
    if (gi == 0u)
    {
        uint3 fullB = (FullBlocksDim.x > 0u) ? FullBlocksDim : uint3(BlocksX, BlocksY, BlocksZ);
        uint3 gBlock = gid + BlockOffset;
        uint blockIdx = (gBlock.z * fullB.y + gBlock.y) * fullB.x + gBlock.x;
        uint baseOff = blockIdx * BlockStrideBytes;

        if (BlockStrideBytes == 16u) // M8 (4^3/2^3) or M11 (8^3/2^3)
        {
            uint w0 = (gs_cgQ[0] & 0xFFu) | ((gs_cgQ[1] & 0xFFu) << 8) | ((gs_cgQ[2] & 0xFFu) << 16) | ((gs_cgQ[3] & 0xFFu) << 24);
            uint w1 = (gs_cgQ[4] & 0xFFu) | ((gs_cgQ[5] & 0xFFu) << 8) | ((gs_cgQ[6] & 0xFFu) << 16) | ((gs_cgQ[7] & 0xFFu) << 24);
            OutputBlocks.Store4(baseOff, uint4(gs_packedEp0, gs_packedEp1, w0, w1));
        }
        else if (BlockStrideBytes == 72u) // M9 (8^3/4^3)
        {
            OutputBlocks.Store2(baseOff, uint2(gs_packedEp0, gs_packedEp1));
            for (uint i = 0; i < 64u; i += 16u)
            {
                uint4 pack;
                pack.x = gs_cgQ[i + 0]  | (gs_cgQ[i + 1]  << 8) | (gs_cgQ[i + 2]  << 16) | (gs_cgQ[i + 3]  << 24);
                pack.y = gs_cgQ[i + 4]  | (gs_cgQ[i + 5]  << 8) | (gs_cgQ[i + 6]  << 16) | (gs_cgQ[i + 7]  << 24);
                pack.z = gs_cgQ[i + 8]  | (gs_cgQ[i + 9]  << 8) | (gs_cgQ[i + 10] << 16) | (gs_cgQ[i + 11] << 24);
                pack.w = gs_cgQ[i + 12] | (gs_cgQ[i + 13] << 8) | (gs_cgQ[i + 14] << 16) | (gs_cgQ[i + 15] << 24);
                OutputBlocks.Store4(baseOff + 8u + i, pack);
            }
        }
        else if (BlockStrideBytes == 36u) // M10 Aligned 36B
        {
            OutputBlocks.Store2(baseOff, uint2(gs_packedEp0, gs_packedEp1));
            for (uint w = 0; w < 6u; ++w)
            {
                uint i = w * 4u;
                uint packed = gs_cgQ[i] | (gs_cgQ[i + 1] << 8) | (gs_cgQ[i + 2] << 16) | (gs_cgQ[i + 3] << 24);
                OutputBlocks.Store(baseOff + 8u + i, packed);
            }
            uint tail = gs_cgQ[24] | (gs_cgQ[25] << 8) | (gs_cgQ[26] << 16);
            OutputBlocks.Store(baseOff + 32u, tail);
        }
        else // M10 Tight 35B ByteAddressBuffer (race-free atomic edge writes + fast aligned interior)
        {
            StoreUnalignedU32AtomicBAB(OutputBlocks, baseOff, gs_packedEp0);
            StoreUnalignedU32AtomicBAB(OutputBlocks, baseOff + 4u, gs_packedEp1);
            for (uint w = 0; w < 6u; ++w)
            {
                uint i = w * 4u;
                uint packed = gs_cgQ[i] | (gs_cgQ[i + 1] << 8) | (gs_cgQ[i + 2] << 16) | (gs_cgQ[i + 3] << 24);
                StoreUnalignedU32AtomicBAB(OutputBlocks, baseOff + 8u + i, packed);
            }
            StoreByteAtomicBAB(OutputBlocks, baseOff + 32u, gs_cgQ[24]);
            StoreByteAtomicBAB(OutputBlocks, baseOff + 33u, gs_cgQ[25]);
            StoreByteAtomicBAB(OutputBlocks, baseOff + 34u, gs_cgQ[26]);
        }
    }
}
