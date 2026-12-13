// M6 (4^3 / 2-bit Index, 24 bytes/block) & M7 (4^3 / 1-bit Index, 16 bytes/block)
// Analytical VBC3D Reduced-Bit Encoder Compute Shader (Spec Section 5)
// Uses quantization-level-appropriate endpoint estimation:
//   - 2-bit: PCA + 2-bit least-squares refinement + bounding-box candidate
//   - 1-bit: PCA split + exact 2-means cluster-mean endpoint optimization

#include "VBC3DExtCommon.hlsli"

Texture3D<float4> SourceVolume : register(t0);
RWByteAddressBuffer OutputBlocks : register(u0);

cbuffer LowBitEncodeParams : register(b0)
{
    uint3 VolumeResolution;
    uint  BlocksX;
    uint  BlocksY;
    uint  BlocksZ;
    float AlphaWeight;
    uint  IndexBits; // 2 (M6) or 1 (M7)
    uint3 BlockOffset;
    uint  PadTile0;
    uint3 FullBlocksDim;
    uint  PadTile1;
};

float Eval2BitCandidate(
    float4 voxels[64],
    float4 ep0F,
    float4 ep1F,
    float4 wVec,
    out uint p0,
    out uint p1,
    out uint outIdx[64])
{
    p0 = PackRGBA8(ep0F);
    p1 = PackRGBA8(ep1F);
    float4 q0 = UnpackRGBA8(p0);
    float4 q1 = UnpackRGBA8(p1);
    float4 dir = q1 - q0;
    float4 wDir = dir * wVec;
    float denom = dot(dir, wDir);

    float err = 0.0;
    if (denom < 1e-10)
    {
        [unroll]
        for (uint i = 0; i < 64; ++i)
        {
            outIdx[i] = 0u;
            float4 d = voxels[i] - q0;
            err += dot(d * d, wVec);
        }
        return err;
    }

    float invDenom = 1.0 / denom;
    [unroll]
    for (uint i = 0; i < 64; ++i)
    {
        float t = saturate(dot(voxels[i] - q0, wDir) * invDenom);
        uint idx = (uint)round(t * 3.0);
        outIdx[i] = idx;
        float4 recon = lerp(q0, q1, (float)idx * (1.0 / 3.0));
        float4 d = voxels[i] - recon;
        err += dot(d * d, wVec);
    }
    return err;
}

float Eval1BitCandidate(
    float4 voxels[64],
    float4 ep0F,
    float4 ep1F,
    float4 wVec,
    out uint p0,
    out uint p1,
    out uint outIdx[64])
{
    p0 = PackRGBA8(ep0F);
    p1 = PackRGBA8(ep1F);
    float4 q0 = UnpackRGBA8(p0);
    float4 q1 = UnpackRGBA8(p1);

    float err = 0.0;
    [unroll]
    for (uint i = 0; i < 64; ++i)
    {
        float4 d0 = voxels[i] - q0;
        float4 d1 = voxels[i] - q1;
        float e0 = dot(d0 * d0, wVec);
        float e1 = dot(d1 * d1, wVec);
        if (e1 < e0)
        {
            outIdx[i] = 1u;
            err += e1;
        }
        else
        {
            outIdx[i] = 0u;
            err += e0;
        }
    }
    return err;
}

[numthreads(4, 4, 4)]
void EncodeLowBitVBC3DCS(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= BlocksX || id.y >= BlocksY || id.z >= BlocksZ)
        return;

    uint3 baseCoord = id * 4u;
    uint3 maxCoord = VolumeResolution - 1u;
    float4 wVec = float4(1.0, 1.0, 1.0, max(AlphaWeight, 0.001));
    float4 sqrtW = sqrt(wVec);

    float4 voxels[64];
    float4 mean = 0.0;
    float4 minV = 1.0;
    float4 maxV = 0.0;

    [unroll]
    for (uint z = 0; z < 4; ++z)
    {
        [unroll]
        for (uint y = 0; y < 4; ++y)
        {
            [unroll]
            for (uint x = 0; x < 4; ++x)
            {
                uint li = (z << 4) | (y << 2) | x;
                uint3 coord = min(baseCoord + uint3(x, y, z), maxCoord);
                float4 v = SourceVolume.Load(int4(coord, 0));
                voxels[li] = v;
                mean += v;
                minV = min(minV, v);
                maxV = max(maxV, v);
            }
        }
    }
    mean *= (1.0 / 64.0);

    uint3 fullB = (FullBlocksDim.x > 0u) ? FullBlocksDim : uint3(BlocksX, BlocksY, BlocksZ);
    uint3 gBlock = id + BlockOffset;
    uint blockIdx = (gBlock.z * fullB.y + gBlock.y) * fullB.x + gBlock.x;

    // Constant block fast path
    float4 span = maxV - minV;
    if (dot(span * span, wVec) < 1e-10)
    {
        uint pMean = PackRGBA8(mean);
        if (IndexBits == 2u)
        {
            uint off = blockIdx * 24u;
            OutputBlocks.Store4(off, uint4(pMean, pMean, 0u, 0u));
            OutputBlocks.Store2(off + 16u, uint2(0u, 0u));
        }
        else
        {
            uint off = blockIdx * 16u;
            OutputBlocks.Store4(off, uint4(pMean, pMean, 0u, 0u));
        }
        return;
    }

    // Weighted covariance PCA
    float4x4 C = (float4x4)0;
    [unroll]
    for (uint i = 0; i < 64; ++i)
    {
        float4 d = (voxels[i] - mean) * sqrtW;
        C[0] += d.x * d;
        C[1] += d.y * d;
        C[2] += d.z * d;
        C[3] += d.w * d;
    }

    float4 v = C[0];
    float peak = C[0][0];
    [unroll]
    for (uint k = 1; k < 4; ++k)
    {
        if (C[k][k] > peak) { v = C[k]; peak = C[k][k]; }
    }
    [unroll]
    for (uint it = 0; it < 4; ++it)
    {
        float nrm = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)));
        if (nrm < 1e-10) break;
        v = mul(C, v / nrm);
    }
    float vLen2 = dot(v, v);
    float4 axisScaled = (vLen2 > 1e-12) ? (v * rsqrt(vLen2)) : normalize(span * sqrtW + 1e-6);

    float minProj = 1e10, maxProj = -1e10;
    float proj[64];
    [unroll]
    for (uint i = 0; i < 64; ++i)
    {
        float t = dot((voxels[i] - mean) * sqrtW, axisScaled);
        proj[i] = t;
        minProj = min(minProj, t);
        maxProj = max(maxProj, t);
    }

    float4 axisUnscaled = axisScaled / sqrtW;
    float4 pcaEp0 = saturate(mean + minProj * axisUnscaled);
    float4 pcaEp1 = saturate(mean + maxProj * axisUnscaled);

    if (IndexBits == 2u)
    {
        uint bestP0, bestP1;
        uint bestIdx[64];
        float bestErr = Eval2BitCandidate(voxels, pcaEp0, pcaEp1, wVec, bestP0, bestP1, bestIdx);

        // Least-squares endpoint fit tailored for 2-bit levels (0, 1/3, 2/3, 1)
        float sumW = 0.0, sumW2 = 0.0;
        float4 sumXW = 0.0;
        float invSpan = 1.0 / max(maxProj - minProj, 1e-6);
        [unroll]
        for (uint i = 0; i < 64; ++i)
        {
            float w = round(saturate((proj[i] - minProj) * invSpan) * 3.0) * (1.0 / 3.0);
            sumW += w;
            sumW2 += w * w;
            sumXW += voxels[i] * w;
        }
        float det = sumW2 - (sumW * sumW) / 64.0;
        if (det > 1e-5)
        {
            float4 slope = (sumXW - mean * sumW) / det;
            float4 ls0 = saturate(mean - slope * (sumW / 64.0));
            float4 ls1 = saturate(ls0 + slope);
            uint lp0, lp1;
            uint lIdx[64];
            float lErr = Eval2BitCandidate(voxels, ls0, ls1, wVec, lp0, lp1, lIdx);
            if (lErr < bestErr)
            {
                bestErr = lErr; bestP0 = lp0; bestP1 = lp1;
                [unroll] for (uint i = 0; i < 64; ++i) bestIdx[i] = lIdx[i];
            }
        }

        // Pack 24 bytes: Endpoint0, Endpoint1, 4x uint (16 x 2-bit indices per uint)
        uint4 words = 0u;
        [unroll]
        for (uint i = 0; i < 64; ++i)
        {
            words[i >> 4] |= (bestIdx[i] & 3u) << ((i & 15u) * 2u);
        }
        uint off = blockIdx * 24u;
        OutputBlocks.Store4(off, uint4(bestP0, bestP1, words.x, words.y));
        OutputBlocks.Store2(off + 16u, uint2(words.z, words.w));
    }
    else
    {
        // M7 (1-bit): Exact 2-means cluster-mean endpoints initialized from PCA midpoint split
        float mid = 0.5 * (minProj + maxProj);
        float4 sum0 = 0.0, sum1 = 0.0;
        float cnt0 = 0.0, cnt1 = 0.0;
        [unroll]
        for (uint i = 0; i < 64; ++i)
        {
            if (proj[i] <= mid) { sum0 += voxels[i]; cnt0 += 1.0; }
            else                { sum1 += voxels[i]; cnt1 += 1.0; }
        }
        float4 c0 = (cnt0 > 0.0) ? (sum0 / cnt0) : mean;
        float4 c1 = (cnt1 > 0.0) ? (sum1 / cnt1) : mean;

        // One Lloyd / 2-means refinement step for optimal 1-bit endpoints
        [unroll]
        for (uint iter = 0; iter < 2; ++iter)
        {
            sum0 = 0.0; sum1 = 0.0; cnt0 = 0.0; cnt1 = 0.0;
            [unroll]
            for (uint i = 0; i < 64; ++i)
            {
                float4 d0 = voxels[i] - c0;
                float4 d1 = voxels[i] - c1;
                if (dot(d1 * d1, wVec) < dot(d0 * d0, wVec)) { sum1 += voxels[i]; cnt1 += 1.0; }
                else                                          { sum0 += voxels[i]; cnt0 += 1.0; }
            }
            if (cnt0 > 0.0) c0 = sum0 / cnt0;
            if (cnt1 > 0.0) c1 = sum1 / cnt1;
        }

        uint bestP0, bestP1;
        uint bestIdx[64];
        Eval1BitCandidate(voxels, c0, c1, wVec, bestP0, bestP1, bestIdx);

        uint2 words = 0u;
        [unroll]
        for (uint i = 0; i < 64; ++i)
        {
            words[i >> 5] |= (bestIdx[i] & 1u) << (i & 31u);
        }
        uint off = blockIdx * 16u;
        OutputBlocks.Store4(off, uint4(bestP0, bestP1, words.x, words.y));
    }
}
