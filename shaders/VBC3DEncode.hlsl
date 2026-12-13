// VBC3D Analytical 3D Block Encoder Compute Shader (Spec Section 5.4)
// Compresses 4x4x4 = 64 voxels into 32 bytes (4 bit/voxel, 8:1 compression).
// Uses weighted RGBA covariance PCA, projection, optional least-squares refinement,
// and real reconstruction error candidate selection with configurable AlphaWeight.

#include "VBC3DCommon.hlsli"

Texture3D<float4> SourceVolume : register(t0);
RWStructuredBuffer<VBC3DBlock> OutputBlocks : register(u0);

cbuffer VBC3DEncodeParams : register(b0)
{
    uint3 VolumeResolution;
    uint  BlocksX;
    uint  BlocksY;
    uint  BlocksZ;
    float AlphaWeight;
    uint  EnableLSRefine;
};

float WeightedEvalCandidate(
    float4 voxels[64],
    float4 ep0Float,
    float4 ep1Float,
    float4 wVec,
    out uint packedEp0,
    out uint packedEp1,
    out uint outIdx[64])
{
    packedEp0 = PackRGBA8(ep0Float);
    packedEp1 = PackRGBA8(ep1Float);
    float4 q0 = UnpackRGBA8(packedEp0);
    float4 q1 = UnpackRGBA8(packedEp1);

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
            float4 diff = voxels[i] - q0;
            err += dot(diff * diff, wVec);
        }
        return err;
    }

    float invDenom = 1.0 / denom;
    [unroll]
    for (uint i = 0; i < 64; ++i)
    {
        float t = saturate(dot(voxels[i] - q0, wDir) * invDenom);
        uint idx = (uint)round(t * 7.0);
        outIdx[i] = idx;
        float4 recon = lerp(q0, q1, (float)idx / 7.0);
        float4 diff = voxels[i] - recon;
        err += dot(diff * diff, wVec);
    }
    return err;
}

[numthreads(4, 4, 4)]
void EncodeVBC3DCS(uint3 id : SV_DispatchThreadID)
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

    // 1. Load 64 voxels & compute mean / bounds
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

    uint blockIdx = (id.z * BlocksY + id.y) * BlocksX + id.x;

    // Handle degenerate / constant block immediately
    float4 span = maxV - minV;
    if (dot(span * span, wVec) < 1e-10)
    {
        VBC3DBlock blk = (VBC3DBlock)0;
        uint pMean = PackRGBA8(mean);
        blk.Endpoint0 = pMean;
        blk.Endpoint1 = pMean;
        OutputBlocks[blockIdx] = blk;
        return;
    }

    // 2. Compute weighted 4x4 covariance matrix in sqrt(W)-scaled space
    //    so principal axis aligns with the same weighted inner product (Spec 5.4)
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

    // Power iteration initialized from highest-variance row
    float4 v = C[0];
    float peak = C[0][0];
    [unroll]
    for (uint k = 1; k < 4; ++k)
    {
        if (C[k][k] > peak)
        {
            v = C[k];
            peak = C[k][k];
        }
    }
    [unroll]
    for (uint iter = 0; iter < 4; ++iter)
    {
        float nrm = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)));
        if (nrm < 1e-10) break;
        v = mul(C, v / nrm);
    }

    float vLen2 = dot(v, v);
    float4 axisScaled = (vLen2 > 1e-12) ? (v * rsqrt(vLen2)) : normalize(span * sqrtW + 1e-6);

    // 3. Project voxels onto weighted principal axis to find initial endpoint candidate
    float minProj = 1e10;
    float maxProj = -1e10;
    float projVals[64];
    [unroll]
    for (uint i = 0; i < 64; ++i)
    {
        float t = dot((voxels[i] - mean) * sqrtW, axisScaled);
        projVals[i] = t;
        minProj = min(minProj, t);
        maxProj = max(maxProj, t);
    }

    float4 axisUnscaled = axisScaled / sqrtW;
    float4 cand0Ep0 = saturate(mean + minProj * axisUnscaled);
    float4 cand0Ep1 = saturate(mean + maxProj * axisUnscaled);

    // Candidate 0: PCA range endpoints
    uint bestEp0, bestEp1;
    uint bestIdx[64];
    float bestErr = WeightedEvalCandidate(voxels, cand0Ep0, cand0Ep1, wVec, bestEp0, bestEp1, bestIdx);

    // Candidate 1: Least-squares endpoint refinement with fixed 3-bit indices
    if (EnableLSRefine != 0u)
    {
        float sumW = 0.0;
        float sumW2 = 0.0;
        float4 sumXW = 0.0;
        float invSpan = 1.0 / max(maxProj - minProj, 1e-6);
        [unroll]
        for (uint i = 0; i < 64; ++i)
        {
            float tNorm = saturate((projVals[i] - minProj) * invSpan);
            float w = round(tNorm * 7.0) / 7.0;
            sumW += w;
            sumW2 += w * w;
            sumXW += voxels[i] * w;
        }
        float det = sumW2 - (sumW * sumW) / 64.0;
        if (det > 1e-5)
        {
            float4 slope = (sumXW - mean * sumW) / det;
            float4 lsEp0 = saturate(mean - slope * (sumW / 64.0));
            float4 lsEp1 = saturate(lsEp0 + slope);

            uint lsPacked0, lsPacked1;
            uint lsIdx[64];
            float lsErr = WeightedEvalCandidate(voxels, lsEp0, lsEp1, wVec, lsPacked0, lsPacked1, lsIdx);
            if (lsErr < bestErr)
            {
                bestErr = lsErr;
                bestEp0 = lsPacked0;
                bestEp1 = lsPacked1;
                [unroll]
                for (uint i = 0; i < 64; ++i) bestIdx[i] = lsIdx[i];
            }
        }
    }

    // Candidate 2: Bounding-box diagonal endpoints (helps high-frequency / checkerboard blocks)
    {
        uint bbPacked0, bbPacked1;
        uint bbIdx[64];
        float bbErr = WeightedEvalCandidate(voxels, minV, maxV, wVec, bbPacked0, bbPacked1, bbIdx);
        if (bbErr < bestErr)
        {
            bestErr = bbErr;
            bestEp0 = bbPacked0;
            bestEp1 = bbPacked1;
            [unroll]
            for (uint i = 0; i < 64; ++i) bestIdx[i] = bbIdx[i];
        }
    }

    // 5. Pack fixed 32-byte VBC3DBlock
    VBC3DBlock outBlk = (VBC3DBlock)0;
    outBlk.Endpoint0 = bestEp0;
    outBlk.Endpoint1 = bestEp1;
    [unroll]
    for (uint i = 0; i < 64; ++i)
    {
        VBC3DSetIndex(outBlk, i, bestIdx[i]);
    }
    OutputBlocks[blockIdx] = outBlk;
}
