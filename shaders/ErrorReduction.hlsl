// Final Reduction Compute Shader for Extended Quality Metrics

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

StructuredBuffer<ErrorAccum> InputPartials : register(t0);
RWStructuredBuffer<ErrorAccum> OutputFinal : register(u0);

cbuffer ReduceParams : register(b0)
{
    uint ElementCount;
    uint3 Pad0;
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

[numthreads(256, 1, 1)]
void ReduceErrorCS(uint gi : SV_GroupIndex)
{
    float sAbs = 0.0, sSq = 0.0, sAlphaSq = 0.0, mErr = 0.0;
    float sTemp = 0.0, mTemp = 0.0, cnt = 0.0, neSq = 0.0, neCnt = 0.0;

    [loop]
    for (uint i = gi; i < ElementCount; i += 256u)
    {
        ErrorAccum a = InputPartials[i];
        sAbs     += a.SumAbs;
        sSq      += a.SumSq;
        sAlphaSq += a.SumAlphaSq;
        mErr      = max(mErr, a.MaxErr);
        sTemp    += a.SumTempAbs;
        mTemp     = max(mTemp, a.MaxTempErr);
        cnt      += a.Count;
        neSq     += a.NonEmptySumSq;
        neCnt    += a.NonEmptyCount;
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
        ErrorAccum res = (ErrorAccum)0;
        res.SumAbs        = gs_sumAbs[0];
        res.SumSq         = gs_sumSq[0];
        res.SumAlphaSq    = gs_sumAlphaSq[0];
        res.MaxErr        = gs_maxErr[0];
        res.SumTempAbs    = gs_sumTempAbs[0];
        res.MaxTempErr    = gs_maxTempErr[0];
        res.Count         = gs_count[0];
        res.NonEmptySumSq = gs_neSumSq[0];
        res.NonEmptyCount = gs_neCount[0];
        OutputFinal[0] = res;
    }
}
