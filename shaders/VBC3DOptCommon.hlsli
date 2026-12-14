// BC7f-VBC3D Encoder Optimization Common Math & Precomputed Tables (P1-P8)
// Exact double-precision precomputed 1D basis W, Gram G = W^T W, G^-1, and P = W^+
// Zero runtime matrix inversion; bit-exact compatible with existing M8-M12 decoders.

#ifndef RVC_VBC3D_OPT_COMMON_HLSLI
#define RVC_VBC3D_OPT_COMMON_HLSLI

#include "VBC3DExtCommon.hlsli"

// =========================================================================
// Precomputed 1D Basis W (B x G), Gram G = W^T W (G x G), and G^-1 (G x G)
// =========================================================================

// B=4, G=2 (M8) — cond(G) = 1.800
static const float kW_4_2[4][2] = {
    { 1.000000000f, 0.000000000f },
    { 0.666666667f, 0.333333333f },
    { 0.333333333f, 0.666666667f },
    { 0.000000000f, 1.000000000f }
};
static const float kG_4_2[2][2] = {
    { 1.555555556f, 0.444444444f },
    { 0.444444444f, 1.555555556f }
};
static const float kGinv_4_2[2][2] = {
    {  0.700000000f, -0.200000000f },
    { -0.200000000f,  0.700000000f }
};

// B=8, G=2 (M11) — cond(G) = 2.333
static const float kW_8_2[8][2] = {
    { 1.000000000f, 0.000000000f },
    { 0.857142857f, 0.142857143f },
    { 0.714285714f, 0.285714286f },
    { 0.571428571f, 0.428571429f },
    { 0.428571429f, 0.571428571f },
    { 0.285714286f, 0.714285714f },
    { 0.142857143f, 0.857142857f },
    { 0.000000000f, 1.000000000f }
};
static const float kG_8_2[2][2] = {
    { 2.857142857f, 1.142857143f },
    { 1.142857143f, 2.857142857f }
};
static const float kGinv_8_2[2][2] = {
    {  0.416666667f, -0.166666667f },
    { -0.166666667f,  0.416666667f }
};

// B=8, G=3 (M10) — cond(G) = 2.500
static const float kW_8_3[8][3] = {
    { 1.000000000f, 0.000000000f, 0.000000000f },
    { 0.714285714f, 0.285714286f, 0.000000000f },
    { 0.428571429f, 0.571428571f, 0.000000000f },
    { 0.142857143f, 0.857142857f, 0.000000000f },
    { 0.000000000f, 0.857142857f, 0.142857143f },
    { 0.000000000f, 0.571428571f, 0.428571429f },
    { 0.000000000f, 0.285714286f, 0.714285714f },
    { 0.000000000f, 0.000000000f, 1.000000000f }
};
static const float kG_8_3[3][3] = {
    { 1.714285714f, 0.571428571f, 0.000000000f },
    { 0.571428571f, 2.285714286f, 0.571428571f },
    { 0.000000000f, 0.571428571f, 1.714285714f }
};
static const float kGinv_8_3[3][3] = {
    {  0.641666667f, -0.175000000f,  0.058333333f },
    { -0.175000000f,  0.525000000f, -0.175000000f },
    {  0.058333333f, -0.175000000f,  0.641666667f }
};

// B=8, G=4 (M9) — cond(G) = 2.506
static const float kW_8_4[8][4] = {
    { 1.000000000f, 0.000000000f, 0.000000000f, 0.000000000f },
    { 0.571428571f, 0.428571429f, 0.000000000f, 0.000000000f },
    { 0.142857143f, 0.857142857f, 0.000000000f, 0.000000000f },
    { 0.000000000f, 0.714285714f, 0.285714286f, 0.000000000f },
    { 0.000000000f, 0.285714286f, 0.714285714f, 0.000000000f },
    { 0.000000000f, 0.000000000f, 0.857142857f, 0.142857143f },
    { 0.000000000f, 0.000000000f, 0.428571429f, 0.571428571f },
    { 0.000000000f, 0.000000000f, 0.000000000f, 1.000000000f }
};
static const float kG_8_4[4][4] = {
    { 1.346938776f, 0.367346939f, 0.000000000f, 0.000000000f },
    { 0.367346939f, 1.510204082f, 0.408163265f, 0.000000000f },
    { 0.000000000f, 0.408163265f, 1.510204082f, 0.367346939f },
    { 0.000000000f, 0.000000000f, 0.367346939f, 1.346938776f }
};
static const float kGinv_8_4[4][4] = {
    {  0.800000000f, -0.211111111f,  0.061111111f, -0.016666667f },
    { -0.211111111f,  0.774074074f, -0.224074074f,  0.061111111f },
    {  0.061111111f, -0.224074074f,  0.774074074f, -0.211111111f },
    { -0.016666667f,  0.061111111f, -0.211111111f,  0.800000000f }
};

// Exact 1D basis column sums hsum_1[g] = sum_i W[i][g] = (G * 1)[g]
// Used for exact zero-Gram-multiply Projected Weighted PCA:
//   C_proj = sum_k (Y*_k - mu) (H_k - hsum_k * mu)^T
// and exact centered P1 orthogonal residual:
//   E_min = S_c - <Y*_c, H_c>_w
static const float kHsum_4_2[2] = { 2.000000000f, 2.000000000f };
static const float kHsum_8_2[2] = { 4.000000000f, 4.000000000f };
static const float kHsum_8_3[3] = { 2.285714286f, 3.428571429f, 2.285714286f };
static const float kHsum_8_4[4] = { 1.714285714f, 2.285714286f, 2.285714286f, 1.714285714f };

// =========================================================================
// Helper: Quantize float4 to exact RGBA8_UNORM (matches hardware texture)
// =========================================================================
float4 QuantizeRGBA8(float4 v)
{
    return round(saturate(v) * 255.0f) * (1.0f / 255.0f);
}

// =========================================================================
// Fast Kronecker 2x2x2 Gram & G^-1 operators in registers (for M8 & M11!)
// =========================================================================
void ApplySym2x2x2_Float4(inout float4 v[8], float diag, float off)
{
    // Pass X
    [unroll] for (uint i = 0; i < 8u; i += 2u) {
        float4 a = v[i], b = v[i + 1u];
        v[i]      = a * diag + b * off;
        v[i + 1u] = a * off  + b * diag;
    }
    // Pass Y
    [unroll] for (uint z = 0; z < 8u; z += 4u) {
        [unroll] for (uint x = 0; x < 2u; ++x) {
            float4 a = v[z + x], b = v[z + 2u + x];
            v[z + x]      = a * diag + b * off;
            v[z + 2u + x] = a * off  + b * diag;
        }
    }
    // Pass Z
    [unroll] for (uint xy = 0; xy < 4u; ++xy) {
        float4 a = v[xy], b = v[xy + 4u];
        v[xy]      = a * diag + b * off;
        v[xy + 4u] = a * off  + b * diag;
    }
}

void ApplySym2x2x2_Float(inout float v[8], float diag, float off)
{
    [unroll] for (uint i = 0; i < 8u; i += 2u) {
        float a = v[i], b = v[i + 1u];
        v[i]      = a * diag + b * off;
        v[i + 1u] = a * off  + b * diag;
    }
    [unroll] for (uint z = 0; z < 8u; z += 4u) {
        [unroll] for (uint x = 0; x < 2u; ++x) {
            float a = v[z + x], b = v[z + 2u + x];
            v[z + x]      = a * diag + b * off;
            v[z + 2u + x] = a * off  + b * diag;
        }
    }
    [unroll] for (uint xy = 0; xy < 4u; ++xy) {
        float a = v[xy], b = v[xy + 4u];
        v[xy]      = a * diag + b * off;
        v[xy + 4u] = a * off  + b * diag;
    }
}

// =========================================================================
// P1: Analytical Reconstruction Error in 2x2x2 Control Grid Space
// Orthogonal residual form (zero catastrophic cancellation!):
//   E(Y_q) = E_min + <dY, G dY>_w, where dY = Y_q - Y_star
// Also computes exact scalar quantization excess:
//   DeltaE = ||ep1 - ep0||_w^2 * (dc^T G dc)
// =========================================================================
float EvalAnalyticalExcessSSE_2x2x2(
    float4 Ystar[8],
    float4 q0,
    float4 q1,
    uint   cgQ[8],
    float4 wVec,
    float  gDiag,
    float  gOff)
{
    float4 dY[8];
    float4 gdY[8];
    [unroll]
    for (uint i = 0; i < 8u; ++i)
    {
        float4 yq = lerp(q0, q1, (float)cgQ[i] * (1.0f / 255.0f));
        dY[i] = yq - Ystar[i];
        gdY[i] = dY[i];
    }
    ApplySym2x2x2_Float4(gdY, gDiag, gOff);
    float sse = 0.0f;
    [unroll]
    for (uint i = 0; i < 8u; ++i)
    {
        sse += dot(dY[i] * wVec, gdY[i]);
    }
    return max(0.0f, sse);
}

float EvalScalarQuantExcessSSE_2x2x2(
    float  cStar[8],
    uint   cgQ[8],
    float  dirNormSqW,
    float  gDiag,
    float  gOff)
{
    float dc[8];
    float gdc[8];
    [unroll]
    for (uint i = 0; i < 8u; ++i)
    {
        dc[i] = (float)cgQ[i] * (1.0f / 255.0f) - cStar[i];
        gdc[i] = dc[i];
    }
    ApplySym2x2x2_Float(gdc, gDiag, gOff);
    float q = 0.0f;
    [unroll]
    for (uint i = 0; i < 8u; ++i) q += dc[i] * gdc[i];
    return max(0.0f, dirNormSqW * q);
}

// =========================================================================
// Principal Eigenvector of 4x4 Symmetric Covariance (4 power iterations)
// =========================================================================
float4 PrincipalAxis4x4(float4x4 C, float4 fallbackSpanW)
{
    float4 v = C[0];
    float peak = C[0][0];
    [unroll]
    for (uint r = 1u; r < 4u; ++r)
    {
        if (C[r][r] > peak) { v = C[r]; peak = C[r][r]; }
    }
    [unroll]
    for (uint it = 0u; it < 4u; ++it)
    {
        float nrm = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)));
        if (nrm < 1e-10f) break;
        v = mul(C, v / nrm);
    }
    float len2 = dot(v, v);
    if (len2 > 1e-12f)
    {
        v *= rsqrt(len2);
        // Consistent sign convention (avoids random axis flips between frames!)
        float signRef = v.w * 2.0f + v.x + v.y + v.z;
        if (signRef < 0.0f) v = -v;
        return v;
    }
    return normalize(fallbackSpanW + 1e-6f);
}

// =========================================================================
// P2: Projected Weighted PCA on 2x2x2 Control Points (C = Yc^T G Yc)
// =========================================================================
float4 ProjectedWeightedPCA_2x2x2(
    float4 Y[8],
    float4 mean,
    float4 sqrtW,
    float  gDiag,
    float  gOff,
    float4 fallbackSpanW)
{
    float4 Yc[8];
    float4 GYc[8];
    [unroll]
    for (uint i = 0; i < 8u; ++i)
    {
        Yc[i] = (Y[i] - mean) * sqrtW;
        GYc[i] = Yc[i];
    }
    ApplySym2x2x2_Float4(GYc, gDiag, gOff);

    float4x4 C = (float4x4)0;
    [unroll]
    for (uint i = 0; i < 8u; ++i)
    {
        C[0] += Yc[i].x * GYc[i];
        C[1] += Yc[i].y * GYc[i];
        C[2] += Yc[i].z * GYc[i];
        C[3] += Yc[i].w * GYc[i];
    }
    return PrincipalAxis4x4(C, fallbackSpanW);
}

// =========================================================================
// P2: Zero-Gram-Multiply Projected Weighted PCA on 2x2x2 Control Points
// Uses exact identity G * Y* = H, so C = sum_k (Y*_k - mu) (H_k - hsum_k * mu)^T
// =========================================================================
float4 ProjectedWeightedPCA_FromHY_2x2x2(
    float4 Ystar[8],
    float4 H[8],
    float4 mean,
    float4 sqrtW,
    float  hsumNode, // kHsum^3 (8.0 for B=4/G=2, 64.0 for B=8/G=2)
    float4 fallbackSpanW)
{
    float4x4 C = (float4x4)0;
    [unroll]
    for (uint i = 0; i < 8u; ++i)
    {
        float4 yc = (Ystar[i] - mean) * sqrtW;
        float4 hc = (H[i] - hsumNode * mean) * sqrtW;
        C[0] += yc.x * hc;
        C[1] += yc.y * hc;
        C[2] += yc.z * hc;
        C[3] += yc.w * hc;
    }
    return PrincipalAxis4x4(C, fallbackSpanW);
}

// Unweighted control-point PCA (C = Yc^T Yc) for A/B comparison vs Weighted PCA (Spec Section 5)
float4 UnweightedControlPointPCA_2x2x2(
    float4 Ystar[8],
    float4 mean,
    float4 sqrtW,
    float4 fallbackSpanW)
{
    float4x4 C = (float4x4)0;
    [unroll]
    for (uint i = 0; i < 8u; ++i)
    {
        float4 yc = (Ystar[i] - mean) * sqrtW;
        C[0] += yc.x * yc;
        C[1] += yc.y * yc;
        C[2] += yc.z * yc;
        C[3] += yc.w * yc;
    }
    return PrincipalAxis4x4(C, fallbackSpanW);
}

// =========================================================================
// P5: Exact O(K) Analytical Least-Squares Endpoint Refit in 2x2x2 Space
// Solves min_{e0,e1} ||X - W((1-c)e0 + c*e1)||_w^2 using only G and H!
// Strictly guarded by P1 analytical SSE so quality NEVER degrades.
// =========================================================================
void TryAnalyticalRefit_2x2x2(
    float4 Ystar[8],
    float4 H[8],
    float4 wVec,
    float  gDiag,
    float  gOff,
    inout uint ep0P,
    inout uint ep1P,
    inout uint cgQ[8],
    inout float curExcessSSE)
{
    float a[8], b[8], ga[8], gb[8];
    [unroll]
    for (uint i = 0; i < 8u; ++i)
    {
        float ci = (float)cgQ[i] * (1.0f / 255.0f);
        a[i] = 1.0f - ci;
        b[i] = ci;
        ga[i] = a[i];
        gb[i] = b[i];
    }
    ApplySym2x2x2_Float(ga, gDiag, gOff);
    ApplySym2x2x2_Float(gb, gDiag, gOff);

    float A00 = 0.0f, A01 = 0.0f, A11 = 0.0f;
    float4 r0 = 0.0f, r1 = 0.0f;
    [unroll]
    for (uint i = 0; i < 8u; ++i)
    {
        A00 += a[i] * ga[i];
        A01 += a[i] * gb[i];
        A11 += b[i] * gb[i];
        r0 += a[i] * H[i];
        r1 += b[i] * H[i];
    }
    float det = A00 * A11 - A01 * A01;
    if (det < 1e-6f) return;

    float invDet = 1.0f / det;
    float4 newEp0 = saturate((A11 * r0 - A01 * r1) * invDet);
    float4 newEp1 = saturate((A00 * r1 - A01 * r0) * invDet);
    uint candEp0P = PackRGBA8(newEp0);
    uint candEp1P = PackRGBA8(newEp1);
    float4 q0 = UnpackRGBA8(candEp0P);
    float4 q1 = UnpackRGBA8(candEp1P);

    // Re-project control indices onto refined endpoints
    float4 dir = q1 - q0;
    float4 dirW = dir * wVec;
    float dir2 = dot(dir, dirW);
    uint candCgQ[8];
    if (dir2 > 1e-8f)
    {
        float invDir2 = 1.0f / dir2;
        [unroll]
        for (uint i = 0; i < 8u; ++i)
        {
            float ci = saturate(dot(Ystar[i] - q0, dirW) * invDir2);
            candCgQ[i] = (uint)round(ci * 255.0f);
        }
    }
    else
    {
        [unroll]
        for (uint i = 0; i < 8u; ++i) candCgQ[i] = cgQ[i];
    }

    float candSSE = EvalAnalyticalExcessSSE_2x2x2(Ystar, q0, q1, candCgQ, wVec, gDiag, gOff);
    if (candSSE < curExcessSSE)
    {
        ep0P = candEp0P;
        ep1P = candEp1P;
        [unroll]
        for (uint i = 0; i < 8u; ++i) cgQ[i] = candCgQ[i];
        curExcessSSE = candSSE;
    }
}

// =========================================================================
// P4: Density-Guided Endpoint Estimation (Linear Regression on Density D)
//   a_c = Cov(X_c, D) / Var(D), b_c = mean(X_c) - a_c * mean(D)
// Returns true if Var(D) is large enough; otherwise caller falls back to PCA.
// =========================================================================
bool ComputeDensityGuidedEndpoints(
    float4 mean,
    float4 covWithD, // (Cov(R,D), Cov(G,D), Cov(B,D), Var(D))
    float  dMin,
    float  dMax,
    out float4 outEp0,
    out float4 outEp1)
{
    float varD = covWithD.w;
    if (varD < 1e-7f || (dMax - dMin) < 1e-4f)
    {
        outEp0 = mean;
        outEp1 = mean;
        return false;
    }
    float4 slope = float4(covWithD.xyz / varD, 1.0f);
    float4 intercept = mean - slope * mean.w;
    outEp0 = saturate(intercept + slope * dMin);
    outEp1 = saturate(intercept + slope * dMax);
    return true;
}

#endif // RVC_VBC3D_OPT_COMMON_HLSLI
