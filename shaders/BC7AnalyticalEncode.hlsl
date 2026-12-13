// Analytical BC7 Volume Slice Encoder Compute Shader
// Adapted from BC7AnalyticalEncoder (MIT License, Copyright (c) 2026 masafumi)
// and Basis Universal bc7f (Apache-2.0 License, Copyright 2016-2026 Binomial LLC).
// Extended to 3D volume slices with clamped partial-block boundary handling
// and RWByteAddressBuffer output per RealtimeVolumeCompression_Spec.

#include "BC7Tables.hlsli"

Texture3D<float4> SourceVolume : register(t0);
RWByteAddressBuffer OutputBlocks : register(u0);

cbuffer BC7EncodeParams : register(b0)
{
    uint3 VolumeResolution;
    uint  BlocksX;
    uint  BlocksY;
    uint  UsePartial;     // 0 = pure K=1 analytical, 1 = evaluate top-2 modes and pick lower SSE
    uint  TestPatterns;   // 1 = force all 8 modes / partitions / rotations for decoder validation
    uint  Pad0;
};

#ifdef OPT
static const uint g_partial = 0u;
#else
#define g_partial UsePartial
#endif

static float4 g_px[16];

float max4(float4 x) { return max(max(x.x, x.y), max(x.z, x.w)); }
float sum4(float4 x) { return dot(x, 1.0.xxxx); }

float4 rotateChannel(float4 x, uint r)
{
    if (r == 1u) return x.wyzx;
    if (r == 2u) return x.xwzy;
    if (r == 3u) return x.xywz;
    return x;
}

struct Stats
{
    float4 mean, lo, hi, axis, var;
    float4 corr;
    float  residual, n;
};

// Unnormalized covariance with high-energy row initialization and 2 power steps
Stats moments(uint n, uint p, uint s, uint rot, bool dual)
{
    Stats a = (Stats)0;
    a.lo = 255.0;
    float4x4 C = (float4x4)0;

    [unroll]
    for (uint i = 0; i < 16; ++i)
    {
        float4 x = rotateChannel(g_px[i], rot);
        if (BC7SubsetAt(n, p, i) == s)
        {
            a.n += 1.0;
            a.mean += x;
            a.lo = min(a.lo, x);
            a.hi = max(a.hi, x);
            [unroll]
            for (uint k = 0; k < 4; ++k)
                C[k] += x[k] * x;
        }
    }

    a.mean /= max(1.0, a.n);
    [unroll]
    for (uint k = 0; k < 4; ++k)
    {
        C[k] -= a.mean[k] * a.mean * a.n;
        a.var[k] = max(C[k][k], 0.0);
    }

    float4 scale = rsqrt(max(1.0, a.var));
    [unroll]
    for (uint k = 0; k < 4; ++k)
        a.corr[k] = sum4(abs(C[k] * scale[k] * scale)) - min(1.0, a.var[k]);

    if (dual)
    {
        C[3] = 0.0;
        C[0].w = C[1].w = C[2].w = 0.0;
        a.var.w = 0.0;
    }

    float4 v = C[0];
    float peak = a.var.x;
    [unroll]
    for (uint k = 1; k < 4; ++k)
    {
        if (a.var[k] > peak)
        {
            v = C[k];
            peak = a.var[k];
        }
    }
    [unroll]
    for (uint j = 0; j < 2; ++j)
    {
        v = mul(C, v / max(max4(abs(v)), 1.0));
    }

    a.axis = dot(v, v) > 1e-10 ? normalize(v) : float4(1.0, 0.0, 0.0, 0.0);
    a.residual = max(0.0, sum4(a.var) - dot(a.axis, mul(C, a.axis)));
    return a;
}

// Analytical expected quantization SSE: endpoint noise + selector noise
float quant(float levels, float N, float channels, float span2, float discount)
{
    float blend = (2.0 * N - 1.0) / (3.0 * (N - 1.0));
    float ep = 255.0 / (levels - 1.0);
    return ((levels == 256.0 ? 0.0 : ep * ep * blend * channels * discount) + span2 / ((N - 1.0) * (N - 1.0))) / 12.0;
}

float predict(Stats a, uint m, uint sel)
{
    float4 span = a.hi - a.lo;
    bool dp = (m == 4u || m == 5u);
    bool alpha = (m == 6u || m == 7u) && (a.lo.a < 255.0);
    float q = quant(
        (float)(1u << bc7_rgbbits[m]),
        (float)(1u << (bc7_ibits[m] + sel)),
        alpha ? 4.0 : 3.0,
        dot(span.rgb, span.rgb) + (alpha ? span.a * span.a : 0.0),
        m == 1u ? 0.85 : (m == 0u || m == 3u || m == 7u ? 0.95 : 1.0));
    if (dp)
    {
        q += quant((float)(1u << bc7_abits[m]), (m == 4u && sel == 0u) ? 8.0 : 4.0, 1.0, span.a * span.a, 1.0);
    }
    return a.residual + a.n * q;
}

struct Choice
{
    uint  mode, part, rot, sel;
    float err;
};

void offer(inout Choice best, inout Choice next, uint m, uint p, uint rot, uint sel, float e)
{
    Choice c = { m, p, rot, sel, e };
    if (e < best.err)
    {
        next = best;
        best = c;
    }
    else if (e < next.err)
    {
        next = c;
    }
}

uint3 partitions(Stats a, bool three)
{
    uint pos = 0, l = 0, h = 0;
    float threshold = 0.42 * sqrt(max(0.0, (sum4(a.var) - a.residual) / 16.0));
    [unroll]
    for (uint i = 0; i < 16; ++i)
    {
        float t = dot(g_px[i] - a.mean, a.axis);
        pos |= (uint)(t > 0.0) << i;
        l   |= (uint)(t < -threshold) << (i * 2u);
        h   |= (uint)(t > threshold) << (i * 2u);
    }
    uint mid = 0x55555555u ^ (l | h);
    uint3 best = 0xffffffffu;
    [loop]
    for (uint p = 0; p < 64; ++p)
    {
        uint d = countbits(candidateSectionBit[p] ^ pos);
        best.x = min(best.x, min(d, 16u - d) * 256u + p);
        if (three)
        {
            uint bits = candidateSectionBit2[p];
            uint y = bits & 0x55555555u;
            uint z = (bits >> 1) & 0x55555555u;
            uint x = 0x55555555u ^ (y | z);
            uint correct = max(
                max(countbits((x & l) | (y & mid) | (z & h)), countbits((x & l) | (z & mid) | (y & h))),
                max(
                    max(countbits((y & l) | (x & mid) | (z & h)), countbits((y & l) | (z & mid) | (x & h))),
                    max(countbits((z & l) | (x & mid) | (y & h)), countbits((z & l) | (y & mid) | (x & h)))));
            best.z = min(best.z, (16u - correct) * 256u + p);
            if (p < 16u) best.y = best.z;
        }
    }
    return best & 63u;
}

void selectModes(out Choice best, out Choice next)
{
    Stats a = moments(1, 0, 0, 0, false);
    bool alpha = (a.lo.a < 255.0);
    best = next = (Choice)0;
    best.err = next.err = 1e30;

    offer(best, next, 6u, 0u, 0u, 0u, predict(a, 6u, 0u));

    float energy = max4(a.var);
    if (energy < (alpha ? 32.0 : 320.0))
        return;

    bool three = !alpha && (energy >= 8000.0);
    if (energy >= 1600.0 && a.residual > max(16.0, 0.004 * sum4(a.var)))
    {
        uint3 pats = partitions(a, three);
        float2 score = 0.0;
        [loop]
        for (uint s = 0; s < 2; ++s)
        {
            Stats b = moments(2, pats.x, s, 0, false);
            score += float2(predict(b, alpha ? 7u : 1u, 0u), predict(b, 3u, 0u));
        }
        offer(best, next, alpha ? 7u : 1u, pats.x, 0u, 0u, score.x);
        if (!alpha) offer(best, next, 3u, pats.x, 0u, 0u, score.y);

        if (three)
        {
            float2 e = 0.0;
            [loop]
            for (uint s = 0; s < 3; ++s)
            {
                Stats b = moments(3, pats.y, s, 0, false);
                e.x += predict(b, 0u, 0u);
                if (pats.z != pats.y) b = moments(3, pats.z, s, 0, false);
                e.y += predict(b, 2u, 0u);
            }
            offer(best, next, 0u, pats.y, 0u, 0u, e.x);
            offer(best, next, 2u, pats.z, 0u, 0u, e.y);
        }
    }

    // Separate least correlated varying component using modes 4/5
    float weak = 100.0;
    uint r = 0;
    [unroll]
    for (uint k = 0; k < 4; ++k)
    {
        if (a.var[k] >= 16.0 && a.corr[k] < weak)
        {
            weak = a.corr[k];
            r = (k + 1u) % 4u;
        }
    }
    if (weak < (alpha ? 2.985 : 1.7))
    {
        Stats b = moments(1, 0, 0, r, true);
        offer(best, next, 4u, 0u, r, 0u, predict(b, 4u, 0u));
        offer(best, next, 4u, 0u, r, 1u, predict(b, 4u, 1u));
        offer(best, next, 5u, 0u, r, 0u, predict(b, 5u, 0u));
    }
}

void putBits(inout uint4 data, inout uint offset, uint value, uint bits)
{
    if (bits == 0u) return;
    uint w = offset >> 5;
    uint sh = offset & 31u;
    value &= (1u << bits) - 1u;
    data[w] |= value << sh;
    if (sh + bits > 32u)
        data[(w + 1u) & 3u] |= value >> (32u - sh);
    offset += bits;
}

uint4 expandColor(uint4 q, uint4 bits)
{
    uint4 hi = q << (8u - bits);
    return hi | (hi >> bits);
}

uint4 roundedEndpoint(float4 ep, uint4 bits, uint pb, uint parity)
{
    float4 v = saturate(ep / 255.0) * float4((1u << bits) - 1u);
    return (uint4)clamp(floor((v - (float)parity) / (float)(1u + pb) + 0.5), 0.0, float4((1u << (bits - pb)) - 1u));
}

uint quantSelector(float t, uint bits)
{
    return (uint)(saturate(t) * (float)((1u << bits) - 1u) + 0.5);
}

float4 maskColor(bool dual, bool noA)
{
    return float4(1.0, 1.0, 1.0, (dual || noA) ? 0.0 : 1.0);
}

uint4 encodeBlock(Choice c, out float sse)
{
    uint m = c.mode;
    uint n = bc7_nsub[m];
    uint p = c.part;
    uint rb = bc7_rgbbits[m];
    uint ab = bc7_abits[m];
    uint pb = bc7_hasp[m];
    uint ib = bc7_ibits[m];
    uint jb = (m == 4u) ? 3u : 2u;
    uint cb = c.sel ? jb : ib;
    uint db = c.sel ? ib : jb;
    bool dp = (m == 4u || m == 5u);

    uint4 bits = uint4(rb, rb, rb, ab ? ab : rb) + pb;
    float4 mask = maskColor(dp, ab == 0u);
    uint4 endpoints[6];
    uint parity[6];
    uint idx[16];
    uint idxA[16];
    sse = 0.0;

    [loop]
    for (uint s = 0; s < n; ++s)
    {
        Stats a = moments(n, p, s, c.rot, dp);
        float4 axis = a.axis * mask;
        float low = 1e10, high = -1e10;
        [unroll]
        for (uint i = 0; i < 16; ++i)
        {
            if (BC7SubsetAt(n, p, i) == s)
            {
                float t = dot(rotateChannel(g_px[i], c.rot) - a.mean, axis);
                low = min(low, t);
                high = max(high, t);
            }
        }
        float4 left = a.mean + low * axis;
        float4 right = a.mean + high * axis;

        // One least-squares refinement with fixed selectors
        float sum = 0.0, sum2 = 0.0;
        float4 sumX = 0.0;
        [unroll]
        for (uint i = 0; i < 16; ++i)
        {
            if (BC7SubsetAt(n, p, i) == s)
            {
                float4 x = rotateChannel(g_px[i], c.rot);
                float t = (dot(x - a.mean, axis) - low) / max(high - low, 1e-5);
                float w = (float)BC7Weight(quantSelector(t, cb), cb) / 64.0;
                sum += w;
                sum2 += w * w;
                sumX += x * w;
            }
        }
        float det = sum2 - sum * sum / max(a.n, 1.0);
        if (det > 1e-5)
        {
            float4 slope = (sumX - a.mean * sum) / det;
            left = a.mean - slope * (sum / max(a.n, 1.0));
            right = left + slope;
        }
        if (dp)
        {
            left.w = a.lo.w;
            right.w = a.hi.w;
        }

        uint4 q0 = 0, q1 = 0;
        uint p0 = 0, p1 = 0;
        float bestErr = 1e30;
        uint pIters = pb ? (m == 1u ? 2u : 4u) : 1u;
        [loop]
        for (uint k = 0; k < pIters; ++k)
        {
            uint u = k & 1u;
            uint v = (m == 1u) ? u : (k >> 1);
            if (m == 6u && a.lo.w == 255.0 && k != 3u) continue;
            uint4 l = roundedEndpoint(left, bits, pb, u);
            uint4 h = roundedEndpoint(right, bits, pb, v);
            float4 dl = (float4)expandColor((l << pb) | u, bits) - left;
            float4 dh = (float4)expandColor((h << pb) | v, bits) - right;
            float e = dot(dl * dl + dh * dh, float4(1.0, 1.0, 1.0, ab ? 1.0 : 0.0));
            if (e < bestErr)
            {
                bestErr = e;
                q0 = l;
                q1 = h;
                p0 = u;
                p1 = v;
            }
        }

        float4 lo = (float4)expandColor((q0 << pb) | p0, bits);
        float4 hi = (float4)expandColor((q1 << pb) | p1, bits);
        if (ab == 0u) lo.w = hi.w = 255.0;

        float4 dir = (hi - lo) * mask;
        float4 proj = dir / max(1.0, dot(dir, dir));
        uint fix = BC7Anchor(n, p, s);
        float4 f = rotateChannel(g_px[fix], c.rot) - lo;
        bool flip = dot(f, proj) >= 0.5;
        bool flipA = dp && (f.w >= 0.5 * max(1.0, hi.w - lo.w));

        endpoints[s * 2u]      = flip ? q1 : q0;
        endpoints[s * 2u + 1u] = flip ? q0 : q1;
        parity[s * 2u]         = flip ? p1 : p0;
        parity[s * 2u + 1u]    = flip ? p0 : p1;
        if (dp)
        {
            endpoints[s * 2u].a      = flipA ? q1.a : q0.a;
            endpoints[s * 2u + 1u].a = flipA ? q0.a : q1.a;
        }

        [unroll]
        for (uint i = 0; i < 16; ++i)
        {
            if (BC7SubsetAt(n, p, i) == s)
            {
                float4 x = rotateChannel(g_px[i], c.rot);
                uint ci = quantSelector(dot(x - lo, proj), cb);
                uint ai = dp ? quantSelector((x.w - lo.w) / max(1.0, hi.w - lo.w), db) : 0u;
                if (g_partial != 0u)
                {
                    float4 w = (float)BC7Weight(ci, cb);
                    if (dp) w.w = (float)BC7Weight(ai, db);
                    float4 delta = floor((lo * (64.0 - w) + hi * w + 32.0) / 64.0) - x;
                    sse += dot(delta, delta);
                }
                if (flip)  ci = (1u << cb) - 1u - ci;
                if (flipA) ai = (1u << db) - 1u - ai;
                idx[i]  = c.sel ? ai : ci;
                idxA[i] = c.sel ? ci : ai;
            }
        }
    }

    uint4 block = uint4(1u << m, 0u, 0u, 0u);
    uint cursor = m + 1u;
    putBits(block, cursor, p, bc7_pwidth[m]);
    if (dp) putBits(block, cursor, c.rot, 2u);
    if (m == 4u) putBits(block, cursor, c.sel, 1u);

    [loop]
    for (uint k = 0; k < (ab ? 4u : 3u); ++k)
    {
        [loop]
        for (uint j = 0; j < n * 2u; ++j)
            putBits(block, cursor, endpoints[j][k], (k == 3u) ? ab : rb);
    }

    if (pb != 0u)
    {
        [loop]
        for (uint j = 0; j < n * 2u; j += (m == 1u ? 2u : 1u))
            putBits(block, cursor, parity[j], 1u);
    }

    [unroll]
    for (uint i = 0; i < 16; ++i)
        putBits(block, cursor, idx[i], ib - (uint)(BC7Anchor(n, p, BC7SubsetAt(n, p, i)) == i));

    if (dp)
    {
        [unroll]
        for (uint i = 0; i < 16; ++i)
            putBits(block, cursor, idxA[i], jb - (uint)(i == 0u));
    }

    return block;
}

[numthreads(8, 8, 1)]
void EncodeVolumeSliceCS(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= BlocksX || id.y >= BlocksY || id.z >= VolumeResolution.z)
        return;

    uint sliceStride = BlocksX * BlocksY;
    uint blockIndex = id.z * sliceStride + id.y * BlocksX + id.x;

    uint2 baseXY = id.xy * 4u;
    uint2 maxXY = VolumeResolution.xy - 1u;
    [unroll]
    for (uint i = 0; i < 16; ++i)
    {
        uint2 coord = min(baseXY + uint2(i & 3u, i >> 2), maxXY);
        g_px[i] = round(SourceVolume.Load(int4(coord, id.z, 0)) * 255.0);
    }

    Choice a, b;
    if (TestPatterns != 0u)
    {
        uint m = (blockIndex / 64u) % 8u;
        a.mode = m;
        a.part = (blockIndex % 64u) & ((1u << bc7_pwidth[m]) - 1u);
        a.rot  = (m == 4u || m == 5u) ? (blockIndex % 4u) : 0u;
        a.sel  = (m == 4u) ? ((blockIndex / 4u) % 2u) : 0u;
        a.err  = 0.0;
        b = a;
    }
    else
    {
        selectModes(a, b);
    }

    float e;
    uint4 block = encodeBlock(a, e);
    if (g_partial != 0u && b.err < 1e29)
    {
        float other;
        uint4 trial = encodeBlock(b, other);
        if (other < e)
        {
            block = trial;
        }
    }

    OutputBlocks.Store4(blockIndex * 16u, block);
}
