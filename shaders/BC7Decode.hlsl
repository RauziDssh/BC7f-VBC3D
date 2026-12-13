// Full 8-mode BC7 Software Decoder Compute Shader (Spec Section 5.3)
// Decodes 4x4x1 BC7 blocks into RGBA8 Texture3D, safely clamping partial edge blocks.

#include "BC7Tables.hlsli"

ByteAddressBuffer CompressedBlocks : register(t0);
RWTexture3D<float4> DecodedVolume : register(u0);

cbuffer BC7DecodeParams : register(b0)
{
    uint3 VolumeResolution;
    uint  BlocksX;
    uint  BlocksY;
    uint3 Pad0;
};

uint GetBits(uint4 data, inout uint cursor, uint nbits)
{
    if (nbits == 0u) return 0u;
    uint w = cursor >> 5;
    uint sh = cursor & 31u;
    uint val = data[w] >> sh;
    if (sh + nbits > 32u)
    {
        val |= data[(w + 1u) & 3u] << (32u - sh);
    }
    cursor += nbits;
    return val & ((1u << nbits) - 1u);
}

uint InterpolateBC7(uint a, uint b, uint idx, uint bits)
{
    uint w = BC7Weight(idx, bits);
    return ((64u - w) * a + w * b + 32u) >> 6;
}

[numthreads(8, 8, 1)]
void DecodeBC7VolumeCS(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= BlocksX || id.y >= BlocksY || id.z >= VolumeResolution.z)
        return;

    uint blockIndex = (id.z * BlocksY + id.y) * BlocksX + id.x;
    uint4 block = CompressedBlocks.Load4(blockIndex * 16u);

    // Find lowest set bit in low byte (mode 0..7)
    uint modeByte = block.x & 0xFFu;
    uint2 baseXY = id.xy * 4u;

    if (modeByte == 0u)
    {
        // Reserved/invalid BC7 mode -> decode to zero per DXGI spec
        [unroll]
        for (uint i = 0; i < 16; ++i)
        {
            uint2 coord = baseXY + uint2(i & 3u, i >> 2);
            if (coord.x < VolumeResolution.x && coord.y < VolumeResolution.y)
            {
                DecodedVolume[uint3(coord, id.z)] = float4(0.0, 0.0, 0.0, 0.0);
            }
        }
        return;
    }

    uint mode = firstbitlow(modeByte);
    uint cursor = mode + 1u;
    uint sets = bc7_nsub[mode];
    uint part = GetBits(block, cursor, bc7_pwidth[mode]);
    bool dp = (mode == 4u || mode == 5u);
    uint rot = dp ? GetBits(block, cursor, 2u) : 0u;
    uint sel = (mode == 4u) ? GetBits(block, cursor, 1u) : 0u;

    uint4 ep[6];
    [unroll]
    for (uint j = 0; j < 6; ++j) ep[j] = 0u;

    // Endpoints stored channel-by-channel: R0..R(2n-1), G..., B..., [A...]
    uint rb = bc7_rgbbits[mode];
    uint ab = bc7_abits[mode];
    [loop]
    for (uint k = 0; k < 4; ++k)
    {
        uint b = (k == 3u) ? ab : rb;
        if (b == 0u) continue;
        [loop]
        for (uint j = 0; j < sets * 2u; ++j)
        {
            ep[j][k] = GetBits(block, cursor, b);
        }
    }

    // P-bits & bit replication to 8-bit
    uint pb = bc7_hasp[mode];
    uint par = 0u;
    [loop]
    for (uint j = 0; j < sets * 2u; ++j)
    {
        if (pb != 0u && (mode != 1u || (j & 1u) == 0u))
        {
            par = GetBits(block, cursor, 1u);
        }
        [unroll]
        for (uint k = 0; k < 4; ++k)
        {
            uint bits = (k == 3u) ? ab : rb;
            if (bits == 0u)
            {
                ep[j][k] = 255u;
            }
            else
            {
                uint x = (ep[j][k] << pb) | par;
                bits += pb;
                x <<= (8u - bits);
                ep[j][k] = x | (x >> bits);
            }
        }
    }

    // Indices
    uint sub[16];
    uint ix[16];
    uint aux[16];
    uint ib = bc7_ibits[mode];
    uint jb = (mode == 4u) ? 3u : 2u;

    [unroll]
    for (uint i = 0; i < 16; ++i)
    {
        sub[i] = BC7SubsetAt(sets, part, i);
        uint isAnchor = (BC7Anchor(sets, part, sub[i]) == i) ? 1u : 0u;
        ix[i] = GetBits(block, cursor, ib - isAnchor);
        aux[i] = 0u;
    }

    if (dp)
    {
        [unroll]
        for (uint i = 0; i < 16; ++i)
        {
            uint isAnchor = (i == 0u) ? 1u : 0u;
            aux[i] = GetBits(block, cursor, jb - isAnchor);
        }
    }

    // Reconstruct 4x4 pixels
    [unroll]
    for (uint i = 0; i < 16; ++i)
    {
        uint2 coord = baseXY + uint2(i & 3u, i >> 2);
        if (coord.x < VolumeResolution.x && coord.y < VolumeResolution.y)
        {
            uint s = sub[i] * 2u;
            uint4 c;
            [unroll]
            for (uint k = 0; k < 4; ++k)
            {
                bool useSecond = dp && ((k == 3u) != (sel != 0u));
                uint idxVal = useSecond ? aux[i] : ix[i];
                uint idxBits = useSecond ? jb : ib;
                c[k] = InterpolateBC7(ep[s][k], ep[s + 1u][k], idxVal, idxBits);
            }

            // Undo channel rotation
            if (rot == 1u) { uint tmp = c.x; c.x = c.w; c.w = tmp; }
            else if (rot == 2u) { uint tmp = c.y; c.y = c.w; c.w = tmp; }
            else if (rot == 3u) { uint tmp = c.z; c.z = c.w; c.w = tmp; }

            DecodedVolume[uint3(coord, id.z)] = float4(c) / 255.0;
        }
    }
}
