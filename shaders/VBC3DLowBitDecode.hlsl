// M6 (4^3 / 2-bit Index, 24B) & M7 (4^3 / 1-bit Index, 16B) Software Decoder CS

#include "VBC3DExtCommon.hlsli"

ByteAddressBuffer InputBlocks : register(t0);
RWTexture3D<float4> DecodedVolume : register(u0);

cbuffer LowBitDecodeParams : register(b0)
{
    uint3 VolumeResolution;
    uint  BlocksX;
    uint  BlocksY;
    uint  BlocksZ;
    uint  IndexBits; // 2 (M6) or 1 (M7)
    uint  Pad0;
};

[numthreads(4, 4, 4)]
void DecodeLowBitVBC3DCS(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= BlocksX || id.y >= BlocksY || id.z >= BlocksZ)
        return;

    uint blockIdx = (id.z * BlocksY + id.y) * BlocksX + id.x;
    uint3 baseCoord = id * 4u;

    if (IndexBits == 2u)
    {
        uint off = blockIdx * 24u;
        uint4 h0 = InputBlocks.Load4(off);
        uint2 h1 = InputBlocks.Load2(off + 16u);
        float4 ep0 = UnpackRGBA8(h0.x);
        float4 ep1 = UnpackRGBA8(h0.y);
        uint4 words = uint4(h0.z, h0.w, h1.x, h1.y);

        [unroll]
        for (uint z = 0; z < 4; ++z)
        {
            uint vz = baseCoord.z + z;
            if (vz >= VolumeResolution.z) continue;
            [unroll]
            for (uint y = 0; y < 4; ++y)
            {
                uint vy = baseCoord.y + y;
                if (vy >= VolumeResolution.y) continue;
                [unroll]
                for (uint x = 0; x < 4; ++x)
                {
                    uint vx = baseCoord.x + x;
                    if (vx >= VolumeResolution.x) continue;
                    uint li = (z << 4) | (y << 2) | x;
                    uint idx = Get2BitIndexFromWords(words, li);
                    DecodedVolume[uint3(vx, vy, vz)] = lerp(ep0, ep1, (float)idx * (1.0 / 3.0));
                }
            }
        }
    }
    else
    {
        uint off = blockIdx * 16u;
        uint4 blk = InputBlocks.Load4(off);
        float4 ep0 = UnpackRGBA8(blk.x);
        float4 ep1 = UnpackRGBA8(blk.y);
        uint2 words = blk.zw;

        [unroll]
        for (uint z = 0; z < 4; ++z)
        {
            uint vz = baseCoord.z + z;
            if (vz >= VolumeResolution.z) continue;
            [unroll]
            for (uint y = 0; y < 4; ++y)
            {
                uint vy = baseCoord.y + y;
                if (vy >= VolumeResolution.y) continue;
                [unroll]
                for (uint x = 0; x < 4; ++x)
                {
                    uint vx = baseCoord.x + x;
                    if (vx >= VolumeResolution.x) continue;
                    uint li = (z << 4) | (y << 2) | x;
                    uint idx = Get1BitIndexFromWords(words, li);
                    DecodedVolume[uint3(vx, vy, vz)] = lerp(ep0, ep1, (float)idx);
                }
            }
        }
    }
}
