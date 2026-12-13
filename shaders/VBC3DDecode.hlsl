// VBC3D Software Decoder Compute Shader (Spec Section 5.4)
// Decodes 4x4x4 VBC3D blocks into RGBA8 Texture3D, safely handling partial boundary blocks.

#include "VBC3DCommon.hlsli"

StructuredBuffer<VBC3DBlock> InputBlocks : register(t0);
RWTexture3D<float4> DecodedVolume : register(u0);

cbuffer VBC3DDecodeParams : register(b0)
{
    uint3 VolumeResolution;
    uint  BlocksX;
    uint  BlocksY;
    uint  BlocksZ;
    uint2 Pad0;
};

[numthreads(4, 4, 4)]
void DecodeVBC3DCS(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= BlocksX || id.y >= BlocksY || id.z >= BlocksZ)
        return;

    uint blockIdx = (id.z * BlocksY + id.y) * BlocksX + id.x;
    VBC3DBlock blk = InputBlocks[blockIdx];
    float4 ep0 = UnpackRGBA8(blk.Endpoint0);
    float4 ep1 = UnpackRGBA8(blk.Endpoint1);

    uint3 baseCoord = id * 4u;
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
                uint idx = VBC3DGetIndex(blk, li);
                DecodedVolume[uint3(vx, vy, vz)] = lerp(ep0, ep1, (float)idx / 7.0);
            }
        }
    }
}
