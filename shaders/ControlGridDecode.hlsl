// VBC3D Control Grid Software Decoder Compute Shader (Spec Section 6.5)
// Decodes M8 (4^3/2^3), M9 (8^3/4^3), M10 (8^3/3^3 tight/aligned), M11 (8^3/2^3) into RGBA8 Texture3D.

#include "VBC3DExtCommon.hlsli"

ByteAddressBuffer InputBlocks : register(t0);
RWTexture3D<float4> DecodedVolume : register(u0);

cbuffer ControlGridDecodeParams : register(b0)
{
    uint3 VolumeResolution;
    uint  BlocksX;
    uint  BlocksY;
    uint  BlocksZ;
    uint  BlockSize;        // 4 or 8
    uint  GridSize;         // 2, 3, or 4
    uint  BlockStrideBytes; // 16, 35, 36, or 72
    uint3 Pad0;
};

[numthreads(8, 8, 4)]
void DecodeControlGridCS(uint3 id : SV_DispatchThreadID)
{
    if (any(id >= VolumeResolution))
        return;

    uint3 blocksDim = uint3(BlocksX, BlocksY, BlocksZ);
    DecodedVolume[id] = DecodeCGVoxel(InputBlocks, id, VolumeResolution, blocksDim, BlockSize, GridSize, BlockStrideBytes);
}
