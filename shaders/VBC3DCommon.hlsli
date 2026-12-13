// VBC3D (4x4x4 3D Block Compression, 32 bytes/block, 4 bit/voxel, 8:1 vs RGBA8)
// Spec Section 5.4 & 5.5
#ifndef RVC_VBC3D_COMMON_HLSLI
#define RVC_VBC3D_COMMON_HLSLI

struct VBC3DBlock
{
    uint Endpoint0;
    uint Endpoint1;
    uint Indices[6];
};

uint PackRGBA8(float4 c)
{
    uint4 q = (uint4)round(saturate(c) * 255.0);
    return (q.r & 0xFFu) | ((q.g & 0xFFu) << 8) | ((q.b & 0xFFu) << 16) | ((q.a & 0xFFu) << 24);
}

float4 UnpackRGBA8(uint packed)
{
    return float4(
        (float)(packed & 0xFFu),
        (float)((packed >> 8) & 0xFFu),
        (float)((packed >> 16) & 0xFFu),
        (float)((packed >> 24) & 0xFFu)) / 255.0;
}

uint VBC3DGetIndex(VBC3DBlock blk, uint localIdx)
{
    uint bitPos = localIdx * 3u;
    uint w = bitPos >> 5;
    uint sh = bitPos & 31u;
    uint val = (blk.Indices[w] >> sh) & 7u;
    if (sh > 29u)
    {
        val |= (blk.Indices[w + 1u] << (32u - sh)) & 7u;
    }
    return val;
}

void VBC3DSetIndex(inout VBC3DBlock blk, uint localIdx, uint idx3)
{
    uint bitPos = localIdx * 3u;
    uint w = bitPos >> 5;
    uint sh = bitPos & 31u;
    uint v = idx3 & 7u;
    blk.Indices[w] |= (v << sh);
    if (sh > 29u)
    {
        blk.Indices[w + 1u] |= (v >> (32u - sh));
    }
}

float4 DecodeVBC3DVoxel(StructuredBuffer<VBC3DBlock> blocks, uint3 voxelCoord, uint3 volumeRes, uint3 blocksDim)
{
    uint3 clamped = min(voxelCoord, volumeRes - 1u);
    uint3 bCoord = clamped >> 2;
    uint3 local = clamped & 3u;
    uint blockIdx = (bCoord.z * blocksDim.y + bCoord.y) * blocksDim.x + bCoord.x;
    uint localIdx = (local.z << 4) | (local.y << 2) | local.x;

    VBC3DBlock blk = blocks[blockIdx];
    float4 ep0 = UnpackRGBA8(blk.Endpoint0);
    float4 ep1 = UnpackRGBA8(blk.Endpoint1);
    uint idx = VBC3DGetIndex(blk, localIdx);
    return lerp(ep0, ep1, (float)idx / 7.0);
}

#endif // RVC_VBC3D_COMMON_HLSLI
