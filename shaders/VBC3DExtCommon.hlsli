// Extended VBC3D Formats Common Definitions & Exact Bit Layouts
// =========================================================================
// M6 (VBC3D 4^3 / 2-bit Index, 24 bytes/block, 10.67:1):
//   [0..3]   uint Endpoint0 (RGBA8)
//   [4..7]   uint Endpoint1 (RGBA8)
//   [8..23]  uint Indices[4] (64 x 2-bit indices, 16 per uint, LSB-first)
//   Decode:  lerp(ep0, ep1, idx / 3.0)
//
// M7 (VBC3D 4^3 / 1-bit Index, 16 bytes/block, 16:1):
//   [0..3]   uint Endpoint0 (RGBA8)
//   [4..7]   uint Endpoint1 (RGBA8)
//   [8..15]  uint Indices[2] (64 x 1-bit indices, 32 per uint, LSB-first)
//   Decode:  lerp(ep0, ep1, float(idx))
//
// M8 (Control Grid 4^3 / 2^3, 16 bytes/block, 16:1):
//   [0..3]   uint Endpoint0 (RGBA8)
//   [4..7]   uint Endpoint1 (RGBA8)
//   [8..15]  uint2 ControlIndices (8 x 8-bit UNORM, z*4 + y*2 + x)
//
// M9 (Control Grid 8^3 / 4^3, 72 bytes/block, 28.44:1):
//   [0..3]   uint Endpoint0 (RGBA8)
//   [4..7]   uint Endpoint1 (RGBA8)
//   [8..71]  uint ControlIndices[16] (64 x 8-bit UNORM, z*16 + y*4 + x)
//
// M10 (Control Grid 8^3 / 3^3, 35 bytes tight / 36 bytes aligned, 58.51:1):
//   [0..3]   uint Endpoint0 (RGBA8)
//   [4..7]   uint Endpoint1 (RGBA8)
//   [8..34]  27 x 8-bit UNORM control indices (z*9 + y*3 + x)
//   [35]     (padding byte 0 only in Aligned 36B mode)
//
// M11 (Control Grid 8^3 / 2^3, 16 bytes/block, 128:1):
//   [0..3]   uint Endpoint0 (RGBA8)
//   [4..7]   uint Endpoint1 (RGBA8)
//   [8..15]  uint2 ControlIndices (8 x 8-bit UNORM, z*4 + y*2 + x)
//
// M12 (Adaptive Sparse VBC3D 8^3, variable-length payload + 8B/block metadata):
//   Metadata[blockIdx] = uint2(byteOffset, mode):
//     mode 0 = Empty (0B payload)
//     mode 1 = Constant RGBA8 (4B payload: uint color)
//     mode 2 = Control Grid 2^3 (16B payload)
//     mode 3 = Control Grid 3^3 (36B aligned payload, 35B logical)
//     mode 4 = Control Grid 4^3 (72B payload)
//     mode 5 = Subdivided VBC3D 4^3 (8 x 32B = 256B payload)
//     mode 6 = Raw RGBA8 (512 x 4B = 2048B payload)
// =========================================================================

#ifndef RVC_VBC3D_EXT_COMMON_HLSLI
#define RVC_VBC3D_EXT_COMMON_HLSLI

#include "VBC3DCommon.hlsli"

// Unaligned ByteAddressBuffer helpers (safe for 35-byte tight M10 blocks)
uint LoadUnalignedU32(ByteAddressBuffer buf, uint byteOffset)
{
    uint aligned = byteOffset & ~3u;
    uint shift = (byteOffset & 3u) * 8u;
    uint w0 = buf.Load(aligned);
    if (shift == 0u) return w0;
    uint w1 = buf.Load(aligned + 4u);
    return (w0 >> shift) | (w1 << (32u - shift));
}

uint LoadByteBAB(ByteAddressBuffer buf, uint byteOffset)
{
    uint aligned = byteOffset & ~3u;
    uint shift = (byteOffset & 3u) * 8u;
    return (buf.Load(aligned) >> shift) & 0xFFu;
}

// Race-free atomic byte-lane store into RWByteAddressBuffer for arbitrary byte offset
void StoreByteAtomicBAB(RWByteAddressBuffer buf, uint byteOffset, uint byteVal)
{
    uint aligned = byteOffset & ~3u;
    uint shift = (byteOffset & 3u) * 8u;
    uint mask = 0xFFu << shift;
    uint dummy;
    buf.InterlockedAnd(aligned, ~mask, dummy);
    buf.InterlockedOr(aligned, (byteVal & 0xFFu) << shift, dummy);
}

void StoreUnalignedU32AtomicBAB(RWByteAddressBuffer buf, uint byteOffset, uint val)
{
    uint shift = (byteOffset & 3u) * 8u;
    if (shift == 0u)
    {
        buf.Store(byteOffset, val);
        return;
    }
    uint aligned = byteOffset & ~3u;
    uint maskLo = 0xFFFFFFFFu << shift;
    uint maskHi = 0xFFFFFFFFu >> (32u - shift);
    uint dummy;
    buf.InterlockedAnd(aligned, ~maskLo, dummy);
    buf.InterlockedOr(aligned, (val << shift) & maskLo, dummy);
    buf.InterlockedAnd(aligned + 4u, ~maskHi, dummy);
    buf.InterlockedOr(aligned + 4u, (val >> (32u - shift)) & maskHi, dummy);
}

// =========================================================================
// Precomputed exact 1D Least-Squares pseudo-inverse matrices P = (W^T W)^-1 W^T
// Derived for voxel positions u_i = i / (B - 1), control points j / (G - 1).
// =========================================================================

static const float kPinverse_4_2[2][4] = {
    {  0.700000000f,  0.400000000f,  0.100000000f, -0.200000000f },
    { -0.200000000f,  0.100000000f,  0.400000000f,  0.700000000f }
};

static const float kPinverse_8_2[2][8] = {
    {  0.416666667f,  0.333333333f,  0.250000000f,  0.166666667f,  0.083333333f,  0.000000000f, -0.083333333f, -0.166666667f },
    { -0.166666667f, -0.083333333f,  0.000000000f,  0.083333333f,  0.166666667f,  0.250000000f,  0.333333333f,  0.416666667f }
};

static const float kPinverse_8_3[3][8] = {
    {  0.641666667f,  0.408333333f,  0.175000000f, -0.058333333f, -0.141666667f, -0.075000000f, -0.008333333f,  0.058333333f },
    { -0.175000000f,  0.025000000f,  0.225000000f,  0.425000000f,  0.425000000f,  0.225000000f,  0.025000000f, -0.175000000f },
    {  0.058333333f, -0.008333333f, -0.075000000f, -0.141666667f, -0.058333333f,  0.175000000f,  0.408333333f,  0.641666667f }
};

static const float kPinverse_8_4[4][8] = {
    {  0.800000000f,  0.366666667f, -0.066666667f, -0.133333333f, -0.016666667f,  0.050000000f,  0.016666667f, -0.016666667f },
    { -0.211111111f,  0.211111111f,  0.633333333f,  0.488888889f,  0.061111111f, -0.183333333f, -0.061111111f,  0.061111111f },
    {  0.061111111f, -0.061111111f, -0.183333333f,  0.061111111f,  0.488888889f,  0.633333333f,  0.211111111f, -0.211111111f },
    { -0.016666667f,  0.016666667f,  0.050000000f, -0.016666667f, -0.133333333f, -0.066666667f,  0.366666667f,  0.800000000f }
};

// =========================================================================
// M6 (2-bit, 24B) & M7 (1-bit, 16B) Decode Helpers
// =========================================================================

uint Get2BitIndexFromWords(uint4 words, uint localIdx)
{
    uint w = localIdx >> 4;        // 0..3
    uint sh = (localIdx & 15u) * 2u;
    return (words[w] >> sh) & 3u;
}

uint Get1BitIndexFromWords(uint2 words, uint localIdx)
{
    uint w = localIdx >> 5;        // 0..1
    uint sh = localIdx & 31u;
    return (words[w] >> sh) & 1u;
}

float4 DecodeVBC3D2BitVoxel(ByteAddressBuffer buf, uint3 voxelCoord, uint3 volumeRes, uint3 blocksDim)
{
    uint3 clamped = min(voxelCoord, volumeRes - 1u);
    uint3 bCoord = clamped >> 2;
    uint3 local = clamped & 3u;
    uint blockIdx = (bCoord.z * blocksDim.y + bCoord.y) * blocksDim.x + bCoord.x;
    uint localIdx = (local.z << 4) | (local.y << 2) | local.x;

    uint baseOff = blockIdx * 24u;
    uint2 eps = buf.Load2(baseOff);
    uint word = buf.Load(baseOff + 8u + (localIdx >> 4) * 4u);
    uint idx = (word >> ((localIdx & 15u) * 2u)) & 3u;
    return lerp(UnpackRGBA8(eps.x), UnpackRGBA8(eps.y), (float)idx * (1.0f / 3.0f));
}

float4 DecodeVBC3D1BitVoxel(ByteAddressBuffer buf, uint3 voxelCoord, uint3 volumeRes, uint3 blocksDim)
{
    uint3 clamped = min(voxelCoord, volumeRes - 1u);
    uint3 bCoord = clamped >> 2;
    uint3 local = clamped & 3u;
    uint blockIdx = (bCoord.z * blocksDim.y + bCoord.y) * blocksDim.x + bCoord.x;
    uint localIdx = (local.z << 4) | (local.y << 2) | local.x;

    uint baseOff = blockIdx * 16u;
    uint4 blk = buf.Load4(baseOff);
    uint word = (localIdx < 32u) ? blk.z : blk.w;
    uint idx = (word >> (localIdx & 31u)) & 1u;
    return lerp(UnpackRGBA8(blk.x), UnpackRGBA8(blk.y), (float)idx);
}

// =========================================================================
// Control Grid Trilinear Sampling Helpers (2^3, 3^3, 4^3)
// =========================================================================

// Sample 2x2x2 control grid packed in uint2 (8 bytes) at localUVW in [0, 1]^3
float SampleCG2x2x2(uint2 cgWords, float3 localUVW)
{
    float3 f = saturate(localUVW);
    float c000 = (float)(cgWords.x & 0xFFu);
    float c100 = (float)((cgWords.x >> 8) & 0xFFu);
    float c010 = (float)((cgWords.x >> 16) & 0xFFu);
    float c110 = (float)((cgWords.x >> 24) & 0xFFu);
    float c001 = (float)(cgWords.y & 0xFFu);
    float c101 = (float)((cgWords.y >> 8) & 0xFFu);
    float c011 = (float)((cgWords.y >> 16) & 0xFFu);
    float c111 = (float)((cgWords.y >> 24) & 0xFFu);

    float c00 = lerp(c000, c100, f.x);
    float c10 = lerp(c010, c110, f.x);
    float c01 = lerp(c001, c101, f.x);
    float c11 = lerp(c011, c111, f.x);
    return lerp(lerp(c00, c10, f.y), lerp(c01, c11, f.y), f.z) * (1.0f / 255.0f);
}

// Sample GxGxG control grid directly from ByteAddressBuffer starting at byteOffset `cgBase`
float SampleCGFromBAB(ByteAddressBuffer buf, uint cgBase, uint G, float3 localUVW)
{
    float3 s = saturate(localUVW) * (float)(G - 1u);
    uint3 g0 = min((uint3)floor(s), (G - 2u).xxx);
    uint3 g1 = g0 + 1u;
    float3 f = s - float3(g0);

    uint g2 = G * G;
    float c000 = (float)LoadByteBAB(buf, cgBase + g0.z * g2 + g0.y * G + g0.x);
    float c100 = (float)LoadByteBAB(buf, cgBase + g0.z * g2 + g0.y * G + g1.x);
    float c010 = (float)LoadByteBAB(buf, cgBase + g0.z * g2 + g1.y * G + g0.x);
    float c110 = (float)LoadByteBAB(buf, cgBase + g0.z * g2 + g1.y * G + g1.x);
    float c001 = (float)LoadByteBAB(buf, cgBase + g1.z * g2 + g0.y * G + g0.x);
    float c101 = (float)LoadByteBAB(buf, cgBase + g1.z * g2 + g0.y * G + g1.x);
    float c011 = (float)LoadByteBAB(buf, cgBase + g1.z * g2 + g1.y * G + g0.x);
    float c111 = (float)LoadByteBAB(buf, cgBase + g1.z * g2 + g1.y * G + g1.x);

    float c00 = lerp(c000, c100, f.x);
    float c10 = lerp(c010, c110, f.x);
    float c01 = lerp(c001, c101, f.x);
    float c11 = lerp(c011, c111, f.x);
    return lerp(lerp(c00, c10, f.y), lerp(c01, c11, f.y), f.z) * (1.0f / 255.0f);
}

float4 DecodeCGVoxel(
    ByteAddressBuffer buf,
    uint3 voxelCoord,
    uint3 volumeRes,
    uint3 blocksDim,
    uint blockSize,
    uint gridSize,
    uint blockStrideBytes)
{
    uint3 clamped = min(voxelCoord, volumeRes - 1u);
    uint shift = (blockSize == 4u) ? 2u : 3u;
    uint mask = blockSize - 1u;
    uint3 bCoord = clamped >> shift;
    uint3 local = clamped & mask;
    uint blockIdx = (bCoord.z * blocksDim.y + bCoord.y) * blocksDim.x + bCoord.x;
    uint baseOff = blockIdx * blockStrideBytes;

    float3 localUVW = float3(local) / (float)(blockSize - 1u);

    if (gridSize == 2u && (blockStrideBytes & 3u) == 0u)
    {
        uint4 blk = buf.Load4(baseOff);
        float t = SampleCG2x2x2(blk.zw, localUVW);
        return lerp(UnpackRGBA8(blk.x), UnpackRGBA8(blk.y), t);
    }

    uint ep0 = LoadUnalignedU32(buf, baseOff);
    uint ep1 = LoadUnalignedU32(buf, baseOff + 4u);
    float t = SampleCGFromBAB(buf, baseOff + 8u, gridSize, localUVW);
    return lerp(UnpackRGBA8(ep0), UnpackRGBA8(ep1), t);
}

// =========================================================================
// M12 Adaptive Sparse VBC3D Decode Helper (8^3 blocks)
// =========================================================================

float4 DecodeAdaptiveVoxel(
    StructuredBuffer<uint2> metaTable,
    ByteAddressBuffer payloadBuf,
    uint3 voxelCoord,
    uint3 volumeRes,
    uint3 blocksDim8)
{
    uint3 clamped = min(voxelCoord, volumeRes - 1u);
    uint3 bCoord = clamped >> 3;
    uint3 local = clamped & 7u;
    uint blockIdx = (bCoord.z * blocksDim8.y + bCoord.y) * blocksDim8.x + bCoord.x;

    uint2 meta = metaTable[blockIdx];
    uint byteOff = meta.x;
    uint mode = meta.y;

    if (mode == 0u)
    {
        return float4(0.0, 0.0, 0.0, 0.0);
    }
    if (mode == 1u)
    {
        return UnpackRGBA8(payloadBuf.Load(byteOff));
    }
    if (mode == 2u) // CG 2^3 (16B)
    {
        uint4 blk = payloadBuf.Load4(byteOff);
        float t = SampleCG2x2x2(blk.zw, float3(local) * (1.0f / 7.0f));
        return lerp(UnpackRGBA8(blk.x), UnpackRGBA8(blk.y), t);
    }
    if (mode == 3u) // CG 3^3 (36B aligned)
    {
        uint2 eps = payloadBuf.Load2(byteOff);
        float t = SampleCGFromBAB(payloadBuf, byteOff + 8u, 3u, float3(local) * (1.0f / 7.0f));
        return lerp(UnpackRGBA8(eps.x), UnpackRGBA8(eps.y), t);
    }
    if (mode == 4u) // CG 4^3 (72B)
    {
        uint2 eps = payloadBuf.Load2(byteOff);
        float t = SampleCGFromBAB(payloadBuf, byteOff + 8u, 4u, float3(local) * (1.0f / 7.0f));
        return lerp(UnpackRGBA8(eps.x), UnpackRGBA8(eps.y), t);
    }
    if (mode == 5u) // Subdivided VBC3D 4^3 (8 x 32B = 256B)
    {
        uint3 sub = local >> 2;
        uint3 sloc = local & 3u;
        uint subIdx = (sub.z << 2) | (sub.y << 1) | sub.x;
        uint subOff = byteOff + subIdx * 32u;
        uint2 eps = payloadBuf.Load2(subOff);
        uint li = (sloc.z << 4) | (sloc.y << 2) | sloc.x;
        uint bitPos = li * 3u;
        uint wIdx = bitPos >> 5;
        uint sh = bitPos & 31u;
        uint val = (payloadBuf.Load(subOff + 8u + wIdx * 4u) >> sh) & 7u;
        if (sh > 29u)
            val |= (payloadBuf.Load(subOff + 8u + (wIdx + 1u) * 4u) << (32u - sh)) & 7u;
        return lerp(UnpackRGBA8(eps.x), UnpackRGBA8(eps.y), (float)val * (1.0f / 7.0f));
    }
    // mode == 6: Raw RGBA8 (2048B)
    uint li8 = (local.z << 6) | (local.y << 3) | local.x;
    return UnpackRGBA8(payloadBuf.Load(byteOff + li8 * 4u));
}

#endif // RVC_VBC3D_EXT_COMMON_HLSLI
