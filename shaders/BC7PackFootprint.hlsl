// Packs tightly-stored BC7 blocks into a D3D12 GetCopyableFootprints layout
// (with 256-byte RowPitch and slice alignment) for CopyTextureRegion.

ByteAddressBuffer TightBlocks : register(t0);
RWByteAddressBuffer PaddedFootprint : register(u0);

cbuffer PackParams : register(b0)
{
    uint BlocksX;
    uint BlocksY;
    uint Depth;
    uint RowPitchBytes;
    uint SlicePitchBytes;
    uint3 Pad0;
};

[numthreads(8, 8, 1)]
void PackFootprintCS(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= BlocksX || id.y >= BlocksY || id.z >= Depth)
        return;

    uint srcBlockIndex = (id.z * BlocksY + id.y) * BlocksX + id.x;
    uint4 blockData = TightBlocks.Load4(srcBlockIndex * 16u);

    uint dstByteOffset = id.z * SlicePitchBytes + id.y * RowPitchBytes + id.x * 16u;
    PaddedFootprint.Store4(dstByteOffset, blockData);
}
