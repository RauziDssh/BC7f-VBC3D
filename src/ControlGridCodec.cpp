#include "ControlGridCodec.h"

namespace rvc {

namespace {

struct ControlGridEncodeConstants {
    uint32_t volumeRes[3];
    uint32_t blocksX;
    uint32_t blocksY;
    uint32_t blocksZ;
    uint32_t blockSize;
    uint32_t gridSize;
    uint32_t blockStrideBytes;
    uint32_t fittingMethod;
    float    alphaWeight;
    uint32_t pad0;
    uint32_t blockOffset[3];
    uint32_t padTile0;
    uint32_t fullBlocksDim[3];
    uint32_t padTile1;
};
static_assert(sizeof(ControlGridEncodeConstants) == 80); // 20 DWORDs

struct ControlGridDecodeConstants {
    uint32_t volumeRes[3];
    uint32_t blocksX;
    uint32_t blocksY;
    uint32_t blocksZ;
    uint32_t blockSize;
    uint32_t gridSize;
    uint32_t blockStrideBytes;
    uint32_t pad0[3];
};
static_assert(sizeof(ControlGridDecodeConstants) == 48); // 12 DWORDs

} // namespace

void ControlGridCodec::Initialize(DX12Context* ctx) {
    D3D12_DESCRIPTOR_RANGE srvRange{ D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE uavRange{ D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };

    D3D12_ROOT_PARAMETER params[3]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants.ShaderRegister = 0;
    params[0].Constants.Num32BitValues = 20;
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[1].DescriptorTable.NumDescriptorRanges = 1;
    params[1].DescriptorTable.pDescriptorRanges = &srvRange;
    params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[2].DescriptorTable.NumDescriptorRanges = 1;
    params[2].DescriptorTable.pDescriptorRanges = &uavRange;
    params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    D3D12_ROOT_SIGNATURE_DESC rsDesc{};
    rsDesc.NumParameters = _countof(params);
    rsDesc.pParameters = params;

    m_rootSig = ctx->CreateRootSignature(rsDesc);
    m_encodePso = ctx->CreateComputePSO(m_rootSig.Get(), "ControlGridEncode_CS.cso");
    m_decodePso = ctx->CreateComputePSO(m_rootSig.Get(), "ControlGridDecode_CS.cso");
}

void ControlGridCodec::Shutdown() {
    m_decodePso.Reset();
    m_encodePso.Reset();
    m_rootSig.Reset();
}

void ControlGridCodec::Encode(
    ID3D12GraphicsCommandList* cmd,
    GpuResource& sourceVolume,
    GpuResource& outputBlocks,
    uint32_t width, uint32_t height, uint32_t depth,
    uint32_t blockSize,
    uint32_t gridSize,
    uint32_t blockStrideBytes,
    ControlGridFittingMethod fittingMethod,
    float alphaWeight,
    GPUProfiler* profiler,
    const TileDispatchInfo* tile)
{
    sourceVolume.Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    outputBlocks.Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    const uint32_t bx = static_cast<uint32_t>(CeilDiv(width, blockSize));
    const uint32_t by = static_cast<uint32_t>(CeilDiv(height, blockSize));
    const uint32_t bz = static_cast<uint32_t>(CeilDiv(depth, blockSize));

    ControlGridEncodeConstants cb{};
    cb.volumeRes[0] = width; cb.volumeRes[1] = height; cb.volumeRes[2] = depth;
    cb.blocksX = bx; cb.blocksY = by; cb.blocksZ = bz;
    cb.blockSize = blockSize;
    cb.gridSize = gridSize;
    cb.blockStrideBytes = blockStrideBytes;
    cb.fittingMethod = static_cast<uint32_t>(fittingMethod);
    cb.alphaWeight = alphaWeight;
    if (tile) {
        cb.blockOffset[0]   = tile->offset[0];
        cb.blockOffset[1]   = tile->offset[1];
        cb.blockOffset[2]   = tile->offset[2];
        cb.fullBlocksDim[0] = tile->fullDim[0];
        cb.fullBlocksDim[1] = tile->fullDim[1];
        cb.fullBlocksDim[2] = tile->fullDim[2];
    }

    cmd->SetComputeRootSignature(m_rootSig.Get());
    cmd->SetPipelineState(m_encodePso.Get());
    cmd->SetComputeRoot32BitConstants(0, 20, &cb, 0);
    cmd->SetComputeRootDescriptorTable(1, sourceVolume.srv.gpu);
    cmd->SetComputeRootDescriptorTable(2, outputBlocks.uav.gpu);

    // 1 threadgroup (64 threads) per block!
    if (profiler) profiler->BeginScope(cmd, ProfileScope::Encode);
    cmd->Dispatch(bx, by, bz);
    if (profiler) profiler->EndScope(cmd, ProfileScope::Encode);

    outputBlocks.UavBarrier(cmd);
}

void ControlGridCodec::Decode(
    ID3D12GraphicsCommandList* cmd,
    GpuResource& inputBlocks,
    GpuResource& decodedVolume,
    uint32_t width, uint32_t height, uint32_t depth,
    uint32_t blockSize,
    uint32_t gridSize,
    uint32_t blockStrideBytes,
    GPUProfiler* profiler)
{
    inputBlocks.Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    decodedVolume.Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    const uint32_t bx = static_cast<uint32_t>(CeilDiv(width, blockSize));
    const uint32_t by = static_cast<uint32_t>(CeilDiv(height, blockSize));
    const uint32_t bz = static_cast<uint32_t>(CeilDiv(depth, blockSize));

    ControlGridDecodeConstants cb{};
    cb.volumeRes[0] = width; cb.volumeRes[1] = height; cb.volumeRes[2] = depth;
    cb.blocksX = bx; cb.blocksY = by; cb.blocksZ = bz;
    cb.blockSize = blockSize;
    cb.gridSize = gridSize;
    cb.blockStrideBytes = blockStrideBytes;

    cmd->SetComputeRootSignature(m_rootSig.Get());
    cmd->SetPipelineState(m_decodePso.Get());
    cmd->SetComputeRoot32BitConstants(0, 12, &cb, 0);
    cmd->SetComputeRootDescriptorTable(1, inputBlocks.srv.gpu);
    cmd->SetComputeRootDescriptorTable(2, decodedVolume.uav.gpu);

    const uint32_t gx = static_cast<uint32_t>(CeilDiv(width, 8));
    const uint32_t gy = static_cast<uint32_t>(CeilDiv(height, 8));
    const uint32_t gz = static_cast<uint32_t>(CeilDiv(depth, 4));

    if (profiler) profiler->BeginScope(cmd, ProfileScope::Decode);
    cmd->Dispatch(gx, gy, gz);
    if (profiler) profiler->EndScope(cmd, ProfileScope::Decode);

    decodedVolume.UavBarrier(cmd);
}

} // namespace rvc
