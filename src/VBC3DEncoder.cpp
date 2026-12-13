#include "VBC3DEncoder.h"

namespace rvc {

namespace {

struct VBC3DEncodeConstants {
    uint32_t volumeRes[3];
    uint32_t blocksX;
    uint32_t blocksY;
    uint32_t blocksZ;
    float    alphaWeight;
    uint32_t enableLSRefine;
};
static_assert(sizeof(VBC3DEncodeConstants) == 32);

} // namespace

void VBC3DEncoder::Initialize(DX12Context* ctx) {
    D3D12_DESCRIPTOR_RANGE srvRange{};
    srvRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    srvRange.NumDescriptors = 1;
    srvRange.BaseShaderRegister = 0;

    D3D12_DESCRIPTOR_RANGE uavRange{};
    uavRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    uavRange.NumDescriptors = 1;
    uavRange.BaseShaderRegister = 0;

    D3D12_ROOT_PARAMETER params[3]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants.ShaderRegister = 0;
    params[0].Constants.Num32BitValues = sizeof(VBC3DEncodeConstants) / 4;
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
    m_pso = ctx->CreateComputePSO(m_rootSig.Get(), "VBC3DEncode_CS.cso");
}

void VBC3DEncoder::Shutdown() {
    m_pso.Reset();
    m_rootSig.Reset();
}

void VBC3DEncoder::Encode(
    ID3D12GraphicsCommandList* cmd,
    GpuResource& sourceVolume,
    GpuResource& outputVbc3dBuffer,
    uint32_t width, uint32_t height, uint32_t depth,
    float alphaWeight,
    bool enableLSRefine,
    GPUProfiler* profiler)
{
    sourceVolume.Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    outputVbc3dBuffer.Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    const uint32_t bx = static_cast<uint32_t>(CeilDiv(width, 4));
    const uint32_t by = static_cast<uint32_t>(CeilDiv(height, 4));
    const uint32_t bz = static_cast<uint32_t>(CeilDiv(depth, 4));

    VBC3DEncodeConstants cb{};
    cb.volumeRes[0] = width;
    cb.volumeRes[1] = height;
    cb.volumeRes[2] = depth;
    cb.blocksX = bx;
    cb.blocksY = by;
    cb.blocksZ = bz;
    cb.alphaWeight = alphaWeight;
    cb.enableLSRefine = enableLSRefine ? 1u : 0u;

    cmd->SetComputeRootSignature(m_rootSig.Get());
    cmd->SetPipelineState(m_pso.Get());
    cmd->SetComputeRoot32BitConstants(0, sizeof(VBC3DEncodeConstants) / 4, &cb, 0);
    cmd->SetComputeRootDescriptorTable(1, sourceVolume.srv.gpu);
    cmd->SetComputeRootDescriptorTable(2, outputVbc3dBuffer.uav.gpu);

    const uint32_t gx = static_cast<uint32_t>(CeilDiv(bx, 4));
    const uint32_t gy = static_cast<uint32_t>(CeilDiv(by, 4));
    const uint32_t gz = static_cast<uint32_t>(CeilDiv(bz, 4));

    if (profiler) profiler->BeginScope(cmd, ProfileScope::Encode);
    cmd->Dispatch(gx, gy, gz);
    if (profiler) profiler->EndScope(cmd, ProfileScope::Encode);

    outputVbc3dBuffer.UavBarrier(cmd);
}

} // namespace rvc
