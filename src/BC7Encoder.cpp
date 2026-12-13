#include "BC7Encoder.h"

namespace rvc {

namespace {

struct BC7EncodeConstants {
    uint32_t volumeRes[3];
    uint32_t blocksX;
    uint32_t blocksY;
    uint32_t usePartial;
    uint32_t testPatterns;
    uint32_t pad0;
};
static_assert(sizeof(BC7EncodeConstants) == 32);

struct BC7PackConstants {
    uint32_t blocksX;
    uint32_t blocksY;
    uint32_t depth;
    uint32_t rowPitchBytes;
    uint32_t slicePitchBytes;
    uint32_t pad0[3];
};
static_assert(sizeof(BC7PackConstants) == 32);

} // namespace

void BC7Encoder::Initialize(DX12Context* ctx) {
    // Encode root signature: b0 (8 constants), t0 (Texture3D), u0 (RWByteAddressBuffer)
    {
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
        params[0].Constants.Num32BitValues = sizeof(BC7EncodeConstants) / 4;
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

        m_encodeRootSig = ctx->CreateRootSignature(rsDesc);
        m_encodePso = ctx->CreateComputePSO(m_encodeRootSig.Get(), "BC7AnalyticalEncode_CS.cso");
        m_encodeFastPso = ctx->CreateComputePSO(m_encodeRootSig.Get(), "BC7AnalyticalEncodeFast_CS.cso");
    }

    // Pack root signature: b0 (8 constants), t0 (ByteAddressBuffer), u0 (RWByteAddressBuffer)
    {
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
        params[0].Constants.Num32BitValues = sizeof(BC7PackConstants) / 4;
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

        m_packRootSig = ctx->CreateRootSignature(rsDesc);
        m_packPso = ctx->CreateComputePSO(m_packRootSig.Get(), "BC7PackFootprint_CS.cso");
    }
}

void BC7Encoder::Shutdown() {
    m_packPso.Reset();
    m_packRootSig.Reset();
    m_encodeFastPso.Reset();
    m_encodePso.Reset();
    m_encodeRootSig.Reset();
}

void BC7Encoder::Encode(
    ID3D12GraphicsCommandList* cmd,
    GpuResource& sourceVolume,
    GpuResource& outputBlockBuffer,
    uint32_t width, uint32_t height, uint32_t depth,
    bool usePartialRefinement,
    bool testPatterns,
    GPUProfiler* profiler)
{
    sourceVolume.Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    outputBlockBuffer.Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    const uint32_t blocksX = static_cast<uint32_t>(CeilDiv(width, 4));
    const uint32_t blocksY = static_cast<uint32_t>(CeilDiv(height, 4));

    BC7EncodeConstants cb{};
    cb.volumeRes[0] = width;
    cb.volumeRes[1] = height;
    cb.volumeRes[2] = depth;
    cb.blocksX = blocksX;
    cb.blocksY = blocksY;
    cb.usePartial = usePartialRefinement ? 1u : 0u;
    cb.testPatterns = testPatterns ? 1u : 0u;

    cmd->SetComputeRootSignature(m_encodeRootSig.Get());
    cmd->SetPipelineState((!usePartialRefinement && !testPatterns) ? m_encodeFastPso.Get() : m_encodePso.Get());
    cmd->SetComputeRoot32BitConstants(0, sizeof(BC7EncodeConstants) / 4, &cb, 0);
    cmd->SetComputeRootDescriptorTable(1, sourceVolume.srv.gpu);
    cmd->SetComputeRootDescriptorTable(2, outputBlockBuffer.uav.gpu);

    const uint32_t gx = static_cast<uint32_t>(CeilDiv(blocksX, 8));
    const uint32_t gy = static_cast<uint32_t>(CeilDiv(blocksY, 8));
    const uint32_t gz = depth;

    if (profiler) profiler->BeginScope(cmd, ProfileScope::Encode);
    cmd->Dispatch(gx, gy, gz);
    if (profiler) profiler->EndScope(cmd, ProfileScope::Encode);

    outputBlockBuffer.UavBarrier(cmd);
}

void BC7Encoder::CopyToHardwareTexture(
    ID3D12GraphicsCommandList* cmd,
    GpuResource& tightBlockBuffer,
    GpuResource& optionalCopyBuffer,
    GpuResource& bc7Texture,
    BC7HardwareBackend backend,
    const BC7CopyFootprintInfo& footprint,
    uint32_t width, uint32_t height, uint32_t depth,
    GPUProfiler* profiler)
{
    GpuResource* copySource = &tightBlockBuffer;

    if (footprint.needsPackingPass && optionalCopyBuffer.IsValid()) {
        tightBlockBuffer.Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        optionalCopyBuffer.Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

        const uint32_t blocksX = static_cast<uint32_t>(CeilDiv(width, 4));
        const uint32_t blocksY = static_cast<uint32_t>(CeilDiv(height, 4));

        BC7PackConstants cb{};
        cb.blocksX = blocksX;
        cb.blocksY = blocksY;
        cb.depth = depth;
        cb.rowPitchBytes = footprint.rowPitchBytes;
        cb.slicePitchBytes = footprint.slicePitchBytes;

        cmd->SetComputeRootSignature(m_packRootSig.Get());
        cmd->SetPipelineState(m_packPso.Get());
        cmd->SetComputeRoot32BitConstants(0, sizeof(BC7PackConstants) / 4, &cb, 0);
        cmd->SetComputeRootDescriptorTable(1, tightBlockBuffer.srv.gpu);
        cmd->SetComputeRootDescriptorTable(2, optionalCopyBuffer.uav.gpu);

        const uint32_t gx = static_cast<uint32_t>(CeilDiv(blocksX, 8));
        const uint32_t gy = static_cast<uint32_t>(CeilDiv(blocksY, 8));

        if (profiler) profiler->BeginScope(cmd, ProfileScope::Packing);
        cmd->Dispatch(gx, gy, depth);
        if (profiler) profiler->EndScope(cmd, ProfileScope::Packing);

        optionalCopyBuffer.UavBarrier(cmd);
        copySource = &optionalCopyBuffer;
    }

    copySource->Transition(cmd, D3D12_RESOURCE_STATE_COPY_SOURCE);
    bc7Texture.Transition(cmd, D3D12_RESOURCE_STATE_COPY_DEST);

    if (profiler) profiler->BeginScope(cmd, ProfileScope::Copy);
    if (backend == BC7HardwareBackend::Texture3D) {
        D3D12_TEXTURE_COPY_LOCATION dstLoc{};
        dstLoc.pResource = bc7Texture.resource.Get();
        dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        dstLoc.SubresourceIndex = 0;

        D3D12_TEXTURE_COPY_LOCATION srcLoc{};
        srcLoc.pResource = copySource->resource.Get();
        srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        srcLoc.PlacedFootprint = footprint.footprints[0];

        cmd->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);
    } else if (backend == BC7HardwareBackend::Texture2DArray) {
        for (uint32_t z = 0; z < depth; ++z) {
            D3D12_TEXTURE_COPY_LOCATION dstLoc{};
            dstLoc.pResource = bc7Texture.resource.Get();
            dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            dstLoc.SubresourceIndex = z;

            D3D12_TEXTURE_COPY_LOCATION srcLoc{};
            srcLoc.pResource = copySource->resource.Get();
            srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            srcLoc.PlacedFootprint = footprint.footprints[z];

            cmd->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);
        }
    }
    if (profiler) profiler->EndScope(cmd, ProfileScope::Copy);
}

} // namespace rvc
