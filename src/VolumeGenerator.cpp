#include "VolumeGenerator.h"

namespace rvc {

namespace {

struct GenerateConstants {
    uint32_t volumeRes[3];
    uint32_t pattern;
    float    time;
    float    density;
    float    noiseScale;
    uint32_t octaves;
    float    speed;
    uint32_t seed;
    uint32_t emptyConstant;
    float    pad0;
    float    constantValue[4];
    uint32_t tileVoxelOffset[3];
    uint32_t padTile0;
    uint32_t fullVolumeRes[3];
    uint32_t padTile1;
};
static_assert(sizeof(GenerateConstants) == 96, "GenerateConstants must be 96 bytes");

} // namespace

void VolumeGenerator::Initialize(DX12Context* ctx) {
    D3D12_DESCRIPTOR_RANGE uavRange{};
    uavRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    uavRange.NumDescriptors = 1;
    uavRange.BaseShaderRegister = 0;

    D3D12_ROOT_PARAMETER params[2]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants.ShaderRegister = 0;
    params[0].Constants.Num32BitValues = sizeof(GenerateConstants) / 4;
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[1].DescriptorTable.NumDescriptorRanges = 1;
    params[1].DescriptorTable.pDescriptorRanges = &uavRange;
    params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    D3D12_ROOT_SIGNATURE_DESC rsDesc{};
    rsDesc.NumParameters = _countof(params);
    rsDesc.pParameters = params;

    m_rootSig = ctx->CreateRootSignature(rsDesc);
    m_pso = ctx->CreateComputePSO(m_rootSig.Get(), "VolumeGenerate_CS.cso");
}

void VolumeGenerator::Shutdown() {
    m_pso.Reset();
    m_rootSig.Reset();
}

void VolumeGenerator::Generate(
    ID3D12GraphicsCommandList* cmd,
    GpuResource& sourceVolume,
    const VolumeParams& params,
    GPUProfiler* profiler,
    const TileDispatchInfo* tile)
{
    sourceVolume.Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    GenerateConstants cb{};
    cb.volumeRes[0] = params.width;
    cb.volumeRes[1] = params.height;
    cb.volumeRes[2] = params.depth;
    cb.pattern = static_cast<uint32_t>(params.pattern);
    cb.time = params.time;
    cb.density = params.density;
    cb.noiseScale = params.noiseScale;
    cb.octaves = params.octaves;
    cb.speed = params.speed;
    cb.seed = params.seed;
    cb.emptyConstant = params.emptyConstant ? 1u : 0u;
    for (int i = 0; i < 4; ++i) cb.constantValue[i] = params.constantValue[i];
    if (tile) {
        cb.tileVoxelOffset[0] = tile->offset[0];
        cb.tileVoxelOffset[1] = tile->offset[1];
        cb.tileVoxelOffset[2] = tile->offset[2];
        cb.fullVolumeRes[0]   = tile->fullDim[0];
        cb.fullVolumeRes[1]   = tile->fullDim[1];
        cb.fullVolumeRes[2]   = tile->fullDim[2];
    }

    cmd->SetComputeRootSignature(m_rootSig.Get());
    cmd->SetPipelineState(m_pso.Get());
    cmd->SetComputeRoot32BitConstants(0, sizeof(GenerateConstants) / 4, &cb, 0);
    cmd->SetComputeRootDescriptorTable(1, sourceVolume.uav.gpu);

    const uint32_t gx = static_cast<uint32_t>(CeilDiv(params.width, 8));
    const uint32_t gy = static_cast<uint32_t>(CeilDiv(params.height, 8));
    const uint32_t gz = static_cast<uint32_t>(CeilDiv(params.depth, 4));

    if (profiler) profiler->BeginScope(cmd, ProfileScope::VolumeGeneration);
    cmd->Dispatch(gx, gy, gz);
    if (profiler) profiler->EndScope(cmd, ProfileScope::VolumeGeneration);

    sourceVolume.UavBarrier(cmd);
}

} // namespace rvc
