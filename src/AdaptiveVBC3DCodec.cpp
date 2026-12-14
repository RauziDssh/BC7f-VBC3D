#include "AdaptiveVBC3DCodec.h"

namespace rvc {

namespace {

struct AdaptiveConstants {
    uint32_t volumeRes[3];
    uint32_t blocksX;

    uint32_t blocksY;
    uint32_t blocksZ;
    uint32_t totalBlocks;
    uint32_t numGroups;

    float    errorThresholdSq;
    float    alphaWeight;
    uint32_t lossyEmpty;
    float    emptyDensityThreshold;

    uint32_t blockOffset[3];
    uint32_t payloadBaseOffset;

    uint32_t fullBlocksDim[3];
    uint32_t padTile1;
};
static_assert(sizeof(AdaptiveConstants) == 80); // 20 DWORDs

} // namespace

void AdaptiveVBC3DCodec::Initialize(DX12Context* ctx) {
    // Root signature covering SRVs t0..t5 (params 1..6), UAVs u0..u6 (params 7..13),
    // plus E7 FitCache SRV t6 (param 14) and UAV u7 (param 15)
    D3D12_DESCRIPTOR_RANGE srvRanges[7]{};
    for (UINT i = 0; i < 7; ++i) {
        srvRanges[i] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, i, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    }
    D3D12_DESCRIPTOR_RANGE uavRanges[8]{};
    for (UINT i = 0; i < 8; ++i) {
        uavRanges[i] = { D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, i, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    }

    D3D12_ROOT_PARAMETER params[16]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants.ShaderRegister = 0;
    params[0].Constants.Num32BitValues = 20;
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    for (UINT i = 0; i < 6; ++i) {
        params[1 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[1 + i].DescriptorTable.NumDescriptorRanges = 1;
        params[1 + i].DescriptorTable.pDescriptorRanges = &srvRanges[i];
        params[1 + i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    }
    for (UINT i = 0; i < 7; ++i) {
        params[7 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[7 + i].DescriptorTable.NumDescriptorRanges = 1;
        params[7 + i].DescriptorTable.pDescriptorRanges = &uavRanges[i];
        params[7 + i].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    }
    // param 14 = t6 (InFitCache), param 15 = u7 (OutFitCache)
    params[14].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[14].DescriptorTable.NumDescriptorRanges = 1;
    params[14].DescriptorTable.pDescriptorRanges = &srvRanges[6];
    params[14].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    params[15].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[15].DescriptorTable.NumDescriptorRanges = 1;
    params[15].DescriptorTable.pDescriptorRanges = &uavRanges[7];
    params[15].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    D3D12_ROOT_SIGNATURE_DESC rsDesc{};
    rsDesc.NumParameters = _countof(params);
    rsDesc.pParameters = params;

    m_rootSig = ctx->CreateRootSignature(rsDesc);
    m_clearStatsPso      = ctx->CreateComputePSO(m_rootSig.Get(), "AdaptiveClearStats_CS.cso");
    m_classifyPso        = ctx->CreateComputePSO(m_rootSig.Get(), "AdaptiveClassify_CS.cso");
    m_scanGroupsPso      = ctx->CreateComputePSO(m_rootSig.Get(), "AdaptiveScanGroups_CS.cso");
    m_scanGroupSumsPso   = ctx->CreateComputePSO(m_rootSig.Get(), "AdaptiveScanGroupSums_CS.cso");
    m_addGroupOffsetsPso = ctx->CreateComputePSO(m_rootSig.Get(), "AdaptiveAddGroupOffsets_CS.cso");
    m_packPso            = ctx->CreateComputePSO(m_rootSig.Get(), "AdaptivePack_CS.cso");
    m_decodePso          = ctx->CreateComputePSO(m_rootSig.Get(), "AdaptiveDecode_CS.cso");
    m_classifyOptPso     = ctx->CreateComputePSO(m_rootSig.Get(), "AdaptiveClassifyOpt_CS.cso");
    m_packOptPso         = ctx->CreateComputePSO(m_rootSig.Get(), "AdaptivePackOpt_CS.cso");
}

void AdaptiveVBC3DCodec::Shutdown() {
    m_packOptPso.Reset();
    m_classifyOptPso.Reset();
    m_decodePso.Reset();
    m_packPso.Reset();
    m_addGroupOffsetsPso.Reset();
    m_scanGroupSumsPso.Reset();
    m_scanGroupsPso.Reset();
    m_classifyPso.Reset();
    m_clearStatsPso.Reset();
    m_rootSig.Reset();
}

void AdaptiveVBC3DCodec::Encode(
    ID3D12GraphicsCommandList* cmd,
    ResourceManager& resources,
    const CodecParams& params,
    uint32_t frameSlot,
    GPUProfiler* profiler)
{
    const auto& cfg = resources.GetConfig();
    const uint32_t bx = static_cast<uint32_t>(CeilDiv(cfg.width, 8));
    const uint32_t by = static_cast<uint32_t>(CeilDiv(cfg.height, 8));
    const uint32_t bz = static_cast<uint32_t>(CeilDiv(cfg.depth, 8));
    const uint32_t totalBlocks = bx * by * bz;
    const uint32_t numGroups = static_cast<uint32_t>(CeilDiv(totalBlocks, 256));

    AdaptiveConstants cb{};
    cb.volumeRes[0] = cfg.width; cb.volumeRes[1] = cfg.height; cb.volumeRes[2] = cfg.depth;
    cb.blocksX = bx; cb.blocksY = by; cb.blocksZ = bz;
    cb.totalBlocks = totalBlocks;
    cb.numGroups = numGroups;
    cb.errorThresholdSq = params.adaptiveErrorThresholdRmse * params.adaptiveErrorThresholdRmse;
    cb.alphaWeight = params.vbc3dAlphaWeight;
    cb.lossyEmpty = params.adaptiveLossyEmpty ? 1u : 0u;
    cb.emptyDensityThreshold = params.adaptiveEmptyDensityThreshold;

    cmd->SetComputeRootSignature(m_rootSig.Get());
    cmd->SetComputeRoot32BitConstants(0, 20, &cb, 0);

    // Note: Bind only the descriptors actually referenced by each pass
    if (profiler) profiler->BeginScope(cmd, ProfileScope::Encode);

    // Pass 0: ClearStats (u5)
    resources.AdaptiveStatsBuffer().Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    cmd->SetPipelineState(m_clearStatsPso.Get());
    cmd->SetComputeRootDescriptorTable(7 + 5, resources.AdaptiveStatsBuffer().uav.gpu);
    cmd->Dispatch(1, 1, 1);
    resources.AdaptiveStatsBuffer().UavBarrier(cmd);

    const bool useE7Opt = (params.encoderOpt.variant == EncoderVariant::E7_AdaptiveShared) &&
                          resources.AdaptiveFitCache().IsValid();

    // Pass 1: Classify (t0 -> u0, u1, u5 [, u7 FitCache for E7])
    resources.SourceVolume().Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    resources.AdaptiveBlockModes().Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    resources.AdaptiveBlockSizes().Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (useE7Opt) {
        resources.AdaptiveFitCache().Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        cmd->SetPipelineState(m_classifyOptPso.Get());
        cmd->SetComputeRootDescriptorTable(15, resources.AdaptiveFitCache().uav.gpu);
    } else {
        cmd->SetPipelineState(m_classifyPso.Get());
    }
    cmd->SetComputeRootDescriptorTable(1 + 0, resources.SourceVolume().srv.gpu);
    cmd->SetComputeRootDescriptorTable(7 + 0, resources.AdaptiveBlockModes().uav.gpu);
    cmd->SetComputeRootDescriptorTable(7 + 1, resources.AdaptiveBlockSizes().uav.gpu);
    cmd->SetComputeRootDescriptorTable(7 + 5, resources.AdaptiveStatsBuffer().uav.gpu);
    cmd->Dispatch(bx, by, bz);
    resources.AdaptiveBlockModes().UavBarrier(cmd);
    resources.AdaptiveBlockSizes().UavBarrier(cmd);
    resources.AdaptiveStatsBuffer().UavBarrier(cmd);
    if (useE7Opt) {
        resources.AdaptiveFitCache().UavBarrier(cmd);
    }

    // Pass 2: Local 256-wide Prefix Sum (t1, t2 -> u2, u3)
    resources.AdaptiveBlockModes().Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    resources.AdaptiveBlockSizes().Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    resources.AdaptiveGroupSums().Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    resources.AdaptiveMetadata().Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    cmd->SetPipelineState(m_scanGroupsPso.Get());
    cmd->SetComputeRootDescriptorTable(1 + 1, resources.AdaptiveBlockModes().srv.gpu);
    cmd->SetComputeRootDescriptorTable(1 + 2, resources.AdaptiveBlockSizes().srv.gpu);
    cmd->SetComputeRootDescriptorTable(7 + 2, resources.AdaptiveGroupSums().uav.gpu);
    cmd->SetComputeRootDescriptorTable(7 + 3, resources.AdaptiveMetadata().uav.gpu);
    cmd->Dispatch(numGroups, 1, 1);
    resources.AdaptiveGroupSums().UavBarrier(cmd);
    resources.AdaptiveMetadata().UavBarrier(cmd);

    // Pass 3: Scan Group Sums (u2, u5)
    cmd->SetPipelineState(m_scanGroupSumsPso.Get());
    cmd->SetComputeRootDescriptorTable(7 + 2, resources.AdaptiveGroupSums().uav.gpu);
    cmd->SetComputeRootDescriptorTable(7 + 5, resources.AdaptiveStatsBuffer().uav.gpu);
    cmd->Dispatch(1, 1, 1);
    resources.AdaptiveGroupSums().UavBarrier(cmd);
    resources.AdaptiveStatsBuffer().UavBarrier(cmd);

    // Pass 4: Add Group Offsets (t3 -> u3)
    resources.AdaptiveGroupSums().Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    cmd->SetPipelineState(m_addGroupOffsetsPso.Get());
    cmd->SetComputeRootDescriptorTable(1 + 3, resources.AdaptiveGroupSums().srv.gpu);
    cmd->SetComputeRootDescriptorTable(7 + 3, resources.AdaptiveMetadata().uav.gpu);
    cmd->Dispatch(numGroups, 1, 1);
    resources.AdaptiveMetadata().UavBarrier(cmd);

    // Pass 5: Pack Variable-Length Payload (t0, t4 [, t6 FitCache for E7] -> u4)
    resources.AdaptiveMetadata().Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    resources.AdaptivePayload().Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (useE7Opt) {
        resources.AdaptiveFitCache().Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        cmd->SetPipelineState(m_packOptPso.Get());
        cmd->SetComputeRootDescriptorTable(14, resources.AdaptiveFitCache().srv.gpu);
    } else {
        cmd->SetPipelineState(m_packPso.Get());
    }
    cmd->SetComputeRootDescriptorTable(1 + 0, resources.SourceVolume().srv.gpu);
    cmd->SetComputeRootDescriptorTable(1 + 4, resources.AdaptiveMetadata().srv.gpu);
    cmd->SetComputeRootDescriptorTable(7 + 4, resources.AdaptivePayload().uav.gpu);
    cmd->Dispatch(bx, by, bz);

    if (profiler) profiler->EndScope(cmd, ProfileScope::Encode);
    resources.AdaptivePayload().UavBarrier(cmd);

    // Copy 64-byte stats/histogram to ring-buffered readback slot (NOT volume data!)
    if (resources.AdaptiveStatsReadback()) {
        resources.AdaptiveStatsBuffer().Transition(cmd, D3D12_RESOURCE_STATE_COPY_SOURCE);
        const uint64_t dstOff = static_cast<uint64_t>(frameSlot % kFrameCount) * ResourceManager::kAdaptiveStatsUints * sizeof(uint32_t);
        cmd->CopyBufferRegion(
            resources.AdaptiveStatsReadback().Get(), dstOff,
            resources.AdaptiveStatsBuffer().resource.Get(), 0,
            ResourceManager::kAdaptiveStatsUints * sizeof(uint32_t));
    }
}

void AdaptiveVBC3DCodec::EncodeTile(
    ID3D12GraphicsCommandList* cmd,
    ResourceManager& tileResources,
    GpuResource& globalMetadata,
    GpuResource& globalPayload,
    const CodecParams& params,
    uint32_t frameSlot,
    const TileDispatchInfo& tile,
    GPUProfiler* profiler)
{
    const auto& cfg = tileResources.GetConfig();
    const uint32_t bx = static_cast<uint32_t>(CeilDiv(cfg.width, 8));
    const uint32_t by = static_cast<uint32_t>(CeilDiv(cfg.height, 8));
    const uint32_t bz = static_cast<uint32_t>(CeilDiv(cfg.depth, 8));
    const uint32_t totalBlocks = bx * by * bz;
    const uint32_t numGroups = static_cast<uint32_t>(CeilDiv(totalBlocks, 256));

    AdaptiveConstants cb{};
    cb.volumeRes[0] = cfg.width; cb.volumeRes[1] = cfg.height; cb.volumeRes[2] = cfg.depth;
    cb.blocksX = bx; cb.blocksY = by; cb.blocksZ = bz;
    cb.totalBlocks = totalBlocks;
    cb.numGroups = numGroups;
    cb.errorThresholdSq = params.adaptiveErrorThresholdRmse * params.adaptiveErrorThresholdRmse;
    cb.alphaWeight = params.vbc3dAlphaWeight;
    cb.lossyEmpty = params.adaptiveLossyEmpty ? 1u : 0u;
    cb.emptyDensityThreshold = params.adaptiveEmptyDensityThreshold;
    cb.blockOffset[0] = tile.offset[0];
    cb.blockOffset[1] = tile.offset[1];
    cb.blockOffset[2] = tile.offset[2];
    cb.payloadBaseOffset = tile.payloadBaseOffset;
    cb.fullBlocksDim[0] = tile.fullDim[0];
    cb.fullBlocksDim[1] = tile.fullDim[1];
    cb.fullBlocksDim[2] = tile.fullDim[2];

    cmd->SetComputeRootSignature(m_rootSig.Get());
    cmd->SetComputeRoot32BitConstants(0, 20, &cb, 0);

    if (profiler) profiler->BeginScope(cmd, ProfileScope::Encode);

    // Pass 0: ClearStats (u5)
    tileResources.AdaptiveStatsBuffer().Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    cmd->SetPipelineState(m_clearStatsPso.Get());
    cmd->SetComputeRootDescriptorTable(7 + 5, tileResources.AdaptiveStatsBuffer().uav.gpu);
    cmd->Dispatch(1, 1, 1);
    tileResources.AdaptiveStatsBuffer().UavBarrier(cmd);

    // Pass 1: Classify (t0 -> u0, u1, u5)
    tileResources.SourceVolume().Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    tileResources.AdaptiveBlockModes().Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    tileResources.AdaptiveBlockSizes().Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    cmd->SetPipelineState(m_classifyPso.Get());
    cmd->SetComputeRootDescriptorTable(1 + 0, tileResources.SourceVolume().srv.gpu);
    cmd->SetComputeRootDescriptorTable(7 + 0, tileResources.AdaptiveBlockModes().uav.gpu);
    cmd->SetComputeRootDescriptorTable(7 + 1, tileResources.AdaptiveBlockSizes().uav.gpu);
    cmd->SetComputeRootDescriptorTable(7 + 5, tileResources.AdaptiveStatsBuffer().uav.gpu);
    cmd->Dispatch(bx, by, bz);
    tileResources.AdaptiveBlockModes().UavBarrier(cmd);
    tileResources.AdaptiveBlockSizes().UavBarrier(cmd);
    tileResources.AdaptiveStatsBuffer().UavBarrier(cmd);

    // Pass 2: Local 256-wide Prefix Sum (t1, t2 -> u2, global u3)
    tileResources.AdaptiveBlockModes().Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    tileResources.AdaptiveBlockSizes().Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    tileResources.AdaptiveGroupSums().Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    globalMetadata.Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    cmd->SetPipelineState(m_scanGroupsPso.Get());
    cmd->SetComputeRootDescriptorTable(1 + 1, tileResources.AdaptiveBlockModes().srv.gpu);
    cmd->SetComputeRootDescriptorTable(1 + 2, tileResources.AdaptiveBlockSizes().srv.gpu);
    cmd->SetComputeRootDescriptorTable(7 + 2, tileResources.AdaptiveGroupSums().uav.gpu);
    cmd->SetComputeRootDescriptorTable(7 + 3, globalMetadata.uav.gpu);
    cmd->Dispatch(numGroups, 1, 1);
    tileResources.AdaptiveGroupSums().UavBarrier(cmd);
    globalMetadata.UavBarrier(cmd);

    // Pass 3: Scan Group Sums (u2, u5)
    cmd->SetPipelineState(m_scanGroupSumsPso.Get());
    cmd->SetComputeRootDescriptorTable(7 + 2, tileResources.AdaptiveGroupSums().uav.gpu);
    cmd->SetComputeRootDescriptorTable(7 + 5, tileResources.AdaptiveStatsBuffer().uav.gpu);
    cmd->Dispatch(1, 1, 1);
    tileResources.AdaptiveGroupSums().UavBarrier(cmd);
    tileResources.AdaptiveStatsBuffer().UavBarrier(cmd);

    // Pass 4: Add Group Offsets + PayloadBaseOffset (t3 -> global u3)
    tileResources.AdaptiveGroupSums().Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    cmd->SetPipelineState(m_addGroupOffsetsPso.Get());
    cmd->SetComputeRootDescriptorTable(1 + 3, tileResources.AdaptiveGroupSums().srv.gpu);
    cmd->SetComputeRootDescriptorTable(7 + 3, globalMetadata.uav.gpu);
    cmd->Dispatch(numGroups, 1, 1);
    globalMetadata.UavBarrier(cmd);

    // Pass 5: Pack Variable-Length Payload (t0, global t4 -> global u4)
    globalMetadata.Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    globalPayload.Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    cmd->SetPipelineState(m_packPso.Get());
    cmd->SetComputeRootDescriptorTable(1 + 0, tileResources.SourceVolume().srv.gpu);
    cmd->SetComputeRootDescriptorTable(1 + 4, globalMetadata.srv.gpu);
    cmd->SetComputeRootDescriptorTable(7 + 4, globalPayload.uav.gpu);
    cmd->Dispatch(bx, by, bz);

    if (profiler) profiler->EndScope(cmd, ProfileScope::Encode);
    globalPayload.UavBarrier(cmd);

    if (tileResources.AdaptiveStatsReadback()) {
        tileResources.AdaptiveStatsBuffer().Transition(cmd, D3D12_RESOURCE_STATE_COPY_SOURCE);
        const uint64_t dstOff = static_cast<uint64_t>(frameSlot % kFrameCount) * ResourceManager::kAdaptiveStatsUints * sizeof(uint32_t);
        cmd->CopyBufferRegion(
            tileResources.AdaptiveStatsReadback().Get(), dstOff,
            tileResources.AdaptiveStatsBuffer().resource.Get(), 0,
            ResourceManager::kAdaptiveStatsUints * sizeof(uint32_t));
    }
}

void AdaptiveVBC3DCodec::Decode(
    ID3D12GraphicsCommandList* cmd,
    ResourceManager& resources,
    GPUProfiler* profiler)
{
    const auto& cfg = resources.GetConfig();
    const uint32_t bx = static_cast<uint32_t>(CeilDiv(cfg.width, 8));
    const uint32_t by = static_cast<uint32_t>(CeilDiv(cfg.height, 8));
    const uint32_t bz = static_cast<uint32_t>(CeilDiv(cfg.depth, 8));

    AdaptiveConstants cb{};
    cb.volumeRes[0] = cfg.width; cb.volumeRes[1] = cfg.height; cb.volumeRes[2] = cfg.depth;
    cb.blocksX = bx; cb.blocksY = by; cb.blocksZ = bz;
    cb.totalBlocks = bx * by * bz;

    resources.AdaptiveMetadata().Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    resources.AdaptivePayload().Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    resources.DecodedVolume().Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    cmd->SetComputeRootSignature(m_rootSig.Get());
    cmd->SetPipelineState(m_decodePso.Get());
    cmd->SetComputeRoot32BitConstants(0, 20, &cb, 0);
    cmd->SetComputeRootDescriptorTable(1 + 4, resources.AdaptiveMetadata().srv.gpu);
    cmd->SetComputeRootDescriptorTable(1 + 5, resources.AdaptivePayload().srv.gpu);
    cmd->SetComputeRootDescriptorTable(7 + 6, resources.DecodedVolume().uav.gpu);

    const uint32_t gx = static_cast<uint32_t>(CeilDiv(cfg.width, 8));
    const uint32_t gy = static_cast<uint32_t>(CeilDiv(cfg.height, 8));
    const uint32_t gz = static_cast<uint32_t>(CeilDiv(cfg.depth, 4));

    if (profiler) profiler->BeginScope(cmd, ProfileScope::Decode);
    cmd->Dispatch(gx, gy, gz);
    if (profiler) profiler->EndScope(cmd, ProfileScope::Decode);

    resources.DecodedVolume().UavBarrier(cmd);
}

void AdaptiveVBC3DCodec::CollectStats(ResourceManager& resources, uint32_t completedSlot) {
    if (!resources.AdaptiveStatsReadback()) return;
    const uint32_t* mapped = nullptr;
    const SIZE_T totalBytes = ResourceManager::kAdaptiveStatsUints * sizeof(uint32_t) * kFrameCount;
    D3D12_RANGE rr{ 0, totalBytes };
    if (SUCCEEDED(resources.AdaptiveStatsReadback()->Map(0, &rr, reinterpret_cast<void**>(const_cast<uint32_t**>(&mapped))))) {
        const uint32_t* s = mapped + (completedSlot % kFrameCount) * ResourceManager::kAdaptiveStatsUints;
        m_stats.valid = (s[2] > 0);
        m_stats.actualPayloadBytes = s[0];
        m_stats.logicalPayloadBytes = s[1];
        m_stats.totalBlocks = s[2];
        m_stats.metadataBytes = static_cast<uint64_t>(s[2]) * 8ULL;
        for (size_t i = 0; i < m_stats.modeCounts.size(); ++i) {
            m_stats.modeCounts[i] = s[4 + i];
        }
        D3D12_RANGE wr{ 0, 0 };
        resources.AdaptiveStatsReadback()->Unmap(0, &wr);
    }
}

} // namespace rvc
