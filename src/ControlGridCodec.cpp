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

struct ControlGridOptConstants {
    uint32_t volumeRes[3];
    uint32_t blocksX;

    uint32_t blocksY;
    uint32_t blocksZ;
    uint32_t blockStrideBytes;
    uint32_t optFlags;

    float    alphaWeight;
    float    refineThresholdSq;
    float    temporalThresholdSq;
    uint32_t genPattern;

    float    genTime;
    float    genDensity;
    float    genNoiseScale;
    uint32_t genOctaves;

    float    genSpeed;
    uint32_t genSeed;
    uint32_t genEmptyConstant;
    uint32_t pad0;

    float    genConstantValue[4];

    uint32_t blockOffset[3];
    uint32_t padTile0;

    uint32_t fullBlocksDim[3];
    uint32_t padTile1;
};
static_assert(sizeof(ControlGridOptConstants) == 128); // 32 DWORDs

constexpr uint32_t kOptFlagUseWave         = (1u << 0);
constexpr uint32_t kOptFlagUnweightedPca   = (1u << 1);
constexpr uint32_t kOptFlagEndpointDensity = (1u << 2);
constexpr uint32_t kOptFlagEndpointMinMax  = (1u << 3);
constexpr uint32_t kOptFlagSelectiveRefine = (1u << 4);
constexpr uint32_t kOptFlagAlwaysRefine    = (1u << 5);
constexpr uint32_t kOptFlagTemporalReuse   = (1u << 6);
constexpr uint32_t kOptFlagWriteDiag       = (1u << 7);
constexpr uint32_t kOptFlagNoFusion        = (1u << 8);
constexpr uint32_t kOptFlagDensityStrictFb = (1u << 9);
constexpr uint32_t kOptFlagTrackStats      = (1u << 10);

} // namespace

void ControlGridCodec::Initialize(DX12Context* ctx) {
    // Original E0 & Decode root signature (untouched)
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

    // Optimized encoder root signature: b0 (32 DWORDs), t0, t1, u0, u1
    D3D12_DESCRIPTOR_RANGE optSrv0{ D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE optSrv1{ D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 1, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE optUav0{ D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_DESCRIPTOR_RANGE optUav1{ D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 1, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };

    D3D12_ROOT_PARAMETER optParams[5]{};
    optParams[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    optParams[0].Constants.ShaderRegister = 0;
    optParams[0].Constants.Num32BitValues = 32;
    optParams[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    optParams[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    optParams[1].DescriptorTable.NumDescriptorRanges = 1;
    optParams[1].DescriptorTable.pDescriptorRanges = &optSrv0;
    optParams[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    optParams[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    optParams[2].DescriptorTable.NumDescriptorRanges = 1;
    optParams[2].DescriptorTable.pDescriptorRanges = &optSrv1;
    optParams[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    optParams[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    optParams[3].DescriptorTable.NumDescriptorRanges = 1;
    optParams[3].DescriptorTable.pDescriptorRanges = &optUav0;
    optParams[3].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    optParams[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    optParams[4].DescriptorTable.NumDescriptorRanges = 1;
    optParams[4].DescriptorTable.pDescriptorRanges = &optUav1;
    optParams[4].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    D3D12_ROOT_SIGNATURE_DESC optRsDesc{};
    optRsDesc.NumParameters = _countof(optParams);
    optRsDesc.pParameters = optParams;
    m_optRootSig = ctx->CreateRootSignature(optRsDesc);

    m_optGen_4_2_64        = ctx->CreateComputePSO(m_optRootSig.Get(), "CGOpt_4_2_64_CS.cso");
    m_optGen_8_2_64        = ctx->CreateComputePSO(m_optRootSig.Get(), "CGOpt_8_2_64_CS.cso");
    m_optGen_8_3_64        = ctx->CreateComputePSO(m_optRootSig.Get(), "CGOpt_8_3_64_CS.cso");
    m_optGen_8_4_64        = ctx->CreateComputePSO(m_optRootSig.Get(), "CGOpt_8_4_64_CS.cso");

    m_optFast_4_2_1tpb      = ctx->CreateComputePSO(m_optRootSig.Get(), "CGOptFast_4_2_1TPB_CS.cso");
    m_optFast_4_2_1tpb_fp16 = ctx->CreateComputePSO(m_optRootSig.Get(), "CGOptFast_4_2_1TPB_FP16_CS.cso");
    m_optFast_4_2_32        = ctx->CreateComputePSO(m_optRootSig.Get(), "CGOptFast_4_2_32_CS.cso");
    m_optFast_4_2_64        = ctx->CreateComputePSO(m_optRootSig.Get(), "CGOptFast_4_2_64_CS.cso");

    m_optFast_8_2_1tpb      = ctx->CreateComputePSO(m_optRootSig.Get(), "CGOptFast_8_2_1TPB_CS.cso");
    m_optFast_8_2_32        = ctx->CreateComputePSO(m_optRootSig.Get(), "CGOptFast_8_2_32_CS.cso");
    m_optFast_8_2_64        = ctx->CreateComputePSO(m_optRootSig.Get(), "CGOptFast_8_2_64_CS.cso");
    m_optFast_8_2_128       = ctx->CreateComputePSO(m_optRootSig.Get(), "CGOptFast_8_2_128_CS.cso");
    m_optFast_8_2_256       = ctx->CreateComputePSO(m_optRootSig.Get(), "CGOptFast_8_2_256_CS.cso");
    m_optFast_8_2_32_fp16   = ctx->CreateComputePSO(m_optRootSig.Get(), "CGOptFast_8_2_32_FP16_CS.cso");

    m_optFast_8_3_32        = ctx->CreateComputePSO(m_optRootSig.Get(), "CGOptFast_8_3_32_CS.cso");
    m_optFast_8_3_64        = ctx->CreateComputePSO(m_optRootSig.Get(), "CGOptFast_8_3_64_CS.cso");
    m_optFast_8_3_128       = ctx->CreateComputePSO(m_optRootSig.Get(), "CGOptFast_8_3_128_CS.cso");
    m_optFast_8_3_256       = ctx->CreateComputePSO(m_optRootSig.Get(), "CGOptFast_8_3_256_CS.cso");
    m_optFast_8_3_32_fp16   = ctx->CreateComputePSO(m_optRootSig.Get(), "CGOptFast_8_3_32_FP16_CS.cso");

    m_optFast_8_4_64        = ctx->CreateComputePSO(m_optRootSig.Get(), "CGOptFast_8_4_64_CS.cso");
    m_optFast_8_4_128       = ctx->CreateComputePSO(m_optRootSig.Get(), "CGOptFast_8_4_128_CS.cso");
    m_optFast_8_4_256       = ctx->CreateComputePSO(m_optRootSig.Get(), "CGOptFast_8_4_256_CS.cso");
    m_optFast_8_4_64_fp16   = ctx->CreateComputePSO(m_optRootSig.Get(), "CGOptFast_8_4_64_FP16_CS.cso");

    m_optFused_4_2_1tpb     = ctx->CreateComputePSO(m_optRootSig.Get(), "CGOptFused_4_2_1TPB_CS.cso");
    m_optFused_8_2_32       = ctx->CreateComputePSO(m_optRootSig.Get(), "CGOptFused_8_2_32_CS.cso");
    m_optFused_8_3_32       = ctx->CreateComputePSO(m_optRootSig.Get(), "CGOptFused_8_3_32_CS.cso");
    m_optFused_8_4_64       = ctx->CreateComputePSO(m_optRootSig.Get(), "CGOptFused_8_4_64_CS.cso");
}

void ControlGridCodec::Shutdown() {
    m_optFused_8_4_64.Reset();
    m_optFused_8_3_32.Reset();
    m_optFused_8_2_32.Reset();
    m_optFused_4_2_1tpb.Reset();

    m_optFast_8_4_64_fp16.Reset();
    m_optFast_8_4_256.Reset();
    m_optFast_8_4_128.Reset();
    m_optFast_8_4_64.Reset();

    m_optFast_8_3_32_fp16.Reset();
    m_optFast_8_3_256.Reset();
    m_optFast_8_3_128.Reset();
    m_optFast_8_3_64.Reset();
    m_optFast_8_3_32.Reset();

    m_optFast_8_2_32_fp16.Reset();
    m_optFast_8_2_256.Reset();
    m_optFast_8_2_128.Reset();
    m_optFast_8_2_64.Reset();
    m_optFast_8_2_32.Reset();
    m_optFast_8_2_1tpb.Reset();

    m_optFast_4_2_64.Reset();
    m_optFast_4_2_32.Reset();
    m_optFast_4_2_1tpb_fp16.Reset();
    m_optFast_4_2_1tpb.Reset();

    m_optGen_8_4_64.Reset();
    m_optGen_8_3_64.Reset();
    m_optGen_8_2_64.Reset();
    m_optGen_4_2_64.Reset();
    m_optRootSig.Reset();

    m_decodePso.Reset();
    m_encodePso.Reset();
    m_rootSig.Reset();
}

ID3D12PipelineState* ControlGridCodec::SelectOptPso(
    uint32_t blockSize,
    uint32_t gridSize,
    const EncoderOptConfig& optCfg,
    uint32_t& outFlags,
    bool& outIs1Tpb) const
{
    uint32_t flags = 0u;
    bool useFastPso = false;
    outIs1Tpb = false;

    switch (optCfg.variant) {
        case EncoderVariant::E1_AnalyticalErr:
            flags |= kOptFlagNoFusion | kOptFlagSelectiveRefine;
            useFastPso = false;
            break;
        case EncoderVariant::E2_UnweightedPCA:
            flags |= kOptFlagUnweightedPca | kOptFlagNoFusion;
            useFastPso = false;
            break;
        case EncoderVariant::E2_ProjWeightedPCA:
            flags |= kOptFlagNoFusion;
            useFastPso = false;
            break;
        case EncoderVariant::E3_FittingFusion:
            useFastPso = false;
            break;
        case EncoderVariant::E4_DensityGuided:
            flags |= kOptFlagUseWave | kOptFlagEndpointDensity;
            if (optCfg.densityStrictFallback) flags |= kOptFlagDensityStrictFb;
            useFastPso = !optCfg.writeDiagnosticSse;
            break;
        case EncoderVariant::E4_MinMax:
            flags |= kOptFlagUseWave | kOptFlagEndpointMinMax;
            useFastPso = !optCfg.writeDiagnosticSse;
            break;
        case EncoderVariant::E5_SelectiveRefine:
            if (optCfg.alwaysRefine) flags |= kOptFlagAlwaysRefine;
            else if (optCfg.selectiveRefine) flags |= kOptFlagSelectiveRefine;
            useFastPso = false;
            break;
        case EncoderVariant::E6_WaveOpt:
            flags |= kOptFlagUseWave;
            if (optCfg.alwaysRefine) flags |= kOptFlagAlwaysRefine;
            else if (optCfg.selectiveRefine) flags |= kOptFlagSelectiveRefine;
            useFastPso = optCfg.useWave && !optCfg.writeDiagnosticSse;
            break;
        case EncoderVariant::E6_FP16:
            flags |= kOptFlagUseWave;
            if (optCfg.alwaysRefine) flags |= kOptFlagAlwaysRefine;
            else if (optCfg.selectiveRefine) flags |= kOptFlagSelectiveRefine;
            useFastPso = !optCfg.writeDiagnosticSse;
            break;
        case EncoderVariant::E8_TemporalReuse:
            flags |= kOptFlagUseWave;
            if (optCfg.selectiveRefine) flags |= kOptFlagSelectiveRefine;
            if (optCfg.hasValidPrevBlocks) flags |= kOptFlagTemporalReuse;
            useFastPso = !optCfg.writeDiagnosticSse;
            break;
        case EncoderVariant::E10_FusedGenEncode:
            flags |= kOptFlagUseWave;
            if (optCfg.selectiveRefine) flags |= kOptFlagSelectiveRefine;
            outFlags = flags;
            if (blockSize == 4u && gridSize == 2u) { outIs1Tpb = true; return m_optFused_4_2_1tpb.Get(); }
            if (blockSize == 8u && gridSize == 2u) return m_optFused_8_2_32.Get();
            if (blockSize == 8u && gridSize == 3u) return m_optFused_8_3_32.Get();
            return m_optFused_8_4_64.Get();
        default:
            flags |= kOptFlagUseWave;
            useFastPso = !optCfg.writeDiagnosticSse;
            break;
    }

    if (optCfg.writeDiagnosticSse) {
        flags |= kOptFlagWriteDiag;
        useFastPso = false;
    }
    if (optCfg.trackOptStats) {
        flags |= kOptFlagTrackStats;
    }
    outFlags = flags;

    if (!useFastPso) {
        if (blockSize == 4u && gridSize == 2u) return m_optGen_4_2_64.Get();
        if (blockSize == 8u && gridSize == 2u) return m_optGen_8_2_64.Get();
        if (blockSize == 8u && gridSize == 3u) return m_optGen_8_3_64.Get();
        return m_optGen_8_4_64.Get();
    }

    const bool fp16 = (optCfg.variant == EncoderVariant::E6_FP16) || optCfg.useFp16;
    const uint32_t t = optCfg.threadsPerGroup;

    if (blockSize == 4u && gridSize == 2u) {
        if (t == 32u) return m_optFast_4_2_32.Get();
        if (t == 64u) return m_optFast_4_2_64.Get();
        outIs1Tpb = true; // default: 1 thread/block (64 blocks/group, 0 shuffles, 0 barriers!)
        return fp16 ? m_optFast_4_2_1tpb_fp16.Get() : m_optFast_4_2_1tpb.Get();
    }
    if (blockSize == 8u && gridSize == 2u) {
        if (fp16) return m_optFast_8_2_32_fp16.Get();
        if (t == 1u) { outIs1Tpb = true; return m_optFast_8_2_1tpb.Get(); }
        if (t == 64u) return m_optFast_8_2_64.Get();
        if (t == 128u) return m_optFast_8_2_128.Get();
        if (t == 256u) return m_optFast_8_2_256.Get();
        return m_optFast_8_2_32.Get(); // default: 32T 1-wave zero-barrier!
    }
    if (blockSize == 8u && gridSize == 3u) {
        if (fp16) return m_optFast_8_3_32_fp16.Get();
        if (t == 64u) return m_optFast_8_3_64.Get();
        if (t == 128u) return m_optFast_8_3_128.Get();
        if (t == 256u) return m_optFast_8_3_256.Get();
        return m_optFast_8_3_32.Get(); // default: 32T 1-wave!
    }
    // blockSize == 8 && gridSize == 4
    if (fp16) return m_optFast_8_4_64_fp16.Get();
    if (t == 128u) return m_optFast_8_4_128.Get();
    if (t == 256u) return m_optFast_8_4_256.Get();
    return m_optFast_8_4_64.Get();
}

void ControlGridCodec::EncodeOpt(
    ID3D12GraphicsCommandList* cmd,
    GpuResource& sourceVolume,
    GpuResource& outputBlocks,
    GpuResource* prevOutputBlocks,
    GpuResource* optStatsOrDiag,
    uint32_t width, uint32_t height, uint32_t depth,
    uint32_t blockSize,
    uint32_t gridSize,
    uint32_t blockStrideBytes,
    float alphaWeight,
    const EncoderOptConfig& optCfg,
    const VolumeParams* genParams,
    GPUProfiler* profiler,
    const TileDispatchInfo* tile)
{
    if (optCfg.variant != EncoderVariant::E10_FusedGenEncode) {
        sourceVolume.Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }
    outputBlocks.Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (prevOutputBlocks && prevOutputBlocks->IsValid()) {
        prevOutputBlocks->Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }
    if (optStatsOrDiag && optStatsOrDiag->IsValid()) {
        optStatsOrDiag->Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }

    const uint32_t bx = static_cast<uint32_t>(CeilDiv(width, blockSize));
    const uint32_t by = static_cast<uint32_t>(CeilDiv(height, blockSize));
    const uint32_t bz = static_cast<uint32_t>(CeilDiv(depth, blockSize));

    uint32_t flags = 0u;
    bool is1Tpb = false;
    ID3D12PipelineState* pso = SelectOptPso(blockSize, gridSize, optCfg, flags, is1Tpb);

    ControlGridOptConstants cb{};
    cb.volumeRes[0] = width; cb.volumeRes[1] = height; cb.volumeRes[2] = depth;
    cb.blocksX = bx; cb.blocksY = by; cb.blocksZ = bz;
    cb.blockStrideBytes = blockStrideBytes;
    cb.optFlags = flags;
    cb.alphaWeight = alphaWeight;
    cb.refineThresholdSq = optCfg.refineThresholdRmse * optCfg.refineThresholdRmse;
    cb.temporalThresholdSq = optCfg.temporalThresholdRmse * optCfg.temporalThresholdRmse;
    if (genParams) {
        cb.genPattern = static_cast<uint32_t>(genParams->pattern);
        cb.genTime = genParams->time;
        cb.genDensity = genParams->density;
        cb.genNoiseScale = genParams->noiseScale;
        cb.genOctaves = genParams->octaves;
        cb.genSpeed = genParams->speed;
        cb.genSeed = genParams->seed;
        cb.genEmptyConstant = genParams->emptyConstant ? 1u : 0u;
        for (int i = 0; i < 4; ++i) cb.genConstantValue[i] = genParams->constantValue[i];
    }
    if (tile) {
        cb.blockOffset[0]   = tile->offset[0];
        cb.blockOffset[1]   = tile->offset[1];
        cb.blockOffset[2]   = tile->offset[2];
        cb.fullBlocksDim[0] = tile->fullDim[0];
        cb.fullBlocksDim[1] = tile->fullDim[1];
        cb.fullBlocksDim[2] = tile->fullDim[2];
    }

    cmd->SetComputeRootSignature(m_optRootSig.Get());
    cmd->SetPipelineState(pso);
    cmd->SetComputeRoot32BitConstants(0, 32, &cb, 0);
    if (optCfg.variant != EncoderVariant::E10_FusedGenEncode) {
        cmd->SetComputeRootDescriptorTable(1, sourceVolume.srv.gpu);
    }
    if (prevOutputBlocks && prevOutputBlocks->IsValid()) {
        cmd->SetComputeRootDescriptorTable(2, prevOutputBlocks->srv.gpu);
    }
    cmd->SetComputeRootDescriptorTable(3, outputBlocks.uav.gpu);
    if (optStatsOrDiag && optStatsOrDiag->IsValid()) {
        cmd->SetComputeRootDescriptorTable(4, optStatsOrDiag->uav.gpu);
    }

    if (profiler) profiler->BeginScope(cmd, ProfileScope::Encode);
    if (is1Tpb) {
        const uint32_t totalBlocks = bx * by * bz;
        cmd->Dispatch(static_cast<uint32_t>(CeilDiv(totalBlocks, 64u)), 1u, 1u);
    } else {
        cmd->Dispatch(bx, by, bz);
    }
    if (profiler) profiler->EndScope(cmd, ProfileScope::Encode);

    outputBlocks.UavBarrier(cmd);
    if (optStatsOrDiag && optStatsOrDiag->IsValid() &&
        ((flags & (kOptFlagWriteDiag | kOptFlagTrackStats)) != 0u)) {
        optStatsOrDiag->UavBarrier(cmd);
    }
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
