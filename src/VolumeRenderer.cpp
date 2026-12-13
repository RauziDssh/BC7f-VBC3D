#include "VolumeRenderer.h"
#include <cstring>

namespace rvc {

namespace {

static constexpr const char* kSampleModeSuffix[static_cast<size_t>(VolumeSampleKind::Count)] = {
    "Tex3D",
    "Tex2DArray",
    "VBC3DDirect",
    "VBC3DDirectOpt",
    "VBC3D2BitDirect",
    "VBC3D1BitDirect",
    "CG42Direct",
    "CG84Direct",
    "CG83Direct",
    "CG82Direct",
    "AdaptiveDirect"
};

struct RaymarchConstants {
    uint32_t renderRes[2];
    uint32_t maxSteps;
    float    stepLength;

    uint32_t volumeRes[3];
    float    densityScale;

    uint32_t blocksDim[3];
    float    earlyTermination;

    float    cameraPos[3];
    float    tanHalfFovY;

    float    cameraRight[3];
    float    aspectRatio;

    float    cameraUp[3];
    uint32_t blockStrideBytes;

    float    cameraForward[3];
    uint32_t directOptFlags;

    float    backgroundColor[3];
    float    pad2;

    float    uvScale[2];
    float    pad3[2];
};
static_assert(sizeof(RaymarchConstants) == 144); // 36 DWORDs

struct SliceConstants {
    uint32_t renderRes[2];
    uint32_t sliceAxis;
    float    slicePosition;

    uint32_t volumeRes[3];
    uint32_t channelMode;

    uint32_t blocksDim[3];
    float    errorGain;

    float    uvScale[2];
    uint32_t blockStrideBytes;
    uint32_t pad0;
};
static_assert(sizeof(SliceConstants) == 64); // 16 DWORDs

struct SamplingBenchConstants {
    uint32_t volumeRes[3];
    uint32_t samplesPerThread;

    uint32_t blocksDim[3];
    uint32_t seed;

    float    uvScale[2];
    uint32_t totalGroups;
    uint32_t blockStrideBytes;

    uint32_t directOptFlags;
    uint32_t pad0[3];
};
static_assert(sizeof(SamplingBenchConstants) == 64); // 16 DWORDs

} // namespace

D3D12_STATIC_SAMPLER_DESC VolumeRenderer::MakeLinearClampSampler(UINT shaderRegister) {
    D3D12_STATIC_SAMPLER_DESC s{};
    s.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
    s.AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    s.AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    s.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    s.MaxAnisotropy = 1;
    s.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
    s.MinLOD = 0.0f;
    s.MaxLOD = D3D12_FLOAT32_MAX;
    s.ShaderRegister = shaderRegister;
    s.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    return s;
}

void VolumeRenderer::Initialize(DX12Context* ctx) {
    auto sampler = MakeLinearClampSampler(0);

    // 1. Raymarch root sig: b0 (36 DWORDs), t0 (primary SRV), t6 (adaptive meta SRV), u0 (output image), u1 (debug counters), s0
    {
        D3D12_DESCRIPTOR_RANGE rT0{ D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
        D3D12_DESCRIPTOR_RANGE rT6{ D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 6, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
        D3D12_DESCRIPTOR_RANGE rU0{ D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
        D3D12_DESCRIPTOR_RANGE rU1{ D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 1, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };

        D3D12_ROOT_PARAMETER params[5]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[0].Constants.ShaderRegister = 0;
        params[0].Constants.Num32BitValues = sizeof(RaymarchConstants) / 4;
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        auto setTbl = [&](int idx, const D3D12_DESCRIPTOR_RANGE* r) {
            params[idx].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            params[idx].DescriptorTable.NumDescriptorRanges = 1;
            params[idx].DescriptorTable.pDescriptorRanges = r;
            params[idx].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        };
        setTbl(1, &rT0);
        setTbl(2, &rT6);
        setTbl(3, &rU0);
        setTbl(4, &rU1);

        D3D12_ROOT_SIGNATURE_DESC rsDesc{};
        rsDesc.NumParameters = _countof(params);
        rsDesc.pParameters = params;
        rsDesc.NumStaticSamplers = 1;
        rsDesc.pStaticSamplers = &sampler;

        m_raymarchRootSig = ctx->CreateRootSignature(rsDesc);
        for (uint32_t i = 0; i < kSampleKindCount; ++i) {
            m_raymarchPso[i] = ctx->CreateComputePSO(
                m_raymarchRootSig.Get(),
                std::string("VolumeRaymarch_") + kSampleModeSuffix[i] + "_CS.cso");
        }
        m_clearCountersPso = ctx->CreateComputePSO(m_raymarchRootSig.Get(), "ClearDirectCounters_CS.cso");
    }

    // 2. Slice root sig: b0 (16 DWORDs), t0 (target), t1 (ref source), t6 (adaptive meta), u0 (output), s0
    {
        D3D12_DESCRIPTOR_RANGE rT0{ D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
        D3D12_DESCRIPTOR_RANGE rT1{ D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 1, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
        D3D12_DESCRIPTOR_RANGE rT6{ D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 6, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
        D3D12_DESCRIPTOR_RANGE rU0{ D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };

        D3D12_ROOT_PARAMETER params[5]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[0].Constants.ShaderRegister = 0;
        params[0].Constants.Num32BitValues = sizeof(SliceConstants) / 4;
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        auto setTbl = [&](int idx, const D3D12_DESCRIPTOR_RANGE* r) {
            params[idx].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            params[idx].DescriptorTable.NumDescriptorRanges = 1;
            params[idx].DescriptorTable.pDescriptorRanges = r;
            params[idx].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        };
        setTbl(1, &rT0);
        setTbl(2, &rT1);
        setTbl(3, &rT6);
        setTbl(4, &rU0);

        D3D12_ROOT_SIGNATURE_DESC rsDesc{};
        rsDesc.NumParameters = _countof(params);
        rsDesc.pParameters = params;
        rsDesc.NumStaticSamplers = 1;
        rsDesc.pStaticSamplers = &sampler;

        m_sliceRootSig = ctx->CreateRootSignature(rsDesc);
        for (uint32_t i = 0; i < kSampleKindCount; ++i) {
            m_slicePso[i] = ctx->CreateComputePSO(
                m_sliceRootSig.Get(),
                std::string("VolumeSlice_") + kSampleModeSuffix[i] + "_CS.cso");
        }
    }

    // 3. Sampling benchmark root sig: b0 (16 DWORDs), t0 (volume), t6 (adaptive meta), u0 (checksums), s0
    {
        D3D12_DESCRIPTOR_RANGE rT0{ D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
        D3D12_DESCRIPTOR_RANGE rT6{ D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 6, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
        D3D12_DESCRIPTOR_RANGE rU0{ D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };

        D3D12_ROOT_PARAMETER params[4]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[0].Constants.ShaderRegister = 0;
        params[0].Constants.Num32BitValues = sizeof(SamplingBenchConstants) / 4;
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        auto setTbl = [&](int idx, const D3D12_DESCRIPTOR_RANGE* r) {
            params[idx].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            params[idx].DescriptorTable.NumDescriptorRanges = 1;
            params[idx].DescriptorTable.pDescriptorRanges = r;
            params[idx].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        };
        setTbl(1, &rT0);
        setTbl(2, &rT6);
        setTbl(3, &rU0);

        D3D12_ROOT_SIGNATURE_DESC rsDesc{};
        rsDesc.NumParameters = _countof(params);
        rsDesc.pParameters = params;
        rsDesc.NumStaticSamplers = 1;
        rsDesc.pStaticSamplers = &sampler;

        m_benchRootSig = ctx->CreateRootSignature(rsDesc);
        for (uint32_t i = 0; i < kSampleKindCount; ++i) {
            m_benchPso[i] = ctx->CreateComputePSO(
                m_benchRootSig.Get(),
                std::string("SamplingBenchmark_") + kSampleModeSuffix[i] + "_CS.cso");
        }
    }
}

void VolumeRenderer::Shutdown() {
    m_clearCountersPso.Reset();
    for (uint32_t i = 0; i < kSampleKindCount; ++i) {
        m_benchPso[i].Reset();
        m_slicePso[i].Reset();
        m_raymarchPso[i].Reset();
    }
    m_benchRootSig.Reset();
    m_sliceRootSig.Reset();
    m_raymarchRootSig.Reset();
}

void VolumeRenderer::RenderRaymarch(
    ID3D12GraphicsCommandList* cmd,
    ResourceManager& resources,
    const SampleBinding& binding,
    GpuResource& outputImage,
    uint32_t volumeW, uint32_t volumeH, uint32_t volumeD,
    const RenderParams& renderParams,
    const CameraState& camera,
    uint32_t directOptFlags,
    uint32_t frameSlot,
    GPUProfiler* profiler,
    ProfileScope profileScope)
{
    if (!binding.resource || !binding.resource->IsValid() || !outputImage.IsValid()) return;

    const bool recordCounters = (profileScope == ProfileScope::CompressedRender) &&
                                ((directOptFlags & 16u) != 0u) &&
                                (static_cast<uint32_t>(binding.kind) >= 3u) &&
                                resources.DirectCountersBuffer().IsValid();

    binding.resource->Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    if (binding.secondaryMetadata && binding.secondaryMetadata->IsValid()) {
        binding.secondaryMetadata->Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }
    outputImage.Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    if (resources.DirectCountersBuffer().IsValid()) {
        resources.DirectCountersBuffer().Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }

    cmd->SetComputeRootSignature(m_raymarchRootSig.Get());

    if (recordCounters) {
        cmd->SetPipelineState(m_clearCountersPso.Get());
        cmd->SetComputeRootDescriptorTable(4, resources.DirectCountersBuffer().uav.gpu);
        cmd->Dispatch(1, 1, 1);
        resources.DirectCountersBuffer().UavBarrier(cmd);
    }

    const uint32_t rw = static_cast<uint32_t>(outputImage.desc.Width);
    const uint32_t rh = outputImage.desc.Height;
    const uint32_t maxDim = std::max({ volumeW, volumeH, volumeD, 1u });

    RaymarchConstants cb{};
    cb.renderRes[0] = rw;
    cb.renderRes[1] = rh;
    cb.maxSteps = renderParams.maxSteps;
    cb.stepLength = (1.0f / static_cast<float>(maxDim)) * std::max(renderParams.stepLengthScale, 0.1f);

    cb.volumeRes[0] = volumeW;
    cb.volumeRes[1] = volumeH;
    cb.volumeRes[2] = volumeD;
    cb.densityScale = renderParams.densityScale;

    const uint32_t bs = std::max(binding.blockSize, 1u);
    cb.blocksDim[0] = static_cast<uint32_t>(CeilDiv(volumeW, bs));
    cb.blocksDim[1] = static_cast<uint32_t>(CeilDiv(volumeH, bs));
    cb.blocksDim[2] = static_cast<uint32_t>(CeilDiv(volumeD, bs));
    cb.earlyTermination = renderParams.earlyTermination;

    camera.GetBasis(cb.cameraPos, cb.cameraRight, cb.cameraUp, cb.cameraForward);
    constexpr float kDegToRad = 3.14159265358979323846f / 180.0f;
    cb.tanHalfFovY = std::tan(camera.fovYDeg * 0.5f * kDegToRad);
    cb.aspectRatio = static_cast<float>(rw) / static_cast<float>(std::max(rh, 1u));

    cb.blockStrideBytes = binding.blockStrideBytes;
    cb.directOptFlags = recordCounters ? directOptFlags : (directOptFlags & ~16u);

    cb.backgroundColor[0] = renderParams.backgroundColor[0];
    cb.backgroundColor[1] = renderParams.backgroundColor[1];
    cb.backgroundColor[2] = renderParams.backgroundColor[2];
    cb.uvScale[0] = binding.uvScaleX;
    cb.uvScale[1] = binding.uvScaleY;

    const uint32_t psoIdx = static_cast<uint32_t>(binding.kind);
    cmd->SetPipelineState(m_raymarchPso[psoIdx].Get());
    cmd->SetComputeRoot32BitConstants(0, sizeof(RaymarchConstants) / 4, &cb, 0);
    cmd->SetComputeRootDescriptorTable(1, binding.resource->srv.gpu);
    if (binding.secondaryMetadata && binding.secondaryMetadata->IsValid()) {
        cmd->SetComputeRootDescriptorTable(2, binding.secondaryMetadata->srv.gpu);
    }
    cmd->SetComputeRootDescriptorTable(3, outputImage.uav.gpu);
    if (resources.DirectCountersBuffer().IsValid()) {
        cmd->SetComputeRootDescriptorTable(4, resources.DirectCountersBuffer().uav.gpu);
    }

    const uint32_t gx = static_cast<uint32_t>(CeilDiv(rw, 8));
    const uint32_t gy = static_cast<uint32_t>(CeilDiv(rh, 8));

    if (profiler) profiler->BeginScope(cmd, profileScope);
    cmd->Dispatch(gx, gy, 1);
    if (profiler) profiler->EndScope(cmd, profileScope);

    outputImage.UavBarrier(cmd);

    if (recordCounters && resources.DirectCountersReadback()) {
        resources.DirectCountersBuffer().UavBarrier(cmd);
        resources.DirectCountersBuffer().Transition(cmd, D3D12_RESOURCE_STATE_COPY_SOURCE);
        const uint64_t dstOff = static_cast<uint64_t>(frameSlot % kFrameCount) * ResourceManager::kDirectCounterCount * sizeof(uint32_t);
        cmd->CopyBufferRegion(
            resources.DirectCountersReadback().Get(), dstOff,
            resources.DirectCountersBuffer().resource.Get(), 0,
            ResourceManager::kDirectCounterCount * sizeof(uint32_t));
    }
}

void VolumeRenderer::CollectDirectStats(ResourceManager& resources, uint32_t completedSlot) {
    if (!resources.DirectCountersReadback()) return;
    const uint32_t* mapped = nullptr;
    const SIZE_T bytes = ResourceManager::kDirectCounterCount * sizeof(uint32_t) * kFrameCount;
    D3D12_RANGE rr{ 0, bytes };
    if (SUCCEEDED(resources.DirectCountersReadback()->Map(0, &rr, reinterpret_cast<void**>(const_cast<uint32_t**>(&mapped))))) {
        const uint32_t* c = mapped + (completedSlot % kFrameCount) * ResourceManager::kDirectCounterCount;
        m_directStats.valid = (c[0] + c[1] > 0);
        m_directStats.fastPathHits = c[0];
        m_directStats.slowPathHits = c[1];
        m_directStats.blockCacheHits = c[2];
        m_directStats.totalLookups = c[3];
        D3D12_RANGE wr{ 0, 0 };
        resources.DirectCountersReadback()->Unmap(0, &wr);
    }
}

void VolumeRenderer::RenderSlice(
    ID3D12GraphicsCommandList* cmd,
    const SampleBinding& binding,
    GpuResource& referenceSourceVolume,
    GpuResource& outputSliceImage,
    uint32_t volumeW, uint32_t volumeH, uint32_t volumeD,
    const RenderParams& renderParams)
{
    if (!binding.resource || !binding.resource->IsValid() || !outputSliceImage.IsValid()) return;

    binding.resource->Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    if (binding.secondaryMetadata && binding.secondaryMetadata->IsValid()) {
        binding.secondaryMetadata->Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }
    referenceSourceVolume.Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    outputSliceImage.Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    const uint32_t rw = static_cast<uint32_t>(outputSliceImage.desc.Width);
    const uint32_t rh = outputSliceImage.desc.Height;
    const uint32_t bs = std::max(binding.blockSize, 1u);

    SliceConstants cb{};
    cb.renderRes[0] = rw;
    cb.renderRes[1] = rh;
    cb.sliceAxis = static_cast<uint32_t>(renderParams.sliceAxis);
    cb.slicePosition = std::clamp(renderParams.slicePosition, 0.0f, 1.0f);
    cb.volumeRes[0] = volumeW;
    cb.volumeRes[1] = volumeH;
    cb.volumeRes[2] = volumeD;
    cb.channelMode = static_cast<uint32_t>(renderParams.sliceChannel);
    cb.blocksDim[0] = static_cast<uint32_t>(CeilDiv(volumeW, bs));
    cb.blocksDim[1] = static_cast<uint32_t>(CeilDiv(volumeH, bs));
    cb.blocksDim[2] = static_cast<uint32_t>(CeilDiv(volumeD, bs));
    cb.errorGain = renderParams.errorGain;
    cb.uvScale[0] = binding.uvScaleX;
    cb.uvScale[1] = binding.uvScaleY;
    cb.blockStrideBytes = binding.blockStrideBytes;

    const uint32_t psoIdx = static_cast<uint32_t>(binding.kind);
    cmd->SetComputeRootSignature(m_sliceRootSig.Get());
    cmd->SetPipelineState(m_slicePso[psoIdx].Get());
    cmd->SetComputeRoot32BitConstants(0, sizeof(SliceConstants) / 4, &cb, 0);
    cmd->SetComputeRootDescriptorTable(1, binding.resource->srv.gpu);
    cmd->SetComputeRootDescriptorTable(2, referenceSourceVolume.srv.gpu);
    if (binding.secondaryMetadata && binding.secondaryMetadata->IsValid()) {
        cmd->SetComputeRootDescriptorTable(3, binding.secondaryMetadata->srv.gpu);
    }
    cmd->SetComputeRootDescriptorTable(4, outputSliceImage.uav.gpu);

    cmd->Dispatch(static_cast<uint32_t>(CeilDiv(rw, 8)), static_cast<uint32_t>(CeilDiv(rh, 8)), 1);
    outputSliceImage.UavBarrier(cmd);
}

SamplingBenchmarkResult VolumeRenderer::RunSamplingBenchmark(
    DX12Context& ctx,
    ResourceManager& resources,
    CompressionManager& compression,
    const CodecParams& codecParams,
    GPUProfiler& profiler,
    uint32_t samplesPerThread,
    uint32_t numGroups)
{
    SamplingBenchmarkResult result{};
    std::string err;
    if (!resources.EnsureSamplingBenchmarkResources(err)) return result;

    const auto origCfg = resources.GetConfig();
    const uint32_t W = origCfg.width, H = origCfg.height, D = origCfg.depth;
    numGroups = std::min(numGroups, 4096u);
    result.sampleCount = numGroups * 64u * samplesPerThread;

    auto runSingleTarget = [&](const SampleBinding& binding, ProfileScope scope, uint32_t optMask, uint32_t& outChecksum, double& outMs) {
        auto* cmd = ctx.BeginSingleTimeCommands();
        const uint32_t slot = profiler.BeginFrame(cmd, 0, origCfg.mode, origCfg.decodeMethod);

        binding.resource->Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        if (binding.secondaryMetadata && binding.secondaryMetadata->IsValid()) {
            binding.secondaryMetadata->Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        }
        resources.SamplingBenchBuffer().Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

        const uint32_t bs = std::max(binding.blockSize, 1u);
        SamplingBenchConstants cb{};
        cb.volumeRes[0] = W; cb.volumeRes[1] = H; cb.volumeRes[2] = D;
        cb.samplesPerThread = samplesPerThread;
        cb.blocksDim[0] = static_cast<uint32_t>(CeilDiv(W, bs));
        cb.blocksDim[1] = static_cast<uint32_t>(CeilDiv(H, bs));
        cb.blocksDim[2] = static_cast<uint32_t>(CeilDiv(D, bs));
        cb.seed = 424242u;
        cb.uvScale[0] = binding.uvScaleX;
        cb.uvScale[1] = binding.uvScaleY;
        cb.totalGroups = numGroups;
        cb.blockStrideBytes = binding.blockStrideBytes;
        cb.directOptFlags = optMask & ~16u;

        cmd->SetComputeRootSignature(m_benchRootSig.Get());
        cmd->SetPipelineState(m_benchPso[static_cast<uint32_t>(binding.kind)].Get());
        cmd->SetComputeRoot32BitConstants(0, sizeof(SamplingBenchConstants) / 4, &cb, 0);
        cmd->SetComputeRootDescriptorTable(1, binding.resource->srv.gpu);
        if (binding.secondaryMetadata && binding.secondaryMetadata->IsValid()) {
            cmd->SetComputeRootDescriptorTable(2, binding.secondaryMetadata->srv.gpu);
        }
        cmd->SetComputeRootDescriptorTable(3, resources.SamplingBenchBuffer().uav.gpu);

        cmd->Dispatch(numGroups, 1, 1);
        resources.SamplingBenchBuffer().UavBarrier(cmd);

        profiler.BeginScope(cmd, scope);
        cmd->Dispatch(numGroups, 1, 1);
        profiler.EndScope(cmd, scope);
        resources.SamplingBenchBuffer().UavBarrier(cmd);

        resources.SamplingBenchBuffer().Transition(cmd, D3D12_RESOURCE_STATE_COPY_SOURCE);
        cmd->CopyBufferRegion(
            resources.SamplingBenchReadback().Get(), 0,
            resources.SamplingBenchBuffer().resource.Get(), 0,
            static_cast<uint64_t>(numGroups) * sizeof(uint32_t));

        profiler.EndFrame(cmd);
        const uint64_t fv = ctx.EndAndSubmitCommands(cmd);
        profiler.MarkSubmitted(slot, fv);
        ctx.WaitForFenceValue(fv);
        profiler.CollectCompleted(fv);

        outMs = profiler.GetLatestFrame().scopeMs[static_cast<size_t>(scope)].value_or(0.0);

        const uint32_t* ptr = nullptr;
        D3D12_RANGE rr{ 0, static_cast<SIZE_T>(numGroups * sizeof(uint32_t)) };
        if (SUCCEEDED(resources.SamplingBenchReadback()->Map(0, &rr, reinterpret_cast<void**>(const_cast<uint32_t**>(&ptr))))) {
            uint32_t acc = 0;
            for (uint32_t i = 0; i < numGroups; ++i) acc ^= ptr[i];
            outChecksum = acc;
            D3D12_RANGE wr{ 0, 0 };
            resources.SamplingBenchReadback()->Unmap(0, &wr);
        }
    };

    // 1. Uncompressed SourceVolume
    {
        SampleBinding b{ &resources.SourceVolume(), nullptr, VolumeSampleKind::Texture3D, 1.0f, 1.0f, 4, 32 };
        runSingleTarget(b, ProfileScope::SamplingBenchUncompressed, 0u, result.checksumUncompressed, result.uncompressedMs);
    }

    // 2. BC7 HW (if allocated)
    if (resources.BC7Volume().IsValid()) {
        auto b = compression.GetCompressedSampleBinding(resources, CompressionMode::M1_BC7_HW);
        runSingleTarget(b, ProfileScope::SamplingBenchBC7HW, 0u, result.checksumBc7Hw, result.bc7HwMs);
    } else {
        result.bc7HwMs = -1.0;
    }

    // 3. Active compressed direct sampling target (M4, M5, or M6..M12 Direct)
    if (codecParams.mode != CompressionMode::M0_Baseline) {
        auto b = compression.GetCompressedSampleBinding(resources, codecParams);
        if (b.resource && b.resource->IsValid()) {
            result.activeModeLabel = CompressionModeName(codecParams.mode);
            runSingleTarget(b, ProfileScope::SamplingBenchVBC3DDirect, codecParams.directOpt.PackBitmask(),
                            result.checksumActiveDirect, result.activeDirectMs);
            if (codecParams.mode == CompressionMode::M4_VBC3D_Direct || codecParams.mode == CompressionMode::M5_VBC3D_DirectOpt) {
                result.vbc3dDirectMs = result.activeDirectMs;
                result.checksumVbc3dDirect = result.checksumActiveDirect;
            }
        }
    }

    result.valid = true;
    return result;
}

} // namespace rvc
