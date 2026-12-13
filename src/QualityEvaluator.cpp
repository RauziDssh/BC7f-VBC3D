#include "QualityEvaluator.h"
#include <limits>

namespace rvc {

namespace {

static constexpr const char* kEvalSampleSuffix[static_cast<size_t>(VolumeSampleKind::Count)] = {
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

struct EvalConstants {
    uint32_t volumeRes[3];
    uint32_t enableTemporal;

    uint32_t blocksDim[3];
    float    errorGain;

    uint32_t renderRes[2];
    uint32_t heatmapMode;
    uint32_t blockStrideBytes;

    float    uvScale[2];
    float    pad1[2];

    uint32_t tileVoxelOffset[3];
    uint32_t padTile0;
    uint32_t fullVolumeRes[3];
    uint32_t padTile1;
};
static_assert(sizeof(EvalConstants) == 96);

struct ReduceConstants {
    uint32_t elementCount;
    uint32_t pad[3];
};
static_assert(sizeof(ReduceConstants) == 16);

} // namespace

void QualityEvaluator::Initialize(DX12Context* ctx) {
    D3D12_STATIC_SAMPLER_DESC sampler{};
    sampler.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
    sampler.AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    sampler.AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    sampler.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    sampler.MaxAnisotropy = 1;
    sampler.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
    sampler.MaxLOD = D3D12_FLOAT32_MAX;
    sampler.ShaderRegister = 0;
    sampler.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    // 1. Volume Error Eval Root Sig: b0, t0, t1, t2, t3, t6 (adaptive meta), u0 (partials)
    {
        D3D12_DESCRIPTOR_RANGE rT0{ D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
        D3D12_DESCRIPTOR_RANGE rT1{ D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 1, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
        D3D12_DESCRIPTOR_RANGE rT2{ D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 2, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
        D3D12_DESCRIPTOR_RANGE rT3{ D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 3, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
        D3D12_DESCRIPTOR_RANGE rT6{ D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 6, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
        D3D12_DESCRIPTOR_RANGE rU0{ D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };

        D3D12_ROOT_PARAMETER params[7]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[0].Constants.ShaderRegister = 0;
        params[0].Constants.Num32BitValues = sizeof(EvalConstants) / 4;
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        auto setTable = [&](int idx, const D3D12_DESCRIPTOR_RANGE* range) {
            params[idx].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            params[idx].DescriptorTable.NumDescriptorRanges = 1;
            params[idx].DescriptorTable.pDescriptorRanges = range;
            params[idx].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        };
        setTable(1, &rT0);
        setTable(2, &rT1);
        setTable(3, &rT2);
        setTable(4, &rT3);
        setTable(5, &rT6);
        setTable(6, &rU0);

        D3D12_ROOT_SIGNATURE_DESC rsDesc{};
        rsDesc.NumParameters = _countof(params);
        rsDesc.pParameters = params;
        rsDesc.NumStaticSamplers = 1;
        rsDesc.pStaticSamplers = &sampler;

        m_evalVolRootSig = ctx->CreateRootSignature(rsDesc);
        for (uint32_t i = 0; i < kSampleKindCount; ++i) {
            m_evalVolPso[i] = ctx->CreateComputePSO(
                m_evalVolRootSig.Get(),
                std::string("EvalVolumeError_") + kEvalSampleSuffix[i] + "_CS.cso");
        }
    }

    // 2. Image Diff Eval Root Sig: b0, t4, t5, u0, u1
    {
        D3D12_DESCRIPTOR_RANGE rT4{ D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 4, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
        D3D12_DESCRIPTOR_RANGE rT5{ D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 5, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
        D3D12_DESCRIPTOR_RANGE rU0{ D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
        D3D12_DESCRIPTOR_RANGE rU1{ D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 1, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };

        D3D12_ROOT_PARAMETER params[5]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[0].Constants.ShaderRegister = 0;
        params[0].Constants.Num32BitValues = sizeof(EvalConstants) / 4;
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        auto setTable = [&](int idx, const D3D12_DESCRIPTOR_RANGE* range) {
            params[idx].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            params[idx].DescriptorTable.NumDescriptorRanges = 1;
            params[idx].DescriptorTable.pDescriptorRanges = range;
            params[idx].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        };
        setTable(1, &rT4);
        setTable(2, &rT5);
        setTable(3, &rU0);
        setTable(4, &rU1);

        D3D12_ROOT_SIGNATURE_DESC rsDesc{};
        rsDesc.NumParameters = _countof(params);
        rsDesc.pParameters = params;

        m_evalImgRootSig = ctx->CreateRootSignature(rsDesc);
        m_evalImgPso = ctx->CreateComputePSO(m_evalImgRootSig.Get(), "EvalImageDiff_CS.cso");
    }

    // 3. Final Reduction Root Sig: b0, t0, u0
    {
        D3D12_DESCRIPTOR_RANGE rT0{ D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
        D3D12_DESCRIPTOR_RANGE rU0{ D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };

        D3D12_ROOT_PARAMETER params[3]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[0].Constants.ShaderRegister = 0;
        params[0].Constants.Num32BitValues = sizeof(ReduceConstants) / 4;
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[1].DescriptorTable.NumDescriptorRanges = 1;
        params[1].DescriptorTable.pDescriptorRanges = &rT0;
        params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[2].DescriptorTable.NumDescriptorRanges = 1;
        params[2].DescriptorTable.pDescriptorRanges = &rU0;
        params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        D3D12_ROOT_SIGNATURE_DESC rsDesc{};
        rsDesc.NumParameters = _countof(params);
        rsDesc.pParameters = params;

        m_reduceRootSig = ctx->CreateRootSignature(rsDesc);
        m_reducePso = ctx->CreateComputePSO(m_reduceRootSig.Get(), "ErrorReduction_CS.cso");
    }
}

void QualityEvaluator::Shutdown() {
    m_reducePso.Reset();
    m_reduceRootSig.Reset();
    m_evalImgPso.Reset();
    m_evalImgRootSig.Reset();
    for (uint32_t i = 0; i < kSampleKindCount; ++i) m_evalVolPso[i].Reset();
    m_evalVolRootSig.Reset();
}

void QualityEvaluator::EvaluateVolume(
    ID3D12GraphicsCommandList* cmd,
    ResourceManager& resources,
    const SampleBinding& compressedBinding,
    uint32_t frameSlot,
    bool enableTemporal,
    GPUProfiler* profiler,
    const TileDispatchInfo* tile)
{
    if (!resources.ErrorPartialBuffer().IsValid() || !compressedBinding.resource || !compressedBinding.resource->IsValid())
        return;

    const auto& cfg = resources.GetConfig();
    const bool canTemporal = enableTemporal && m_hasTemporalHistory &&
                             resources.PrevSourceVolume().IsValid() && resources.PrevDecodedVolume().IsValid();

    compressedBinding.resource->Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    if (compressedBinding.secondaryMetadata && compressedBinding.secondaryMetadata->IsValid()) {
        compressedBinding.secondaryMetadata->Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }
    resources.SourceVolume().Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    if (canTemporal) {
        resources.PrevSourceVolume().Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        resources.PrevDecodedVolume().Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    }
    resources.ErrorPartialBuffer().Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    const uint32_t gx = static_cast<uint32_t>(CeilDiv(cfg.width, 8));
    const uint32_t gy = static_cast<uint32_t>(CeilDiv(cfg.height, 8));
    const uint32_t gz = static_cast<uint32_t>(CeilDiv(cfg.depth, 4));
    const uint32_t totalGroups = gx * gy * gz;
    const uint32_t bs = std::max(compressedBinding.blockSize, 1u);

    const uint32_t fullW = (tile && tile->fullDim[0] > 0) ? tile->fullDim[0] : cfg.width;
    const uint32_t fullH = (tile && tile->fullDim[1] > 0) ? tile->fullDim[1] : cfg.height;
    const uint32_t fullD = (tile && tile->fullDim[2] > 0) ? tile->fullDim[2] : cfg.depth;

    EvalConstants cb{};
    cb.volumeRes[0] = cfg.width;
    cb.volumeRes[1] = cfg.height;
    cb.volumeRes[2] = cfg.depth;
    cb.enableTemporal = canTemporal ? 1u : 0u;
    cb.blocksDim[0] = static_cast<uint32_t>(CeilDiv(fullW, bs));
    cb.blocksDim[1] = static_cast<uint32_t>(CeilDiv(fullH, bs));
    cb.blocksDim[2] = static_cast<uint32_t>(CeilDiv(fullD, bs));
    cb.blockStrideBytes = compressedBinding.blockStrideBytes;
    cb.uvScale[0] = compressedBinding.uvScaleX;
    cb.uvScale[1] = compressedBinding.uvScaleY;
    if (tile) {
        cb.tileVoxelOffset[0] = tile->offset[0];
        cb.tileVoxelOffset[1] = tile->offset[1];
        cb.tileVoxelOffset[2] = tile->offset[2];
        cb.fullVolumeRes[0]   = tile->fullDim[0];
        cb.fullVolumeRes[1]   = tile->fullDim[1];
        cb.fullVolumeRes[2]   = tile->fullDim[2];
    }

    cmd->SetComputeRootSignature(m_evalVolRootSig.Get());
    cmd->SetPipelineState(m_evalVolPso[static_cast<uint32_t>(compressedBinding.kind)].Get());
    cmd->SetComputeRoot32BitConstants(0, sizeof(EvalConstants) / 4, &cb, 0);
    cmd->SetComputeRootDescriptorTable(1, compressedBinding.resource->srv.gpu);
    cmd->SetComputeRootDescriptorTable(2, resources.SourceVolume().srv.gpu);
    cmd->SetComputeRootDescriptorTable(3, canTemporal ? resources.PrevSourceVolume().srv.gpu : resources.SourceVolume().srv.gpu);
    cmd->SetComputeRootDescriptorTable(4, canTemporal ? resources.PrevDecodedVolume().srv.gpu : resources.SourceVolume().srv.gpu);
    if (compressedBinding.secondaryMetadata && compressedBinding.secondaryMetadata->IsValid()) {
        cmd->SetComputeRootDescriptorTable(5, compressedBinding.secondaryMetadata->srv.gpu);
    }
    cmd->SetComputeRootDescriptorTable(6, resources.ErrorPartialBuffer().uav.gpu);

    if (profiler) profiler->BeginScope(cmd, ProfileScope::QualityEvaluation);
    cmd->Dispatch(gx, gy, gz);
    resources.ErrorPartialBuffer().UavBarrier(cmd);

    resources.ErrorPartialBuffer().Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    resources.ErrorResultBuffer().Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    ReduceConstants rcb{};
    rcb.elementCount = totalGroups;
    cmd->SetComputeRootSignature(m_reduceRootSig.Get());
    cmd->SetPipelineState(m_reducePso.Get());
    cmd->SetComputeRoot32BitConstants(0, sizeof(ReduceConstants) / 4, &rcb, 0);
    cmd->SetComputeRootDescriptorTable(1, resources.ErrorPartialBuffer().srv.gpu);
    cmd->SetComputeRootDescriptorTable(2, resources.ErrorResultBuffer().uav.gpu);
    cmd->Dispatch(1, 1, 1);
    if (profiler) profiler->EndScope(cmd, ProfileScope::QualityEvaluation);

    resources.ErrorResultBuffer().UavBarrier(cmd);

    resources.ErrorResultBuffer().Transition(cmd, D3D12_RESOURCE_STATE_COPY_SOURCE);
    const uint64_t dstOffset = static_cast<uint64_t>(frameSlot % kFrameCount) * sizeof(ErrorAccumCPU);
    cmd->CopyBufferRegion(
        resources.ErrorReadbackBuffer().Get(), dstOffset,
        resources.ErrorResultBuffer().resource.Get(), 0,
        sizeof(ErrorAccumCPU));
}

void QualityEvaluator::EvaluateImage(
    ID3D12GraphicsCommandList* cmd,
    ResourceManager& resources,
    uint32_t frameSlot,
    float errorGain,
    bool heatmapMode)
{
    if (!resources.BaselineImage().IsValid() || !resources.CompressedImage().IsValid() ||
        !resources.DifferenceImage().IsValid() || !resources.ImageErrorPartialBuffer().IsValid()) {
        return;
    }

    const uint32_t rw = static_cast<uint32_t>(resources.BaselineImage().desc.Width);
    const uint32_t rh = resources.BaselineImage().desc.Height;
    const uint32_t gx = static_cast<uint32_t>(CeilDiv(rw, 16));
    const uint32_t gy = static_cast<uint32_t>(CeilDiv(rh, 16));

    resources.BaselineImage().Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    resources.CompressedImage().Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    resources.DifferenceImage().Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    resources.ImageErrorPartialBuffer().Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    EvalConstants cb{};
    cb.renderRes[0] = rw;
    cb.renderRes[1] = rh;
    cb.errorGain = std::clamp(errorGain, 1.0f, 50.0f);
    cb.heatmapMode = heatmapMode ? 1u : 0u;

    cmd->SetComputeRootSignature(m_evalImgRootSig.Get());
    cmd->SetPipelineState(m_evalImgPso.Get());
    cmd->SetComputeRoot32BitConstants(0, sizeof(EvalConstants) / 4, &cb, 0);
    cmd->SetComputeRootDescriptorTable(1, resources.BaselineImage().srv.gpu);
    cmd->SetComputeRootDescriptorTable(2, resources.CompressedImage().srv.gpu);
    cmd->SetComputeRootDescriptorTable(3, resources.ImageErrorPartialBuffer().uav.gpu);
    cmd->SetComputeRootDescriptorTable(4, resources.DifferenceImage().uav.gpu);

    cmd->Dispatch(gx, gy, 1);
    resources.DifferenceImage().UavBarrier(cmd);
    resources.ImageErrorPartialBuffer().UavBarrier(cmd);

    resources.ImageErrorPartialBuffer().Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    resources.ImageErrorResultBuffer().Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    ReduceConstants rcb{};
    rcb.elementCount = gx * gy;
    cmd->SetComputeRootSignature(m_reduceRootSig.Get());
    cmd->SetPipelineState(m_reducePso.Get());
    cmd->SetComputeRoot32BitConstants(0, sizeof(ReduceConstants) / 4, &rcb, 0);
    cmd->SetComputeRootDescriptorTable(1, resources.ImageErrorPartialBuffer().srv.gpu);
    cmd->SetComputeRootDescriptorTable(2, resources.ImageErrorResultBuffer().uav.gpu);
    cmd->Dispatch(1, 1, 1);
    resources.ImageErrorResultBuffer().UavBarrier(cmd);

    resources.ImageErrorResultBuffer().Transition(cmd, D3D12_RESOURCE_STATE_COPY_SOURCE);
    const uint64_t dstOffset = static_cast<uint64_t>(frameSlot % kFrameCount) * sizeof(ErrorAccumCPU);
    cmd->CopyBufferRegion(
        resources.ImageErrorReadbackBuffer().Get(), dstOffset,
        resources.ImageErrorResultBuffer().resource.Get(), 0,
        sizeof(ErrorAccumCPU));
}

void QualityEvaluator::SaveTemporalHistory(ID3D12GraphicsCommandList* cmd, ResourceManager& resources) {
    if (!resources.PrevSourceVolume().IsValid() || !resources.PrevDecodedVolume().IsValid() ||
        !resources.DecodedVolume().IsValid()) {
        m_hasTemporalHistory = false;
        return;
    }
    resources.SourceVolume().Transition(cmd, D3D12_RESOURCE_STATE_COPY_SOURCE);
    resources.PrevSourceVolume().Transition(cmd, D3D12_RESOURCE_STATE_COPY_DEST);
    cmd->CopyResource(resources.PrevSourceVolume().resource.Get(), resources.SourceVolume().resource.Get());

    resources.DecodedVolume().Transition(cmd, D3D12_RESOURCE_STATE_COPY_SOURCE);
    resources.PrevDecodedVolume().Transition(cmd, D3D12_RESOURCE_STATE_COPY_DEST);
    cmd->CopyResource(resources.PrevDecodedVolume().resource.Get(), resources.DecodedVolume().resource.Get());
    m_hasTemporalHistory = true;
}

void QualityEvaluator::CollectResults(
    ResourceManager& resources,
    uint32_t completedSlot,
    bool evaluateImageValid,
    bool temporalValid)
{
    const uint32_t slot = completedSlot % kFrameCount;

    if (resources.ErrorReadbackBuffer()) {
        const ErrorAccumCPU* mapped = nullptr;
        D3D12_RANGE rr{ 0, sizeof(ErrorAccumCPU) * kFrameCount };
        if (SUCCEEDED(resources.ErrorReadbackBuffer()->Map(0, &rr, reinterpret_cast<void**>(const_cast<ErrorAccumCPU**>(&mapped))))) {
            const ErrorAccumCPU a = mapped[slot];
            D3D12_RANGE wr{ 0, 0 };
            resources.ErrorReadbackBuffer()->Unmap(0, &wr);

            if (a.count > 0.0f) {
                const double invN = 1.0 / static_cast<double>(a.count);
                m_metrics.valid = true;
                m_metrics.mae = static_cast<double>(a.sumAbs) * invN;
                m_metrics.mse = static_cast<double>(a.sumSq) * invN;
                m_metrics.rmse = std::sqrt(std::max(0.0, m_metrics.mse));
                m_metrics.psnr = (m_metrics.mse <= 0.0)
                    ? std::numeric_limits<double>::infinity()
                    : (10.0 * std::log10(1.0 / m_metrics.mse));
                m_metrics.maxError = static_cast<double>(a.maxErr);

                const double alphaMse = static_cast<double>(a.sumAlphaSq) * invN;
                m_metrics.alphaRmse = std::sqrt(std::max(0.0, alphaMse));
                m_metrics.densityPsnr = (alphaMse <= 0.0)
                    ? std::numeric_limits<double>::infinity()
                    : (10.0 * std::log10(1.0 / alphaMse));

                m_metrics.nonEmptyVoxelCount = static_cast<uint64_t>(a.nonEmptyCount);
                if (a.nonEmptyCount > 0.0f) {
                    const double neMse = static_cast<double>(a.nonEmptySumSq) / static_cast<double>(a.nonEmptyCount);
                    m_metrics.nonEmptyRmse = std::sqrt(std::max(0.0, neMse));
                    m_metrics.nonEmptyPsnr = (neMse <= 0.0)
                        ? std::numeric_limits<double>::infinity()
                        : (10.0 * std::log10(1.0 / neMse));
                } else {
                    m_metrics.nonEmptyRmse = 0.0;
                    m_metrics.nonEmptyPsnr = std::numeric_limits<double>::infinity();
                }

                m_metrics.temporalValid = temporalValid;
                if (temporalValid) {
                    m_metrics.temporalMae = static_cast<double>(a.sumTempAbs) * invN;
                    m_metrics.temporalMax = static_cast<double>(a.maxTempErr);
                }
            }
        }
    }

    if (evaluateImageValid && resources.ImageErrorReadbackBuffer()) {
        const ErrorAccumCPU* mapped = nullptr;
        D3D12_RANGE rr{ 0, sizeof(ErrorAccumCPU) * kFrameCount };
        if (SUCCEEDED(resources.ImageErrorReadbackBuffer()->Map(0, &rr, reinterpret_cast<void**>(const_cast<ErrorAccumCPU**>(&mapped))))) {
            const ErrorAccumCPU a = mapped[slot];
            D3D12_RANGE wr{ 0, 0 };
            resources.ImageErrorReadbackBuffer()->Unmap(0, &wr);

            if (a.count > 0.0f) {
                const double invN = 1.0 / static_cast<double>(a.count);
                const double mse = static_cast<double>(a.sumSq) * invN;
                m_metrics.imageValid = true;
                m_metrics.imageMae = static_cast<double>(a.sumAbs) * invN;
                m_metrics.imageRmse = std::sqrt(std::max(0.0, mse));
                m_metrics.imagePsnr = (mse <= 0.0)
                    ? std::numeric_limits<double>::infinity()
                    : (10.0 * std::log10(1.0 / mse));
                m_metrics.imageMaxError = static_cast<double>(a.maxErr);
            }
        }
    } else {
        m_metrics.imageValid = false;
    }
}

bool QualityEvaluator::ReadRawVolumeAccum(
    ResourceManager& resources,
    uint32_t completedSlot,
    double& outSumSq,
    double& outSumAlphaSq,
    double& outNonEmptySumSq,
    double& outNonEmptyCount,
    double& outCount) const
{
    if (!resources.ErrorReadbackBuffer()) return false;
    const uint32_t slot = completedSlot % kFrameCount;
    const ErrorAccumCPU* mapped = nullptr;
    D3D12_RANGE rr{ 0, sizeof(ErrorAccumCPU) * kFrameCount };
    if (FAILED(resources.ErrorReadbackBuffer()->Map(0, &rr, reinterpret_cast<void**>(const_cast<ErrorAccumCPU**>(&mapped))))) {
        return false;
    }
    const ErrorAccumCPU a = mapped[slot];
    D3D12_RANGE wr{ 0, 0 };
    resources.ErrorReadbackBuffer()->Unmap(0, &wr);

    outSumSq = static_cast<double>(a.sumSq);
    outSumAlphaSq = static_cast<double>(a.sumAlphaSq);
    outNonEmptySumSq = static_cast<double>(a.nonEmptySumSq);
    outNonEmptyCount = static_cast<double>(a.nonEmptyCount);
    outCount = static_cast<double>(a.count);
    return a.count > 0.0f;
}

} // namespace rvc
