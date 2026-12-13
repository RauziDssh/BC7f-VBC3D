#pragma once

#include "Common.h"
#include "DX12Context.h"
#include "ResourceManager.h"
#include "CompressionManager.h"
#include "GPUProfiler.h"

namespace rvc {

class QualityEvaluator {
public:
    static constexpr uint32_t kSampleKindCount = static_cast<uint32_t>(VolumeSampleKind::Count);

    void Initialize(DX12Context* ctx);
    void Shutdown();

    void EvaluateVolume(
        ID3D12GraphicsCommandList* cmd,
        ResourceManager& resources,
        const SampleBinding& compressedBinding,
        uint32_t frameSlot,
        bool enableTemporal,
        GPUProfiler* profiler = nullptr,
        const TileDispatchInfo* tile = nullptr);

    void EvaluateImage(
        ID3D12GraphicsCommandList* cmd,
        ResourceManager& resources,
        uint32_t frameSlot,
        float errorGain,
        bool heatmapMode);

    void SaveTemporalHistory(
        ID3D12GraphicsCommandList* cmd,
        ResourceManager& resources);

    void CollectResults(
        ResourceManager& resources,
        uint32_t completedSlot,
        bool evaluateImageValid,
        bool temporalValid);

    bool ReadRawVolumeAccum(
        ResourceManager& resources,
        uint32_t completedSlot,
        double& outSumSq,
        double& outSumAlphaSq,
        double& outNonEmptySumSq,
        double& outNonEmptyCount,
        double& outCount) const;

    const QualityMetrics& GetLatestMetrics() const { return m_metrics; }
    void ResetMetrics() { m_metrics = QualityMetrics{}; m_hasTemporalHistory = false; }
    bool HasTemporalHistory() const { return m_hasTemporalHistory; }

private:
    struct ErrorAccumCPU {
        float sumAbs;
        float sumSq;
        float sumAlphaSq;
        float maxErr;
        float sumTempAbs;
        float maxTempErr;
        float count;
        float nonEmptySumSq;
        float nonEmptyCount;
        float pad0;
        float pad1;
        float pad2;
    };
    static_assert(sizeof(ErrorAccumCPU) == ResourceManager::kErrorAccumStride);

    ComPtr<ID3D12RootSignature> m_evalVolRootSig;
    ComPtr<ID3D12PipelineState> m_evalVolPso[kSampleKindCount];

    ComPtr<ID3D12RootSignature> m_evalImgRootSig;
    ComPtr<ID3D12PipelineState> m_evalImgPso;

    ComPtr<ID3D12RootSignature> m_reduceRootSig;
    ComPtr<ID3D12PipelineState> m_reducePso;

    QualityMetrics m_metrics{};
    bool m_hasTemporalHistory = false;
};

} // namespace rvc
