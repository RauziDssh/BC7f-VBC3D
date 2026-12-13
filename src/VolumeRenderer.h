#pragma once

#include "Common.h"
#include "DX12Context.h"
#include "ResourceManager.h"
#include "CompressionManager.h"
#include "GPUProfiler.h"

namespace rvc {

class VolumeRenderer {
public:
    static constexpr uint32_t kSampleKindCount = static_cast<uint32_t>(VolumeSampleKind::Count);

    void Initialize(DX12Context* ctx);
    void Shutdown();

    void RenderRaymarch(
        ID3D12GraphicsCommandList* cmd,
        ResourceManager& resources,
        const SampleBinding& binding,
        GpuResource& outputImage,
        uint32_t volumeW, uint32_t volumeH, uint32_t volumeD,
        const RenderParams& renderParams,
        const CameraState& camera,
        uint32_t directOptFlags = 7u,
        uint32_t frameSlot = 0,
        GPUProfiler* profiler = nullptr,
        ProfileScope profileScope = ProfileScope::BaselineRender);

    void CollectDirectStats(ResourceManager& resources, uint32_t completedSlot);
    const DirectDecodeStats& GetLatestDirectStats() const { return m_directStats; }
    void ResetDirectStats() { m_directStats = DirectDecodeStats{}; }

    void RenderSlice(
        ID3D12GraphicsCommandList* cmd,
        const SampleBinding& binding,
        GpuResource& referenceSourceVolume,
        GpuResource& outputSliceImage,
        uint32_t volumeW, uint32_t volumeH, uint32_t volumeD,
        const RenderParams& renderParams);

    SamplingBenchmarkResult RunSamplingBenchmark(
        DX12Context& ctx,
        ResourceManager& resources,
        CompressionManager& compression,
        const CodecParams& codecParams,
        GPUProfiler& profiler,
        uint32_t samplesPerThread = 256,
        uint32_t numGroups = 1024);

private:
    static D3D12_STATIC_SAMPLER_DESC MakeLinearClampSampler(UINT shaderRegister = 0);

    ComPtr<ID3D12RootSignature> m_raymarchRootSig;
    ComPtr<ID3D12PipelineState> m_raymarchPso[kSampleKindCount];
    ComPtr<ID3D12PipelineState> m_clearCountersPso;

    ComPtr<ID3D12RootSignature> m_sliceRootSig;
    ComPtr<ID3D12PipelineState> m_slicePso[kSampleKindCount];

    ComPtr<ID3D12RootSignature> m_benchRootSig;
    ComPtr<ID3D12PipelineState> m_benchPso[kSampleKindCount];

    DirectDecodeStats m_directStats{};
};

} // namespace rvc
