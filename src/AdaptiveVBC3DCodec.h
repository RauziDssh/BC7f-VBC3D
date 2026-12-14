#pragma once

#include "Common.h"
#include "DX12Context.h"
#include "ResourceManager.h"
#include "GPUProfiler.h"

namespace rvc {

// Independent codec module for M12: Adaptive & Sparse 8^3 Variable-Length GPU Pipeline
class AdaptiveVBC3DCodec {
public:
    void Initialize(DX12Context* ctx);
    void Shutdown();

    // Runs full GPU pipeline: ClearStats -> Classify -> PrefixSum -> Pack -> CopyStatsToReadback
    void Encode(
        ID3D12GraphicsCommandList* cmd,
        ResourceManager& resources,
        const CodecParams& params,
        uint32_t frameSlot,
        GPUProfiler* profiler = nullptr);

    // Tiled streaming GPU encode into external global metadata & payload buffers (for 2048^3)
    void EncodeTile(
        ID3D12GraphicsCommandList* cmd,
        ResourceManager& tileResources,
        GpuResource& globalMetadata,
        GpuResource& globalPayload,
        const CodecParams& params,
        uint32_t frameSlot,
        const TileDispatchInfo& tile,
        GPUProfiler* profiler = nullptr);

    // Optional Software Decode -> DecodedVolume RGBA8 Texture3D
    void Decode(
        ID3D12GraphicsCommandList* cmd,
        ResourceManager& resources,
        GPUProfiler* profiler = nullptr);

    // Non-blocking readback of 64-byte stats/histogram from completed frameSlot
    void CollectStats(ResourceManager& resources, uint32_t completedSlot);
    const AdaptiveStats& GetLatestStats() const { return m_stats; }
    void ResetStats() { m_stats = AdaptiveStats{}; }

private:
    ComPtr<ID3D12RootSignature> m_rootSig;
    ComPtr<ID3D12PipelineState> m_clearStatsPso;
    ComPtr<ID3D12PipelineState> m_classifyPso;
    ComPtr<ID3D12PipelineState> m_scanGroupsPso;
    ComPtr<ID3D12PipelineState> m_scanGroupSumsPso;
    ComPtr<ID3D12PipelineState> m_addGroupOffsetsPso;
    ComPtr<ID3D12PipelineState> m_packPso;
    ComPtr<ID3D12PipelineState> m_decodePso;
    // E7 (P8) optimized Classify & FitCache Pack PSOs
    ComPtr<ID3D12PipelineState> m_classifyOptPso;
    ComPtr<ID3D12PipelineState> m_packOptPso;

    AdaptiveStats m_stats{};
};

} // namespace rvc
