#pragma once

#include "Common.h"
#include "DX12Context.h"
#include "MemoryTracker.h"

namespace rvc {

struct GpuResource {
    ComPtr<ID3D12Resource> resource;
    D3D12_RESOURCE_DESC desc{};
    D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
    DescriptorHandle srv;
    DescriptorHandle uav;
    std::string trackingId;
    ResourceCategory category = ResourceCategory::ProfilerAndOther;

    bool IsValid() const { return resource != nullptr; }

    void Transition(ID3D12GraphicsCommandList* cmd, D3D12_RESOURCE_STATES newState) {
        if (!resource || state == newState) return;
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = resource.Get();
        b.Transition.StateBefore = state;
        b.Transition.StateAfter = newState;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        cmd->ResourceBarrier(1, &b);
        state = newState;
    }

    void UavBarrier(ID3D12GraphicsCommandList* cmd) const {
        if (!resource) return;
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        b.UAV.pResource = resource.Get();
        cmd->ResourceBarrier(1, &b);
    }
};

struct ResourceConfig {
    uint32_t width = 256;
    uint32_t height = 256;
    uint32_t depth = 256;
    uint32_t renderWidth = kDefaultRenderWidth;
    uint32_t renderHeight = kDefaultRenderHeight;
    CompressionMode mode = CompressionMode::M1_BC7_HW;
    DecodeMethod decodeMethod = DecodeMethod::Direct;
    M10PackingMode m10Packing = M10PackingMode::Tight35Byte;
    bool standaloneBenchmark = false;
    bool enableQualityEval = true;
    bool enableTemporalError = false;
    bool enableSamplingBenchBuffers = false;
    bool enableEncoderOptBuffers = false; // Allocates AdaptiveFitCache (E7), PrevExtendedBlockBuffer (E8), OptDiagBuffer (P1)
};

struct BC7CopyFootprintInfo {
    uint64_t totalFootprintBytes = 0;
    uint32_t rowPitchBytes = 0;
    uint32_t tightRowBytes = 0;
    uint32_t numRows = 0;
    uint32_t slicePitchBytes = 0;
    bool needsPackingPass = false;
    std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> footprints;
};

class ResourceManager {
public:
    static constexpr uint32_t kErrorAccumStride = 48; // 12 floats: sumAbs, sumSq, sumAlphaSq, maxErr, sumTempAbs, maxTempErr, count, nonEmptySumSq, nonEmptyCount, pad[3]
    static constexpr uint32_t kDirectCounterCount = 4; // fastHits, slowHits, cacheHits, totalLookups
    static constexpr uint32_t kAdaptiveStatsUints = 16; // actualBytes, logicalBytes, totalBlocks, pad, modeCounts[7], pad[5]

    void Initialize(DX12Context* ctx, MemoryTracker* memTracker);
    void Shutdown();

    bool ApplyConfig(const ResourceConfig& newConfig, std::string& outError);
    bool EnsureSamplingBenchmarkResources(std::string& outError);

    const ResourceConfig& GetConfig() const { return m_config; }
    const BC7CopyFootprintInfo& GetBC7FootprintInfo() const { return m_bc7Footprint; }
    BC7HardwareBackend GetActiveBC7Backend() const { return m_activeBC7Backend; }

    // Core Volume & Codec resources (M0..M5)
    GpuResource& SourceVolume() { return m_sourceVolume; }
    GpuResource& PrevSourceVolume() { return m_prevSourceVolume; }
    GpuResource& BC7BlockBuffer() { return m_bc7BlockBuffer; }
    GpuResource& BC7CopyStagingBuffer() { return m_bc7CopyStagingBuffer; }
    GpuResource& BC7Volume() { return m_bc7Volume; }
    GpuResource& VBC3DBuffer() { return m_vbc3dBuffer; }
    GpuResource& DecodedVolume() { return m_decodedVolume; }
    GpuResource& PrevDecodedVolume() { return m_prevDecodedVolume; }

    // Extended fixed-length codec buffer (M6..M11, ByteAddressBuffer)
    GpuResource& ExtendedBlockBuffer() { return m_extendedBlockBuffer; }
    GpuResource& PrevExtendedBlockBuffer() { return m_prevExtendedBlockBuffer; }
    GpuResource& OptDiagBuffer() { return m_optDiagBuffer; }
    ComPtr<ID3D12Resource>& OptDiagReadback() { return m_optDiagReadback; }

    // M12 Adaptive & Sparse GPU pipeline buffers
    GpuResource& AdaptiveBlockModes() { return m_adaptiveBlockModes; }
    GpuResource& AdaptiveBlockSizes() { return m_adaptiveBlockSizes; }
    GpuResource& AdaptiveGroupSums() { return m_adaptiveGroupSums; }
    GpuResource& AdaptiveMetadata() { return m_adaptiveMetadata; }
    GpuResource& AdaptivePayload() { return m_adaptivePayload; }
    GpuResource& AdaptiveFitCache() { return m_adaptiveFitCache; }
    GpuResource& AdaptiveStatsBuffer() { return m_adaptiveStatsBuffer; }
    ComPtr<ID3D12Resource>& AdaptiveStatsReadback() { return m_adaptiveStatsReadback; }

    // Direct Decode debug counters (FastPath / SlowPath / Cache hits)
    GpuResource& DirectCountersBuffer() { return m_directCountersBuffer; }
    ComPtr<ID3D12Resource>& DirectCountersReadback() { return m_directCountersReadback; }

    // Render targets (UAV/SRV Texture2D RGBA16F)
    GpuResource& BaselineImage() { return m_baselineImage; }
    GpuResource& CompressedImage() { return m_compressedImage; }
    GpuResource& DifferenceImage() { return m_differenceImage; }
    GpuResource& SliceBaselineImage() { return m_sliceBaselineImage; }
    GpuResource& SliceCompressedImage() { return m_sliceCompressedImage; }

    // Error evaluation & reduction
    GpuResource& ErrorPartialBuffer() { return m_errorPartialBuffer; }
    GpuResource& ErrorResultBuffer() { return m_errorResultBuffer; }
    ComPtr<ID3D12Resource>& ErrorReadbackBuffer() { return m_errorReadbackBuffer; }
    GpuResource& ImageErrorPartialBuffer() { return m_imageErrorPartialBuffer; }
    GpuResource& ImageErrorResultBuffer() { return m_imageErrorResultBuffer; }
    ComPtr<ID3D12Resource>& ImageErrorReadbackBuffer() { return m_imageErrorReadbackBuffer; }

    // Sampling benchmark output
    GpuResource& SamplingBenchBuffer() { return m_samplingBenchBuffer; }
    ComPtr<ID3D12Resource>& SamplingBenchReadback() { return m_samplingBenchReadback; }

    uint64_t EstimateRequiredBytes(const ResourceConfig& cfg) const;

private:
    bool AllocateAllForConfig(const ResourceConfig& cfg, std::string& outError);
    void ReleaseAllResources();
    void ReleaseResource(GpuResource& res);

    bool CreateTexture3D(
        GpuResource& out, const std::string& name, ResourceCategory cat,
        uint32_t w, uint32_t h, uint32_t d, DXGI_FORMAT format, bool allowUav, std::string& outError);

    bool CreateTexture2D(
        GpuResource& out, const std::string& name, ResourceCategory cat,
        uint32_t w, uint32_t h, uint32_t arraySize, DXGI_FORMAT format, bool allowUav, std::string& outError);

    bool CreateBuffer(
        GpuResource& out, const std::string& name, ResourceCategory cat,
        uint64_t byteSize, uint32_t structStride, bool allowUav, std::string& outError);

    bool CreateReadbackBuffer(
        ComPtr<ID3D12Resource>& out, const std::string& name, ResourceCategory cat,
        uint64_t byteSize, std::string& outError);

    DX12Context* m_ctx = nullptr;
    MemoryTracker* m_memTracker = nullptr;
    ResourceConfig m_config{};
    bool m_hasValidConfig = false;
    BC7HardwareBackend m_activeBC7Backend = BC7HardwareBackend::None;
    BC7CopyFootprintInfo m_bc7Footprint{};

    GpuResource m_sourceVolume;
    GpuResource m_prevSourceVolume;
    GpuResource m_bc7BlockBuffer;
    GpuResource m_bc7CopyStagingBuffer;
    GpuResource m_bc7Volume;
    GpuResource m_vbc3dBuffer;
    GpuResource m_decodedVolume;
    GpuResource m_prevDecodedVolume;

    GpuResource m_extendedBlockBuffer;
    GpuResource m_prevExtendedBlockBuffer;
    GpuResource m_optDiagBuffer;
    ComPtr<ID3D12Resource> m_optDiagReadback;

    GpuResource m_adaptiveBlockModes;
    GpuResource m_adaptiveBlockSizes;
    GpuResource m_adaptiveGroupSums;
    GpuResource m_adaptiveMetadata;
    GpuResource m_adaptivePayload;
    GpuResource m_adaptiveFitCache;
    GpuResource m_adaptiveStatsBuffer;
    ComPtr<ID3D12Resource> m_adaptiveStatsReadback;

    GpuResource m_directCountersBuffer;
    ComPtr<ID3D12Resource> m_directCountersReadback;

    GpuResource m_baselineImage;
    GpuResource m_compressedImage;
    GpuResource m_differenceImage;
    GpuResource m_sliceBaselineImage;
    GpuResource m_sliceCompressedImage;

    GpuResource m_errorPartialBuffer;
    GpuResource m_errorResultBuffer;
    ComPtr<ID3D12Resource> m_errorReadbackBuffer;
    GpuResource m_imageErrorPartialBuffer;
    GpuResource m_imageErrorResultBuffer;
    ComPtr<ID3D12Resource> m_imageErrorReadbackBuffer;

    GpuResource m_samplingBenchBuffer;
    ComPtr<ID3D12Resource> m_samplingBenchReadback;
};

} // namespace rvc
