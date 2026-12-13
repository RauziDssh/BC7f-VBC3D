#pragma once

#include "Common.h"
#include <unordered_map>

namespace rvc {

enum class ResourceCategory : uint32_t {
    SourceVolume = 0,
    CompressedBlockBuffer = 1,
    BC7Texture = 2,
    DecodedVolume = 3,
    CopyStagingScratch = 4,
    RenderTargetsAndEval = 5,
    ProfilerAndOther = 6,
    Count
};

inline const char* ResourceCategoryName(ResourceCategory cat) {
    switch (cat) {
        case ResourceCategory::SourceVolume:          return "Source Volume";
        case ResourceCategory::CompressedBlockBuffer: return "Compressed Block Buffer";
        case ResourceCategory::BC7Texture:            return "BC7 Texture / Tex2DArray";
        case ResourceCategory::DecodedVolume:         return "Decoded Volume";
        case ResourceCategory::CopyStagingScratch:    return "Copy / Staging / Scratch";
        case ResourceCategory::RenderTargetsAndEval:  return "Render Targets / Error Eval";
        case ResourceCategory::ProfilerAndOther:      return "Profiler / Other";
        default:                                      return "Unknown";
    }
}

struct LogicalDataMetrics {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 0;
    uint64_t voxelCount = 0;

    // Codec structural descriptor (Spec Section 9)
    std::string blockSizeStr;
    std::string controlGridStr;
    std::string indexBitDepthStr;

    uint64_t originalBytes = 0;
    uint64_t compressedBytes = 0;             // Logical payload bytes (M0: equals originalBytes)
    uint64_t actualCompressedBufferBytes = 0; // GPU payload buffer stride bytes (e.g. 36B aligned vs 35B tight, or worst-case capacity for M12)
    uint64_t metadataBytes = 0;               // Block offset / mode table bytes (M12)
    uint64_t totalCompressedRepBytes = 0;     // Logical payload + metadata (actual bytes needed to represent volume)
    uint64_t decodedBytes = 0;                // 0 if not materialized
    bool decodedMaterialized = false;
    int64_t savedBytes = 0;                   // original - compressedBytes
    double compressionRatio = 1.0;            // Logical ratio: original / compressedBytes
    double effectiveCompressionRatio = 1.0;   // Effective ratio: original / (actualPackedOrStride + metadata)
    double reductionPct = 0.0;                // (1 - compressed / original) * 100
    double bitsPerVoxel = 32.0;               // 8 * totalCompressedRep / voxelCount

    uint64_t copyFootprintBytes = 0;
    uint64_t renderInputBytes = 0;
};

struct TrackedResourceEntry {
    std::string name;
    ResourceCategory category = ResourceCategory::ProfilerAndOther;
    uint64_t requiredBytes = 0;
    uint64_t actualAllocatedBytes = 0;
    bool isPlaced = false;
};

struct CategoryAllocationSummary {
    ResourceCategory category = ResourceCategory::ProfilerAndOther;
    uint64_t requiredBytes = 0;
    uint64_t actualAllocatedBytes = 0;
    uint32_t resourceCount = 0;
};

struct DxgiMemoryInfo {
    bool available = false;
    uint64_t localUsageBytes = 0;
    uint64_t localBudgetBytes = 0;
};

class MemoryTracker {
public:
    static LogicalDataMetrics CalculateLogicalMetrics(
        uint32_t width,
        uint32_t height,
        uint32_t depth,
        CompressionMode mode,
        uint64_t copyFootprintBytes = 0,
        DecodeMethod decodeMethod = DecodeMethod::Direct,
        M10PackingMode m10Packing = M10PackingMode::Tight35Byte,
        const AdaptiveStats* adaptiveStats = nullptr);

    void TrackResource(
        const std::string& id,
        ResourceCategory category,
        ID3D12Device* device,
        const D3D12_RESOURCE_DESC& desc,
        bool isPlaced = false);

    void TrackExplicitAllocation(
        const std::string& id,
        ResourceCategory category,
        uint64_t requiredBytes,
        uint64_t actualAllocatedBytes,
        bool isPlaced = false);

    void UntrackResource(const std::string& id);
    void ClearAll();

    uint64_t GetCurrentRequiredBytes() const { return m_currentRequiredBytes; }
    uint64_t GetCurrentAllocatedBytes() const { return m_currentAllocatedBytes; }
    uint64_t GetPeakAllocatedBytes() const { return m_peakAllocatedBytes; }
    void ResetPeak() { m_peakAllocatedBytes = m_currentAllocatedBytes; }

    std::array<CategoryAllocationSummary, static_cast<size_t>(ResourceCategory::Count)> GetCategoryBreakdown() const;
    std::vector<TrackedResourceEntry> GetAllEntries() const;

    void UpdateDxgiVideoMemoryInfo(IDXGIAdapter3* adapter);
    const DxgiMemoryInfo& GetDxgiMemoryInfo() const { return m_dxgiInfo; }

private:
    void RecomputeTotals();

    std::unordered_map<std::string, TrackedResourceEntry> m_entries;
    uint64_t m_currentRequiredBytes = 0;
    uint64_t m_currentAllocatedBytes = 0;
    uint64_t m_peakAllocatedBytes = 0;
    DxgiMemoryInfo m_dxgiInfo;
};

} // namespace rvc
