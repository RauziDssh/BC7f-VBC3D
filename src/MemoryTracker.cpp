#include "MemoryTracker.h"

namespace rvc {

LogicalDataMetrics MemoryTracker::CalculateLogicalMetrics(
    uint32_t width,
    uint32_t height,
    uint32_t depth,
    CompressionMode mode,
    uint64_t copyFootprintBytes,
    DecodeMethod decodeMethod,
    M10PackingMode m10Packing,
    const AdaptiveStats* adaptiveStats)
{
    LogicalDataMetrics m{};
    m.width = width;
    m.height = height;
    m.depth = depth;
    m.voxelCount = static_cast<uint64_t>(width) * static_cast<uint64_t>(height) * static_cast<uint64_t>(depth);
    m.originalBytes = m.voxelCount * 4ULL;

    const uint64_t b4x = CeilDiv(width, 4ULL);
    const uint64_t b4y = CeilDiv(height, 4ULL);
    const uint64_t b4z = CeilDiv(depth, 4ULL);
    const uint64_t blocks4 = b4x * b4y * b4z;

    const uint64_t b8x = CeilDiv(width, 8ULL);
    const uint64_t b8y = CeilDiv(height, 8ULL);
    const uint64_t b8z = CeilDiv(depth, 8ULL);
    const uint64_t blocks8 = b8x * b8y * b8z;

    const uint64_t bc7Bytes = b4x * b4y * static_cast<uint64_t>(depth) * 16ULL;

    const bool isDirect = IsModeDirectDecode(mode, decodeMethod);

    m.blockSizeStr = "1x1x1";
    m.controlGridStr = "N/A";
    m.indexBitDepthStr = "N/A";

    switch (mode) {
        case CompressionMode::M0_Baseline:
            m.compressedBytes = m.originalBytes;
            m.actualCompressedBufferBytes = 0;
            m.metadataBytes = 0;
            m.totalCompressedRepBytes = m.originalBytes;
            m.decodedBytes = 0;
            m.decodedMaterialized = false;
            m.copyFootprintBytes = 0;
            m.renderInputBytes = m.originalBytes;
            break;

        case CompressionMode::M1_BC7_HW:
            m.blockSizeStr = "4x4x1";
            m.indexBitDepthStr = "BC7 (2-4b)";
            m.compressedBytes = bc7Bytes;
            m.actualCompressedBufferBytes = bc7Bytes;
            m.totalCompressedRepBytes = bc7Bytes;
            m.decodedBytes = 0;
            m.decodedMaterialized = false;
            m.copyFootprintBytes = copyFootprintBytes;
            m.renderInputBytes = bc7Bytes;
            break;

        case CompressionMode::M2_BC7_SW:
            m.blockSizeStr = "4x4x1";
            m.indexBitDepthStr = "BC7 (2-4b)";
            m.compressedBytes = bc7Bytes;
            m.actualCompressedBufferBytes = bc7Bytes;
            m.totalCompressedRepBytes = bc7Bytes;
            m.decodedBytes = m.originalBytes;
            m.decodedMaterialized = true;
            m.renderInputBytes = m.originalBytes;
            break;

        case CompressionMode::M3_VBC3D_SW:
            m.blockSizeStr = "4x4x4";
            m.indexBitDepthStr = "3-bit";
            m.compressedBytes = blocks4 * 32ULL;
            m.actualCompressedBufferBytes = m.compressedBytes;
            m.totalCompressedRepBytes = m.compressedBytes;
            m.decodedBytes = m.originalBytes;
            m.decodedMaterialized = true;
            m.renderInputBytes = m.originalBytes;
            break;

        case CompressionMode::M4_VBC3D_Direct:
        case CompressionMode::M5_VBC3D_DirectOpt:
            m.blockSizeStr = "4x4x4";
            m.indexBitDepthStr = "3-bit";
            m.compressedBytes = blocks4 * 32ULL;
            m.actualCompressedBufferBytes = m.compressedBytes;
            m.totalCompressedRepBytes = m.compressedBytes;
            m.decodedBytes = 0;
            m.decodedMaterialized = false;
            m.renderInputBytes = m.compressedBytes;
            break;

        case CompressionMode::M6_VBC3D_2Bit:
            m.blockSizeStr = "4x4x4";
            m.indexBitDepthStr = "2-bit";
            m.compressedBytes = blocks4 * 24ULL;
            m.actualCompressedBufferBytes = m.compressedBytes;
            m.totalCompressedRepBytes = m.compressedBytes;
            m.decodedMaterialized = !isDirect;
            m.decodedBytes = m.decodedMaterialized ? m.originalBytes : 0ULL;
            m.renderInputBytes = m.decodedMaterialized ? m.originalBytes : m.compressedBytes;
            break;

        case CompressionMode::M7_VBC3D_1Bit:
            m.blockSizeStr = "4x4x4";
            m.indexBitDepthStr = "1-bit";
            m.compressedBytes = blocks4 * 16ULL;
            m.actualCompressedBufferBytes = m.compressedBytes;
            m.totalCompressedRepBytes = m.compressedBytes;
            m.decodedMaterialized = !isDirect;
            m.decodedBytes = m.decodedMaterialized ? m.originalBytes : 0ULL;
            m.renderInputBytes = m.decodedMaterialized ? m.originalBytes : m.compressedBytes;
            break;

        case CompressionMode::M8_ControlGrid_4_2:
            m.blockSizeStr = "4x4x4";
            m.controlGridStr = "2x2x2";
            m.indexBitDepthStr = "8-bit CG";
            m.compressedBytes = blocks4 * 16ULL;
            m.actualCompressedBufferBytes = m.compressedBytes;
            m.totalCompressedRepBytes = m.compressedBytes;
            m.decodedMaterialized = !isDirect;
            m.decodedBytes = m.decodedMaterialized ? m.originalBytes : 0ULL;
            m.renderInputBytes = m.decodedMaterialized ? m.originalBytes : m.compressedBytes;
            break;

        case CompressionMode::M9_ControlGrid_8_4:
            m.blockSizeStr = "8x8x8";
            m.controlGridStr = "4x4x4";
            m.indexBitDepthStr = "8-bit CG";
            m.compressedBytes = blocks8 * 72ULL;
            m.actualCompressedBufferBytes = m.compressedBytes;
            m.totalCompressedRepBytes = m.compressedBytes;
            m.decodedMaterialized = !isDirect;
            m.decodedBytes = m.decodedMaterialized ? m.originalBytes : 0ULL;
            m.renderInputBytes = m.decodedMaterialized ? m.originalBytes : m.compressedBytes;
            break;

        case CompressionMode::M10_ControlGrid_8_3:
        {
            m.blockSizeStr = "8x8x8";
            m.controlGridStr = "3x3x3";
            m.indexBitDepthStr = "8-bit CG";
            m.compressedBytes = blocks8 * 35ULL; // Logical exact 35 bytes/block
            const uint64_t stride = (m10Packing == M10PackingMode::Tight35Byte) ? 35ULL : 36ULL;
            m.actualCompressedBufferBytes = AlignUp(blocks8 * stride, 4ULL);
            m.totalCompressedRepBytes = m.actualCompressedBufferBytes;
            m.decodedMaterialized = !isDirect;
            m.decodedBytes = m.decodedMaterialized ? m.originalBytes : 0ULL;
            m.renderInputBytes = m.decodedMaterialized ? m.originalBytes : m.actualCompressedBufferBytes;
            break;
        }

        case CompressionMode::M11_ControlGrid_8_2:
            m.blockSizeStr = "8x8x8";
            m.controlGridStr = "2x2x2";
            m.indexBitDepthStr = "8-bit CG";
            m.compressedBytes = blocks8 * 16ULL;
            m.actualCompressedBufferBytes = m.compressedBytes;
            m.totalCompressedRepBytes = m.compressedBytes;
            m.decodedMaterialized = !isDirect;
            m.decodedBytes = m.decodedMaterialized ? m.originalBytes : 0ULL;
            m.renderInputBytes = m.decodedMaterialized ? m.originalBytes : m.compressedBytes;
            break;

        case CompressionMode::M12_AdaptiveVBC3D:
        {
            m.blockSizeStr = "8x8x8 (Adaptive)";
            m.controlGridStr = "0 / 2^3 / 3^3 / 4^3";
            m.indexBitDepthStr = "Variable";
            // Metadata: uint2 (offset, mode) = 8 bytes per 8^3 block
            const uint64_t meta = blocks8 * 8ULL;
            m.metadataBytes = meta;
            if (adaptiveStats && adaptiveStats->valid) {
                m.compressedBytes = std::max<uint64_t>(adaptiveStats->logicalPayloadBytes, 0ULL);
                m.actualCompressedBufferBytes = adaptiveStats->actualPayloadBytes;
                m.totalCompressedRepBytes = adaptiveStats->actualPayloadBytes + meta;
            } else {
                // Before first GPU readback: conservative estimate (CG 4^3 equivalent)
                m.compressedBytes = blocks8 * 72ULL;
                m.actualCompressedBufferBytes = m.compressedBytes;
                m.totalCompressedRepBytes = m.compressedBytes + meta;
            }
            m.decodedMaterialized = !isDirect;
            m.decodedBytes = m.decodedMaterialized ? m.originalBytes : 0ULL;
            m.renderInputBytes = m.decodedMaterialized ? m.originalBytes : m.totalCompressedRepBytes;
            break;
        }

        default:
            break;
    }

    m.savedBytes = static_cast<int64_t>(m.originalBytes) - static_cast<int64_t>(m.totalCompressedRepBytes);

    if (m.compressedBytes > 0) {
        m.compressionRatio = static_cast<double>(m.originalBytes) / static_cast<double>(m.compressedBytes);
    } else if (m.originalBytes > 0) {
        // Pure empty adaptive volume: logical payload is 0 bytes -> infinite logical ratio
        m.compressionRatio = std::numeric_limits<double>::infinity();
    } else {
        m.compressionRatio = 1.0;
    }

    const uint64_t effectiveDenom = (mode == CompressionMode::M0_Baseline)
        ? m.originalBytes
        : std::max<uint64_t>(m.totalCompressedRepBytes, 1ULL);
    m.effectiveCompressionRatio = static_cast<double>(m.originalBytes) / static_cast<double>(effectiveDenom);

    if (m.originalBytes > 0) {
        m.reductionPct = 100.0 * (1.0 - static_cast<double>(m.totalCompressedRepBytes) / static_cast<double>(m.originalBytes));
    } else {
        m.reductionPct = 0.0;
    }

    if (m.voxelCount > 0) {
        const uint64_t bpvNum = (mode == CompressionMode::M0_Baseline) ? m.originalBytes : m.totalCompressedRepBytes;
        m.bitsPerVoxel = 8.0 * static_cast<double>(bpvNum) / static_cast<double>(m.voxelCount);
    } else {
        m.bitsPerVoxel = 0.0;
    }
    return m;
}

void MemoryTracker::TrackResource(
    const std::string& id,
    ResourceCategory category,
    ID3D12Device* device,
    const D3D12_RESOURCE_DESC& desc,
    bool isPlaced)
{
    uint64_t requiredBytes = 0;
    if (device) {
        D3D12_RESOURCE_ALLOCATION_INFO info = device->GetResourceAllocationInfo(0, 1, &desc);
        if (info.SizeInBytes != UINT64_MAX) {
            requiredBytes = info.SizeInBytes;
        }
    }
    uint64_t actualBytes = isPlaced ? 0ULL : requiredBytes;
    TrackExplicitAllocation(id, category, requiredBytes, actualBytes, isPlaced);
}

void MemoryTracker::TrackExplicitAllocation(
    const std::string& id,
    ResourceCategory category,
    uint64_t requiredBytes,
    uint64_t actualAllocatedBytes,
    bool isPlaced)
{
    TrackedResourceEntry entry;
    entry.name = id;
    entry.category = category;
    entry.requiredBytes = requiredBytes;
    entry.actualAllocatedBytes = isPlaced ? 0ULL : actualAllocatedBytes;
    entry.isPlaced = isPlaced;
    m_entries[id] = std::move(entry);
    RecomputeTotals();
}

void MemoryTracker::UntrackResource(const std::string& id) {
    auto it = m_entries.find(id);
    if (it != m_entries.end()) {
        m_entries.erase(it);
        RecomputeTotals();
    }
}

void MemoryTracker::ClearAll() {
    m_entries.clear();
    m_currentRequiredBytes = 0;
    m_currentAllocatedBytes = 0;
}

void MemoryTracker::RecomputeTotals() {
    uint64_t req = 0;
    uint64_t act = 0;
    for (const auto& kv : m_entries) {
        req += kv.second.requiredBytes;
        act += kv.second.actualAllocatedBytes;
    }
    m_currentRequiredBytes = req;
    m_currentAllocatedBytes = act;
    if (m_currentAllocatedBytes > m_peakAllocatedBytes) {
        m_peakAllocatedBytes = m_currentAllocatedBytes;
    }
}

std::array<CategoryAllocationSummary, static_cast<size_t>(ResourceCategory::Count)>
MemoryTracker::GetCategoryBreakdown() const {
    std::array<CategoryAllocationSummary, static_cast<size_t>(ResourceCategory::Count)> out{};
    for (size_t i = 0; i < out.size(); ++i) {
        out[i].category = static_cast<ResourceCategory>(i);
    }
    for (const auto& kv : m_entries) {
        const size_t idx = static_cast<size_t>(kv.second.category);
        if (idx < out.size()) {
            out[idx].requiredBytes += kv.second.requiredBytes;
            out[idx].actualAllocatedBytes += kv.second.actualAllocatedBytes;
            out[idx].resourceCount += 1;
        }
    }
    return out;
}

std::vector<TrackedResourceEntry> MemoryTracker::GetAllEntries() const {
    std::vector<TrackedResourceEntry> res;
    res.reserve(m_entries.size());
    for (const auto& kv : m_entries) {
        res.push_back(kv.second);
    }
    std::sort(res.begin(), res.end(), [](const TrackedResourceEntry& a, const TrackedResourceEntry& b) {
        if (a.category != b.category) return static_cast<uint32_t>(a.category) < static_cast<uint32_t>(b.category);
        return a.name < b.name;
    });
    return res;
}

void MemoryTracker::UpdateDxgiVideoMemoryInfo(IDXGIAdapter3* adapter) {
    if (!adapter) {
        m_dxgiInfo.available = false;
        return;
    }
    DXGI_QUERY_VIDEO_MEMORY_INFO info{};
    if (SUCCEEDED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
        m_dxgiInfo.available = true;
        m_dxgiInfo.localUsageBytes = info.CurrentUsage;
        m_dxgiInfo.localBudgetBytes = info.Budget;
    } else {
        m_dxgiInfo.available = false;
    }
}

} // namespace rvc
