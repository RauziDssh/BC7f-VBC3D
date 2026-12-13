#pragma once

#include "Common.h"
#include "MemoryTracker.h"
#include <deque>

namespace rvc {

enum class ProfileScope : uint32_t {
    GPUFrame = 0,
    VolumeGeneration = 1,
    Encode = 2,
    Packing = 3,
    Copy = 4,
    Decode = 5,
    BaselineRender = 6,
    CompressedRender = 7,
    QualityEvaluation = 8,
    SamplingBenchUncompressed = 9,
    SamplingBenchBC7HW = 10,
    SamplingBenchVBC3DDirect = 11,
    Count
};

inline const char* ProfileScopeLabel(ProfileScope s) {
    switch (s) {
        case ProfileScope::GPUFrame:                  return "GPU Frame (incl. barriers)";
        case ProfileScope::VolumeGeneration:          return "Volume Generation CS (dispatch)";
        case ProfileScope::Encode:                    return "Encode CS (dispatch)";
        case ProfileScope::Packing:                   return "Packing CS (dispatch)";
        case ProfileScope::Copy:                      return "CopyTextureRegion (transfer)";
        case ProfileScope::Decode:                    return "Explicit Decode CS (dispatch)";
        case ProfileScope::BaselineRender:            return "Baseline Render CS (dispatch)";
        case ProfileScope::CompressedRender:          return "Compressed Render CS (dispatch)";
        case ProfileScope::QualityEvaluation:         return "Quality Evaluation CS (dispatch)";
        case ProfileScope::SamplingBenchUncompressed: return "Sampling Bench: Uncompressed";
        case ProfileScope::SamplingBenchBC7HW:        return "Sampling Bench: BC7 HW";
        case ProfileScope::SamplingBenchVBC3DDirect:  return "Sampling Bench: VBC3D Direct";
        default:                                      return "Unknown";
    }
}

struct ScopeStats {
    bool hasData = false;
    double currentMs = 0.0;
    double avgMs = 0.0;
    double minMs = 0.0;
    double maxMs = 0.0;
    double p95Ms = 0.0;
    uint32_t sampleCount = 0;
    std::vector<float> history; // last <= 300 frames
};

struct ResolvedFrameTimings {
    uint64_t frameNumber = 0;
    CompressionMode mode = CompressionMode::M0_Baseline;
    std::array<std::optional<double>, static_cast<size_t>(ProfileScope::Count)> scopeMs;
    double codecTotalMs = 0.0; // Encode + Packing + Copy + Explicit Decode (when present)
};

class GPUProfiler {
public:
    static constexpr uint32_t kHistorySize = 300;
    static constexpr uint32_t kRingSlots = 4; // >= 3 frames ring buffer per spec
    static constexpr uint32_t kScopeCount = static_cast<uint32_t>(ProfileScope::Count);
    static constexpr uint32_t kQueriesPerSlot = kScopeCount * 2;

    void Initialize(ID3D12Device* device, ID3D12CommandQueue* queue, MemoryTracker* memTracker);
    void Shutdown(MemoryTracker* memTracker);

    // Call at start of recording a frame; returns ring slot index to pass to MarkSubmitted.
    uint32_t BeginFrame(ID3D12GraphicsCommandList* cmd, uint64_t frameNumber, CompressionMode mode, DecodeMethod decodeMethod = DecodeMethod::Direct);

    void BeginScope(ID3D12GraphicsCommandList* cmd, ProfileScope scope);
    void EndScope(ID3D12GraphicsCommandList* cmd, ProfileScope scope);

    // Resolves active slot timestamps into readback buffer.
    void EndFrame(ID3D12GraphicsCommandList* cmd);

    // Associate fence value after ExecuteCommandLists + Signal.
    void MarkSubmitted(uint32_t slot, uint64_t fenceValue);

    // Poll completed frames (non-blocking). Reads any slot where fenceValue <= completedFenceValue.
    void CollectCompleted(uint64_t completedFenceValue);

    void ResetHistory();

    ScopeStats GetStats(ProfileScope scope) const;
    const ResolvedFrameTimings& GetLatestFrame() const { return m_latestFrame; }
    bool HasLatestFrame() const { return m_hasLatestFrame; }

    // Special check for Decode N/A (Integrated) on M1 / M4 / M5 and Direct-decoded M6..M12
    static bool IsDecodeIntegrated(CompressionMode mode, DecodeMethod decodeMethod = DecodeMethod::Direct) {
        return IsModeDirectDecode(mode, decodeMethod);
    }

    double GetTimestampFrequency() const { return static_cast<double>(m_timestampFrequency); }

private:
    struct FrameSlot {
        uint64_t frameNumber = 0;
        uint64_t fenceValue = 0;
        CompressionMode mode = CompressionMode::M0_Baseline;
        DecodeMethod decodeMethod = DecodeMethod::Direct;
        bool inFlight = false;
        std::array<bool, kScopeCount> recorded{};
    };

    ComPtr<ID3D12QueryHeap> m_queryHeap;
    ComPtr<ID3D12Resource> m_readbackBuffer;
    uint64_t m_timestampFrequency = 1;

    std::array<FrameSlot, kRingSlots> m_slots{};
    uint32_t m_activeSlot = 0;
    uint32_t m_nextSlot = 0;

    std::array<std::deque<double>, kScopeCount> m_history;
    ResolvedFrameTimings m_latestFrame{};
    bool m_hasLatestFrame = false;
};

} // namespace rvc
