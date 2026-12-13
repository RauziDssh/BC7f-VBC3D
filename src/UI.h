#pragma once

#include "Common.h"
#include "DX12Context.h"
#include "MemoryTracker.h"
#include "GPUProfiler.h"
#include "ResourceManager.h"
#include "BenchmarkRunner.h"

namespace rvc {

struct UIActions {
    bool requestReallocateResources = false;
    bool requestResetProfiler = false;
    bool requestStepOneFrame = false;
    bool requestResetCamera = false;
    bool requestRunSamplingBenchmark = false;
    bool requestRunAutoBenchmark = false;
    bool requestResetPeakMemory = false;
};

struct UIState {
    bool enableQualityEvaluation = true;
    bool enableTemporalError = false;
    std::string statusMessage;
    std::string errorBanner;

    // Benchmark UI selections
    bool benchRes64 = false;
    bool benchRes128 = false;
    bool benchRes256 = true;
    bool benchRes512 = false;
    bool benchRes1024 = false;
    bool benchModes[static_cast<size_t>(CompressionMode::Count)] = {
        true, true, true, true, true, true, true, true, true, true, true, true, true
    };
    bool benchPatterns[static_cast<size_t>(VolumePattern::Count)] = {
        true, false, false, false, false, false, false, false, false, false
    };
    bool benchBothSwAndDirect = false;
    int benchWarmupFrames = 120;
    int benchMeasureFrames = 600;
    bool benchSeparateQuality = true;
    int selectedChartIdx = 0; // 0=RD(PSNR), 1=Encode, 2=Decode, 3=Render, 4=GPUFrame, 5=Payload vs Alloc
};

class UI {
public:
    void Initialize(HWND hwnd, DX12Context* ctx);
    void Shutdown();

    bool HandleWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam);

    void BeginFrame();
    UIActions Draw(
        const DX12Context& ctx,
        const MemoryTracker& memTracker,
        const GPUProfiler& profiler,
        ResourceManager& resources,
        VolumeParams& volParams,
        CodecParams& codecParams,
        RenderParams& renderParams,
        CameraState& camera,
        const QualityMetrics& qualityMetrics,
        const DirectDecodeStats& directStats,
        const AdaptiveStats& adaptiveStats,
        const SamplingBenchmarkResult& samplingResult,
        const BenchmarkRunner& benchRunner,
        UIState& uiState,
        float appFps);

    void Render(ID3D12GraphicsCommandList* cmd);

private:
    void DrawViewport(
        ResourceManager& resources,
        const CodecParams& codecParams,
        RenderParams& renderParams,
        CameraState& camera);

    void DrawDataSizeStrip(
        const MemoryTracker& memTracker,
        const GPUProfiler& profiler,
        const ResourceManager& resources,
        const VolumeParams& volParams,
        const CodecParams& codecParams,
        const AdaptiveStats& adaptiveStats);

    void DrawMemoryBreakdownTab(
        const MemoryTracker& memTracker,
        const ResourceManager& resources,
        const VolumeParams& volParams,
        const CodecParams& codecParams,
        const AdaptiveStats& adaptiveStats,
        UIActions& actions);

    void DrawProfilerTab(
        const GPUProfiler& profiler,
        const VolumeParams& volParams,
        const CodecParams& codecParams,
        const DirectDecodeStats& directStats,
        UIActions& actions);

    void DrawQualityTab(
        const QualityMetrics& qm,
        RenderParams& renderParams,
        UIState& uiState,
        UIActions& actions);

    void DrawBenchmarkTab(
        const SamplingBenchmarkResult& samplingResult,
        const BenchmarkRunner& benchRunner,
        UIState& uiState,
        UIActions& actions);

    void DrawComparisonChart(
        const std::vector<BenchmarkSummaryRow>& rows,
        int chartIdx);

    DX12Context* m_ctx = nullptr;
    DescriptorHandle m_imguiFontDesc{};
    bool m_initialized = false;
};

} // namespace rvc
