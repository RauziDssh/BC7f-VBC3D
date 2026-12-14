#pragma once

#include "Common.h"
#include "DX12Context.h"
#include "MemoryTracker.h"
#include "GPUProfiler.h"
#include "ResourceManager.h"
#include "VolumeGenerator.h"
#include "CompressionManager.h"
#include "VolumeRenderer.h"
#include "QualityEvaluator.h"
#include "BenchmarkRunner.h"
#include "UI.h"

namespace rvc {

struct LaunchOptions {
    bool headlessSmoke = false;
    bool headlessBenchmark = false;
    bool enableDebugLayer = true;
    bool benchBothSwAndDirect = false;
    uint32_t smokeFrames = 10;
    uint32_t initialResolution = 256;
    uint32_t benchWarmup = 30;
    uint32_t benchMeasure = 120;
    bool onlyM12 = false;
    float adaptiveRmseOverride = -1.0f;
    std::string captureShowcaseDir;
    bool benchmark2048 = false;
    bool benchmarkOpt = false;
    std::string rawVolumePath;
    std::string rawDatasetName;
    std::string rawDumpDir;
};

class Application {
public:
    int Run(HINSTANCE hInstance, const LaunchOptions& opts);
    int RunHeadless(const LaunchOptions& opts);

    LRESULT HandleMessage(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam);

private:
    bool InitEngine(HWND hwnd, uint32_t winW, uint32_t winH, const LaunchOptions& opts);
    void ShutdownEngine();
    void ApplyCurrentResourceConfig();
    void RenderOneInteractiveFrame(float dt);
    int RunEncoderOptBenchmark(const LaunchOptions& opts);
    int RunRawVolumeBenchmark(const LaunchOptions& opts);

    HWND m_hwnd = nullptr;
    bool m_running = false;
    uint32_t m_windowWidth = 1600;
    uint32_t m_windowHeight = 1000;
    uint64_t m_frameIndex = 0;

    DX12Context m_ctx;
    MemoryTracker m_memTracker;
    GPUProfiler m_profiler;
    ResourceManager m_resources;
    VolumeGenerator m_generator;
    CompressionManager m_compression;
    VolumeRenderer m_renderer;
    QualityEvaluator m_qualityEval;
    BenchmarkRunner m_benchRunner;
    UI m_ui;

    VolumeParams m_volParams{};
    CodecParams m_codecParams{};
    RenderParams m_renderParams{};
    CameraState m_camera{};
    UIState m_uiState{};
    SamplingBenchmarkResult m_samplingResult{};

    uint64_t m_slotFences[kFrameCount]{};
    bool m_qualitySlotPending[kFrameCount]{};
    bool m_qualitySlotHadImage[kFrameCount]{};
    bool m_qualitySlotHadTemporal[kFrameCount]{};
    bool m_directStatsSlotPending[kFrameCount]{};
    bool m_adaptiveStatsSlotPending[kFrameCount]{};
};

} // namespace rvc
