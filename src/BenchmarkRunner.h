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
#include <filesystem>

namespace rvc {

struct BenchmarkConfig {
    std::vector<uint32_t> resolutions = { 256 };
    std::vector<CompressionMode> modes = {
        CompressionMode::M0_Baseline,
        CompressionMode::M1_BC7_HW,
        CompressionMode::M2_BC7_SW,
        CompressionMode::M3_VBC3D_SW,
        CompressionMode::M4_VBC3D_Direct,
        CompressionMode::M5_VBC3D_DirectOpt,
        CompressionMode::M6_VBC3D_2Bit,
        CompressionMode::M7_VBC3D_1Bit,
        CompressionMode::M8_ControlGrid_4_2,
        CompressionMode::M9_ControlGrid_8_4,
        CompressionMode::M10_ControlGrid_8_3,
        CompressionMode::M11_ControlGrid_8_2,
        CompressionMode::M12_AdaptiveVBC3D
    };
    std::vector<VolumePattern> patterns = {
        VolumePattern::AnimatedSmoke
    };
    bool benchmarkBothSwAndDirect = false; // If true, runs both SW & Direct for M6..M12
    uint32_t warmupFrames = 120;
    uint32_t measureFrames = 600;
    bool runQualityPassSeparately = true;
    uint32_t renderWidth = kDefaultRenderWidth;
    uint32_t renderHeight = kDefaultRenderHeight;
    uint32_t seed = 1337;
    std::filesystem::path outputDir = "benchmark_results";
};

struct BenchmarkSummaryRow {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 0;
    VolumePattern pattern = VolumePattern::AnimatedSmoke;
    CompressionMode mode = CompressionMode::M0_Baseline;
    DecodeMethod decodeMethod = DecodeMethod::Direct;
    ControlGridFittingMethod fittingMethod = ControlGridFittingMethod::LeastSquaresQuantRefine;

    double avgGenerationMs = 0.0;
    std::optional<double> avgEncodeMs;
    std::optional<double> avgPackingMs;
    std::optional<double> avgCopyMs;
    std::optional<double> avgDecodeMs;
    double avgRenderMs = 0.0;
    double avgCodecTotalMs = 0.0;
    double avgGpuFrameMs = 0.0;
    double p95GpuFrameMs = 0.0;

    LogicalDataMetrics logical{};
    uint64_t allocatedBytes = 0;
    uint64_t peakAllocatedBytes = 0;

    QualityMetrics quality{};
    AdaptiveStats adaptiveStats{};
};

class BenchmarkRunner {
public:
    bool Run(
        DX12Context& ctx,
        MemoryTracker& memTracker,
        GPUProfiler& profiler,
        ResourceManager& resources,
        VolumeGenerator& generator,
        CompressionManager& compression,
        VolumeRenderer& renderer,
        QualityEvaluator& qualityEval,
        const VolumeParams& baseVolParams,
        const CodecParams& baseCodecParams,
        const RenderParams& baseRenderParams,
        const CameraState& fixedCamera,
        const BenchmarkConfig& benchCfg,
        std::string& outStatusMessage);

    const std::vector<BenchmarkSummaryRow>& GetLastSummary() const { return m_lastSummary; }
    const std::string& GetLastFramesCsvPath() const { return m_lastFramesCsv; }
    const std::string& GetLastSummaryCsvPath() const { return m_lastSummaryCsv; }
    const std::string& GetLastEnvPath() const { return m_lastEnvFile; }

private:
    std::vector<BenchmarkSummaryRow> m_lastSummary;
    std::string m_lastFramesCsv;
    std::string m_lastSummaryCsv;
    std::string m_lastEnvFile;
};

} // namespace rvc
