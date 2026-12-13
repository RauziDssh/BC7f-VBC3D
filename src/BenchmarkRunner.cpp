#include "BenchmarkRunner.h"
#include <fstream>
#include <chrono>
#include <ctime>
#include <iomanip>

namespace rvc {

namespace {

std::string MakeTimestampTag() {
    auto now = std::chrono::system_clock::now();
    std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tmBuf{};
    localtime_s(&tmBuf, &tt);
    std::ostringstream oss;
    oss << std::put_time(&tmBuf, "%Y%m%d_%H%M%S");
    return oss.str();
}

std::string OptDoubleToCsv(const std::optional<double>& v) {
    if (!v.has_value()) return "";
    if (std::isinf(*v)) return "Infinity";
    if (std::isnan(*v)) return "";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4) << *v;
    return oss.str();
}

std::string DoubleToCsv(double v) {
    if (std::isinf(v)) return "Infinity";
    if (std::isnan(v)) return "";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4) << v;
    return oss.str();
}

} // namespace

bool BenchmarkRunner::Run(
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
    std::string& outStatusMessage)
{
    m_lastSummary.clear();

    std::filesystem::path outDir = benchCfg.outputDir;
    std::error_code ec;
    std::filesystem::create_directories(outDir, ec);

    const std::string tag = MakeTimestampTag();
    const auto framesCsvPath  = outDir / ("benchmark_frames_" + tag + ".csv");
    const auto summaryCsvPath = outDir / ("benchmark_summary_" + tag + ".csv");
    const auto envPath        = outDir / ("benchmark_env_" + tag + ".txt");

    std::ofstream framesCsv(framesCsvPath);
    std::ofstream summaryCsv(summaryCsvPath);
    if (!framesCsv.is_open() || !summaryCsv.is_open()) {
        outStatusMessage = "Failed to open CSV output files in " + outDir.string();
        return false;
    }

    framesCsv << "Frame,Width,Height,Depth,Pattern,Mode,DecodeMethod,FittingMethod,"
              << "Generation_ms,Encode_ms,Packing_ms,Copy_ms,Decode_ms,Render_ms,CodecTotal_ms,GPUFrame_ms,"
              << "OriginalBytes,CompressedBytes,ActualBufferBytes,MetadataBytes,TotalCompressedBytes,"
              << "DecodedBytes,SavedBytes,CopyFootprintBytes,RenderInputBytes,AllocatedBytes,PeakAllocatedBytes,"
              << "CompressionRatio,EffectiveCompressionRatio,ReductionPct,BitsPerVoxel,"
              << "PSNR,DensityPSNR,NonEmptyPSNR,RenderImagePSNR,RMSE,DensityRMSE,EmptyBlockRatio\n";

    summaryCsv << "Width,Height,Depth,Pattern,Mode,DecodeMethod,FittingMethod,"
               << "AvgGeneration_ms,AvgEncode_ms,AvgPacking_ms,AvgCopy_ms,AvgDecode_ms,AvgRender_ms,AvgCodecTotal_ms,"
               << "AvgGPUFrame_ms,P95GPUFrame_ms,"
               << "OriginalBytes,CompressedBytes,ActualBufferBytes,MetadataBytes,TotalCompressedBytes,"
               << "DecodedBytes,SavedBytes,CopyFootprintBytes,RenderInputBytes,AllocatedBytes,PeakAllocatedBytes,"
               << "CompressionRatio,EffectiveCompressionRatio,ReductionPct,BitsPerVoxel,"
               << "PSNR,DensityPSNR,NonEmptyPSNR,RenderImagePSNR,RMSE,DensityRMSE,EmptyBlockRatio\n";

    {
        std::ofstream envFile(envPath);
        const auto& env = ctx.GetEnvironmentInfo();
        envFile << "AppVersion: " << env.appVersion << "\n";
        envFile << "GPU: " << env.gpuName << "\n";
        envFile << "DriverVersion: " << env.driverVersion << "\n";
        envFile << "DedicatedVRAMBytes: " << env.dedicatedVideoMemoryBytes << "\n";
        envFile << "BC7HardwareBackend: " << env.bc7HwReason << "\n";
        envFile << "DebugLayerEnabled: " << (env.debugLayerEnabled ? "true" : "false") << "\n";
        envFile << "RenderResolution: " << benchCfg.renderWidth << "x" << benchCfg.renderHeight << "\n";
        envFile << "WarmupFrames: " << benchCfg.warmupFrames << "\n";
        envFile << "MeasureFrames: " << benchCfg.measureFrames << "\n";
        envFile << "FixedDeltaTime: 0.0166666667\n";
        envFile << "Seed: " << benchCfg.seed << "\n";
        envFile << "ControlGridFitting: " << ControlGridFittingName(baseCodecParams.cgFitting) << "\n";
        envFile << "M10Packing: " << M10PackingModeName(baseCodecParams.m10Packing) << "\n";
        envFile << "AdaptiveErrorThresholdRMSE: " << baseCodecParams.adaptiveErrorThresholdRmse << "\n";
        envFile << "AdaptiveLossyEmpty: " << (baseCodecParams.adaptiveLossyEmpty ? "true" : "false") << "\n";
    }

    const ResourceConfig savedConfig = resources.GetConfig();
    constexpr float kFixedDt = 1.0f / 60.0f;

    uint32_t completedRuns = 0;
    uint32_t skippedRuns = 0;

    for (uint32_t res : benchCfg.resolutions) {
        for (VolumePattern pat : benchCfg.patterns) {
            for (CompressionMode mode : benchCfg.modes) {
                if (mode == CompressionMode::M1_BC7_HW &&
                    ctx.GetEnvironmentInfo().bc7HwBackend == BC7HardwareBackend::None) {
                    ++skippedRuns;
                    continue;
                }

                std::vector<DecodeMethod> decodeVariants;
                if (ModeSupportsDecodeMethodToggle(mode) && benchCfg.benchmarkBothSwAndDirect) {
                    decodeVariants = { DecodeMethod::Software, DecodeMethod::Direct };
                } else if (ModeSupportsDecodeMethodToggle(mode)) {
                    decodeVariants = { baseCodecParams.decodeMethod };
                } else {
                    decodeVariants = { IsModeDirectDecode(mode, DecodeMethod::Direct) ? DecodeMethod::Direct : DecodeMethod::Software };
                }

                for (DecodeMethod dm : decodeVariants) {
                    ResourceConfig runCfg{};
                    runCfg.width = res;
                    runCfg.height = res;
                    runCfg.depth = res;
                    runCfg.renderWidth = benchCfg.renderWidth;
                    runCfg.renderHeight = benchCfg.renderHeight;
                    runCfg.mode = mode;
                    runCfg.decodeMethod = dm;
                    runCfg.m10Packing = baseCodecParams.m10Packing;
                    runCfg.standaloneBenchmark = true;
                    runCfg.enableQualityEval = false;
                    runCfg.enableTemporalError = false;

                    std::string cfgErr;
                    if (!resources.ApplyConfig(runCfg, cfgErr)) {
                        ++skippedRuns;
                        continue;
                    }

                    memTracker.ResetPeak();
                    const uint64_t allocatedBytes = memTracker.GetCurrentAllocatedBytes();
                    const uint64_t peakAllocatedBytes = memTracker.GetPeakAllocatedBytes();

                    VolumeParams vp = baseVolParams;
                    vp.width = res; vp.height = res; vp.depth = res;
                    vp.pattern = pat;
                    vp.seed = benchCfg.seed;
                    vp.time = 0.0f;

                    CodecParams cp = baseCodecParams;
                    cp.mode = mode;
                    cp.decodeMethod = dm;
                    // Strictly disable debug counters during pure performance benchmarks (Spec 10.1)
                    cp.directOpt.enableDebugCounters = false;

                    RenderParams rp = baseRenderParams;
                    rp.renderWidth = benchCfg.renderWidth;
                    rp.renderHeight = benchCfg.renderHeight;

                    // Separate quality & render-image-PSNR & adaptive-stats pass at fixed benchmark time
                    QualityMetrics qm{};
                    AdaptiveStats astats{};
                    if (benchCfg.runQualityPassSeparately) {
                        ResourceConfig qualCfg = runCfg;
                        qualCfg.standaloneBenchmark = false;
                        qualCfg.enableQualityEval = true;
                        if (resources.ApplyConfig(qualCfg, cfgErr)) {
                            VolumeParams qvp = vp;
                            qvp.time = 0.5f;
                            auto* cmd = ctx.BeginSingleTimeCommands();
                            generator.Generate(cmd, resources.SourceVolume(), qvp, nullptr);
                            compression.Execute(cmd, resources, cp, 0, nullptr);
                            SampleBinding baseB{ &resources.SourceVolume(), nullptr, VolumeSampleKind::Texture3D, 1.0f, 1.0f, 4, 32 };
                            SampleBinding compB = compression.GetCompressedSampleBinding(resources, cp);
                            renderer.RenderRaymarch(cmd, resources, baseB, resources.BaselineImage(), res, res, res, rp, fixedCamera, 0u, 0, nullptr, ProfileScope::BaselineRender);
                            renderer.RenderRaymarch(cmd, resources, compB, resources.CompressedImage(), res, res, res, rp, fixedCamera, cp.directOpt.PackBitmask() & ~16u, 0, nullptr, ProfileScope::CompressedRender);
                            qualityEval.EvaluateVolume(cmd, resources, compB, 0, false, nullptr);
                            qualityEval.EvaluateImage(cmd, resources, 0, 10.0f, true);
                            const uint64_t fv = ctx.EndAndSubmitCommands(cmd);
                            ctx.WaitForFenceValue(fv);
                            qualityEval.CollectResults(resources, 0, true, false);
                            qm = qualityEval.GetLatestMetrics();
                            if (mode == CompressionMode::M12_AdaptiveVBC3D) {
                                compression.GetAdaptiveCodec().CollectStats(resources, 0);
                                astats = compression.GetAdaptiveCodec().GetLatestStats();
                            }
                        }
                        // Restore standalone timing config
                        resources.ApplyConfig(runCfg, cfgErr);
                    }

                    const auto logical = MemoryTracker::CalculateLogicalMetrics(
                        res, res, res, mode,
                        mode == CompressionMode::M1_BC7_HW ? resources.GetBC7FootprintInfo().totalFootprintBytes : 0ULL,
                        dm, cp.m10Packing,
                        mode == CompressionMode::M12_AdaptiveVBC3D ? &astats : nullptr);

                    profiler.ResetHistory();

                    const uint32_t totalFrames = benchCfg.warmupFrames + benchCfg.measureFrames;
                    std::vector<double> gpuFrameSamples;
                    gpuFrameSamples.reserve(benchCfg.measureFrames);

                    double sumGen = 0.0, sumEnc = 0.0, sumPack = 0.0, sumCopy = 0.0, sumDec = 0.0;
                    double sumRen = 0.0, sumCodec = 0.0, sumGpu = 0.0;
                    uint32_t cntEnc = 0, cntPack = 0, cntCopy = 0, cntDec = 0;

                    const ProfileScope renderScope = (mode == CompressionMode::M0_Baseline)
                        ? ProfileScope::BaselineRender : ProfileScope::CompressedRender;
                    GpuResource& renderTarget = (mode == CompressionMode::M0_Baseline)
                        ? resources.BaselineImage() : resources.CompressedImage();
                    const uint32_t optMask = cp.directOpt.PackBitmask() & ~16u;

                    for (uint32_t f = 0; f < totalFrames; ++f) {
                        vp.time = static_cast<float>(f) * kFixedDt;

                        auto* cmd = ctx.BeginSingleTimeCommands();
                        const uint32_t slot = profiler.BeginFrame(cmd, f, mode, dm);

                        generator.Generate(cmd, resources.SourceVolume(), vp, &profiler);
                        compression.Execute(cmd, resources, cp, f % kFrameCount, &profiler);
                        auto binding = compression.GetCompressedSampleBinding(resources, cp);
                        renderer.RenderRaymarch(cmd, resources, binding, renderTarget, res, res, res, rp, fixedCamera, optMask, f % kFrameCount, &profiler, renderScope);

                        profiler.EndFrame(cmd);
                        const uint64_t fv = ctx.EndAndSubmitCommands(cmd);
                        profiler.MarkSubmitted(slot, fv);
                        ctx.WaitForFenceValue(fv);
                        profiler.CollectCompleted(fv);

                        if (f >= benchCfg.warmupFrames && profiler.HasLatestFrame()) {
                            const uint32_t mFrame = f - benchCfg.warmupFrames;
                            const auto& tf = profiler.GetLatestFrame();

                            auto genMs  = tf.scopeMs[static_cast<size_t>(ProfileScope::VolumeGeneration)];
                            auto encMs  = tf.scopeMs[static_cast<size_t>(ProfileScope::Encode)];
                            auto packMs = tf.scopeMs[static_cast<size_t>(ProfileScope::Packing)];
                            auto copyMs = tf.scopeMs[static_cast<size_t>(ProfileScope::Copy)];
                            auto decMs  = tf.scopeMs[static_cast<size_t>(ProfileScope::Decode)];
                            auto renMs  = tf.scopeMs[static_cast<size_t>(renderScope)];
                            auto gpuMs  = tf.scopeMs[static_cast<size_t>(ProfileScope::GPUFrame)];

                            if (genMs)  sumGen += *genMs;
                            if (encMs)  { sumEnc += *encMs; ++cntEnc; }
                            if (packMs) { sumPack += *packMs; ++cntPack; }
                            if (copyMs) { sumCopy += *copyMs; ++cntCopy; }
                            if (decMs)  { sumDec += *decMs; ++cntDec; }
                            if (renMs)  sumRen += *renMs;
                            if (gpuMs)  { sumGpu += *gpuMs; gpuFrameSamples.push_back(*gpuMs); }
                            sumCodec += tf.codecTotalMs;

                            framesCsv << mFrame << "," << res << "," << res << "," << res << ","
                                      << VolumePatternName(pat) << "," << CompressionModeShortName(mode) << ","
                                      << DecodeMethodName(dm) << "," << ControlGridFittingName(cp.cgFitting) << ","
                                      << OptDoubleToCsv(genMs) << ","
                                      << OptDoubleToCsv(encMs) << ","
                                      << OptDoubleToCsv(packMs) << ","
                                      << OptDoubleToCsv(copyMs) << ","
                                      << OptDoubleToCsv(decMs) << ","
                                      << OptDoubleToCsv(renMs) << ","
                                      << DoubleToCsv(tf.codecTotalMs) << ","
                                      << OptDoubleToCsv(gpuMs) << ","
                                      << logical.originalBytes << ","
                                      << logical.compressedBytes << ","
                                      << logical.actualCompressedBufferBytes << ","
                                      << logical.metadataBytes << ","
                                      << logical.totalCompressedRepBytes << ","
                                      << logical.decodedBytes << ","
                                      << logical.savedBytes << ","
                                      << logical.copyFootprintBytes << ","
                                      << logical.renderInputBytes << ","
                                      << allocatedBytes << ","
                                      << peakAllocatedBytes << ","
                                      << DoubleToCsv(logical.compressionRatio) << ","
                                      << DoubleToCsv(logical.effectiveCompressionRatio) << ","
                                      << DoubleToCsv(logical.reductionPct) << ","
                                      << DoubleToCsv(logical.bitsPerVoxel) << ","
                                      << (qm.valid ? DoubleToCsv(qm.psnr) : "") << ","
                                      << (qm.valid ? DoubleToCsv(qm.densityPsnr) : "") << ","
                                      << (qm.valid ? DoubleToCsv(qm.nonEmptyPsnr) : "") << ","
                                      << (qm.imageValid ? DoubleToCsv(qm.imagePsnr) : "") << ","
                                      << (qm.valid ? DoubleToCsv(qm.rmse) : "") << ","
                                      << (qm.valid ? DoubleToCsv(qm.alphaRmse) : "") << ","
                                      << (astats.valid ? DoubleToCsv(astats.EmptyBlockRatioPct()) : "") << "\n";
                        }
                    }

                    const double n = static_cast<double>(std::max(benchCfg.measureFrames, 1u));
                    BenchmarkSummaryRow row{};
                    row.width = row.height = row.depth = res;
                    row.pattern = pat;
                    row.mode = mode;
                    row.decodeMethod = dm;
                    row.fittingMethod = cp.cgFitting;
                    row.avgGenerationMs = sumGen / n;
                    if (cntEnc > 0)  row.avgEncodeMs = sumEnc / cntEnc;
                    if (cntPack > 0) row.avgPackingMs = sumPack / cntPack;
                    if (cntCopy > 0) row.avgCopyMs = sumCopy / cntCopy;
                    if (cntDec > 0 && !GPUProfiler::IsDecodeIntegrated(mode, dm)) {
                        row.avgDecodeMs = sumDec / cntDec;
                    }
                    row.avgRenderMs = sumRen / n;
                    row.avgCodecTotalMs = sumCodec / n;
                    row.avgGpuFrameMs = sumGpu / n;
                    if (!gpuFrameSamples.empty()) {
                        std::sort(gpuFrameSamples.begin(), gpuFrameSamples.end());
                        size_t p95Idx = std::min(gpuFrameSamples.size() - 1,
                            static_cast<size_t>(std::ceil(0.95 * gpuFrameSamples.size()) - 1));
                        row.p95GpuFrameMs = gpuFrameSamples[p95Idx];
                    }
                    row.logical = logical;
                    row.allocatedBytes = allocatedBytes;
                    row.peakAllocatedBytes = peakAllocatedBytes;
                    row.quality = qm;
                    row.adaptiveStats = astats;

                    summaryCsv << res << "," << res << "," << res << ","
                               << VolumePatternName(pat) << "," << CompressionModeShortName(mode) << ","
                               << DecodeMethodName(dm) << "," << ControlGridFittingName(cp.cgFitting) << ","
                               << DoubleToCsv(row.avgGenerationMs) << ","
                               << OptDoubleToCsv(row.avgEncodeMs) << ","
                               << OptDoubleToCsv(row.avgPackingMs) << ","
                               << OptDoubleToCsv(row.avgCopyMs) << ","
                               << OptDoubleToCsv(row.avgDecodeMs) << ","
                               << DoubleToCsv(row.avgRenderMs) << ","
                               << DoubleToCsv(row.avgCodecTotalMs) << ","
                               << DoubleToCsv(row.avgGpuFrameMs) << ","
                               << DoubleToCsv(row.p95GpuFrameMs) << ","
                               << logical.originalBytes << ","
                               << logical.compressedBytes << ","
                               << logical.actualCompressedBufferBytes << ","
                               << logical.metadataBytes << ","
                               << logical.totalCompressedRepBytes << ","
                               << logical.decodedBytes << ","
                               << logical.savedBytes << ","
                               << logical.copyFootprintBytes << ","
                               << logical.renderInputBytes << ","
                               << allocatedBytes << ","
                               << peakAllocatedBytes << ","
                               << DoubleToCsv(logical.compressionRatio) << ","
                               << DoubleToCsv(logical.effectiveCompressionRatio) << ","
                               << DoubleToCsv(logical.reductionPct) << ","
                               << DoubleToCsv(logical.bitsPerVoxel) << ","
                               << (qm.valid ? DoubleToCsv(qm.psnr) : "") << ","
                               << (qm.valid ? DoubleToCsv(qm.densityPsnr) : "") << ","
                               << (qm.valid ? DoubleToCsv(qm.nonEmptyPsnr) : "") << ","
                               << (qm.imageValid ? DoubleToCsv(qm.imagePsnr) : "") << ","
                               << (qm.valid ? DoubleToCsv(qm.rmse) : "") << ","
                               << (qm.valid ? DoubleToCsv(qm.alphaRmse) : "") << ","
                               << (astats.valid ? DoubleToCsv(astats.EmptyBlockRatioPct()) : "") << "\n";

                    m_lastSummary.push_back(row);
                    ++completedRuns;
                }
            }
        }
    }

    framesCsv.close();
    summaryCsv.close();

    std::string restoreErr;
    resources.ApplyConfig(savedConfig, restoreErr);
    profiler.ResetHistory();

    m_lastFramesCsv = framesCsvPath.string();
    m_lastSummaryCsv = summaryCsvPath.string();
    m_lastEnvFile = envPath.string();

    std::ostringstream msg;
    msg << "Benchmark complete: " << completedRuns << " runs completed";
    if (skippedRuns > 0) msg << " (" << skippedRuns << " skipped)";
    msg << ". Saved to " << summaryCsvPath.filename().string();
    outStatusMessage = msg.str();
    return completedRuns > 0;
}

} // namespace rvc
