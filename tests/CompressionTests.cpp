// End-to-end GPU compression, decoding, raymarching, quality evaluation,
// M4 vs M5 mathematical equivalence, M6-M11 SW/Direct & LS fitting validation,
// M12 Adaptive & Sparse GPU Prefix Sum validation, and Debug Layer (0 errors) tests.

#include "DX12Context.h"
#include "MemoryTracker.h"
#include "GPUProfiler.h"
#include "ResourceManager.h"
#include "VolumeGenerator.h"
#include "CompressionManager.h"
#include "VolumeRenderer.h"
#include "QualityEvaluator.h"
#include <iostream>
#include <cmath>
#include <iomanip>

using namespace rvc;

int main() {
    try {
        DX12Context ctx;
        if (!ctx.Initialize(nullptr, 256, 256, true)) {
            std::cerr << "[FAIL] Headless DX12Context init failed.\n";
            return 1;
        }

        MemoryTracker memTracker;
        GPUProfiler profiler;
        ResourceManager resources;
        VolumeGenerator generator;
        CompressionManager compression;
        VolumeRenderer renderer;
        QualityEvaluator qualityEval;

        profiler.Initialize(ctx.GetDevice(), ctx.GetCommandQueue(), &memTracker);
        resources.Initialize(&ctx, &memTracker);
        generator.Initialize(&ctx);
        compression.Initialize(&ctx);
        renderer.Initialize(&ctx);
        qualityEval.Initialize(&ctx);

        const auto& env = ctx.GetEnvironmentInfo();
        std::cout << "CompressionTests GPU: " << env.gpuName << "\n";

        RenderParams rp{};
        rp.renderWidth = 320;
        rp.renderHeight = 180;
        rp.maxSteps = 128;
        CameraState cam{};

        // ---------------------------------------------------------------
        // Test 1: M4 vs M5 Mathematical Equivalence on Identical VBC3DBuffer (Spec 3.4)
        // ---------------------------------------------------------------
        {
            ResourceConfig cfg{};
            cfg.width = 64; cfg.height = 64; cfg.depth = 64;
            cfg.renderWidth = rp.renderWidth; cfg.renderHeight = rp.renderHeight;
            cfg.mode = CompressionMode::M5_VBC3D_DirectOpt;
            cfg.enableQualityEval = true;
            std::string err;
            if (!resources.ApplyConfig(cfg, err)) {
                std::cerr << "[FAIL] M4/M5 ApplyConfig: " << err << "\n";
                return 1;
            }

            VolumeParams vp{};
            vp.width = 64; vp.height = 64; vp.depth = 64;
            vp.pattern = VolumePattern::AnimatedSmoke;
            vp.time = 0.75f;

            CodecParams cp{};
            cp.mode = CompressionMode::M5_VBC3D_DirectOpt;
            cp.directOpt.enableFastPathScalarInterp = true;
            cp.directOpt.enableBlockCache = true;
            cp.directOpt.enableDebugCounters = true;

            auto* cmd = ctx.BeginSingleTimeCommands();
            generator.Generate(cmd, resources.SourceVolume(), vp);
            compression.Execute(cmd, resources, cp, 0);

            // Render M4 into BaselineImage and M5 into CompressedImage using the EXACT SAME VBC3DBuffer!
            SampleBinding m4Bind = compression.GetCompressedSampleBinding(resources, CompressionMode::M4_VBC3D_Direct);
            SampleBinding m5Bind = compression.GetCompressedSampleBinding(resources, cp);
            renderer.RenderRaymarch(cmd, resources, m4Bind, resources.BaselineImage(), 64, 64, 64, rp, cam, 0u, 0, nullptr, ProfileScope::BaselineRender);
            renderer.RenderRaymarch(cmd, resources, m5Bind, resources.CompressedImage(), 64, 64, 64, rp, cam, cp.directOpt.PackBitmask(), 0, nullptr, ProfileScope::CompressedRender);
            qualityEval.EvaluateImage(cmd, resources, 0, 10.0f, true);
            uint64_t fv = ctx.EndAndSubmitCommands(cmd);
            ctx.WaitForFenceValue(fv);
            qualityEval.CollectResults(resources, 0, true, false);
            renderer.CollectDirectStats(resources, 0);

            const auto& qm = qualityEval.GetLatestMetrics();
            const auto& ds = renderer.GetLatestDirectStats();
            std::cout << "[M4 vs M5 Equivalence] ImgRMSE=" << qm.imageRmse
                      << ", ImgMaxErr=" << qm.imageMaxError
                      << " | M5 FastHit=" << std::fixed << std::setprecision(1) << ds.FastPathHitRatePct()
                      << "%, CacheHit=" << ds.BlockCacheHitRatePct() << "%\n";

            if (!qm.imageValid || qm.imageRmse > 1e-4 || qm.imageMaxError > 2e-3) {
                std::cerr << "[FAIL] M4 and M5 rendered outputs diverged beyond FP tolerance!\n";
                return 1;
            }
            if (!ds.valid || ds.fastPathHits == 0 || ds.blockCacheHits == 0) {
                std::cerr << "[FAIL] M5 Direct Decode telemetry counters did not record hits!\n";
                return 1;
            }
        }

        // ---------------------------------------------------------------
        // Test 2: All 13 modes M0..M12 on 64^3 Animated Smoke (Direct & SW)
        // ---------------------------------------------------------------
        for (uint32_t mi = 0; mi < static_cast<uint32_t>(CompressionMode::Count); ++mi) {
            CompressionMode mode = static_cast<CompressionMode>(mi);
            if (mode == CompressionMode::M1_BC7_HW && env.bc7HwBackend == BC7HardwareBackend::None) continue;

            std::vector<DecodeMethod> dms = ModeSupportsDecodeMethodToggle(mode)
                ? std::vector<DecodeMethod>{ DecodeMethod::Software, DecodeMethod::Direct }
                : std::vector<DecodeMethod>{ IsModeDirectDecode(mode, DecodeMethod::Direct) ? DecodeMethod::Direct : DecodeMethod::Software };

            for (DecodeMethod dm : dms) {
                ResourceConfig cfg{};
                cfg.width = 64; cfg.height = 64; cfg.depth = 64;
                cfg.renderWidth = rp.renderWidth; cfg.renderHeight = rp.renderHeight;
                cfg.mode = mode;
                cfg.decodeMethod = dm;
                cfg.m10Packing = M10PackingMode::Tight35Byte;
                cfg.enableQualityEval = true;

                std::string err;
                if (!resources.ApplyConfig(cfg, err)) {
                    std::cerr << "[FAIL] ApplyConfig(" << CompressionModeShortName(mode) << "): " << err << "\n";
                    return 1;
                }

                VolumeParams vp{};
                vp.width = 64; vp.height = 64; vp.depth = 64;
                vp.pattern = VolumePattern::AnimatedSmoke;
                vp.time = 0.75f;

                CodecParams cp{};
                cp.mode = mode;
                cp.decodeMethod = dm;
                cp.cgFitting = ControlGridFittingMethod::LeastSquaresQuantRefine;
                cp.m10Packing = M10PackingMode::Tight35Byte;
                cp.adaptiveErrorThresholdRmse = 0.008f;

                auto* cmd = ctx.BeginSingleTimeCommands();
                const uint32_t slot = profiler.BeginFrame(cmd, mi, mode, dm);

                generator.Generate(cmd, resources.SourceVolume(), vp, &profiler);
                compression.Execute(cmd, resources, cp, 0, &profiler);

                SampleBinding baseB{ &resources.SourceVolume(), nullptr, VolumeSampleKind::Texture3D, 1.0f, 1.0f, 4, 32 };
                SampleBinding compB = compression.GetCompressedSampleBinding(resources, cp);
                renderer.RenderRaymarch(cmd, resources, baseB, resources.BaselineImage(), 64, 64, 64, rp, cam, 0u, 0, &profiler, ProfileScope::BaselineRender);
                renderer.RenderRaymarch(cmd, resources, compB, resources.CompressedImage(), 64, 64, 64, rp, cam, cp.directOpt.PackBitmask() & ~16u, 0, &profiler, ProfileScope::CompressedRender);
                renderer.RenderSlice(cmd, compB, resources.SourceVolume(), resources.SliceCompressedImage(), 64, 64, 64, rp);
                qualityEval.EvaluateVolume(cmd, resources, compB, 0, false, &profiler);
                qualityEval.EvaluateImage(cmd, resources, 0, 10.0f, true);

                profiler.EndFrame(cmd);
                uint64_t fv = ctx.EndAndSubmitCommands(cmd);
                profiler.MarkSubmitted(slot, fv);
                ctx.WaitForFenceValue(fv);
                profiler.CollectCompleted(fv);
                qualityEval.CollectResults(resources, 0, true, false);
                if (mode == CompressionMode::M12_AdaptiveVBC3D) {
                    compression.GetAdaptiveCodec().CollectStats(resources, 0);
                }

                const auto& qm = qualityEval.GetLatestMetrics();
                std::cout << "[" << CompressionModeShortName(mode) << "/" << DecodeMethodName(dm)
                          << "] VolPSNR=" << std::setprecision(2) << qm.psnr
                          << " dB, DenPSNR=" << qm.densityPsnr
                          << " dB, NE-PSNR=" << qm.nonEmptyPsnr
                          << " dB, ImgPSNR=" << qm.imagePsnr << " dB";
                if (mode == CompressionMode::M12_AdaptiveVBC3D) {
                    const auto& as = compression.GetAdaptiveCodec().GetLatestStats();
                    std::cout << " | Empty=" << std::setprecision(1) << as.EmptyBlockRatioPct()
                              << "% Payload=" << FormatBytes(as.actualPayloadBytes);
                    if (!as.valid || as.totalBlocks != 512) {
                        std::cerr << "\n[FAIL] M12 AdaptiveStats invalid!\n";
                        return 1;
                    }
                }
                std::cout << "\n";

                if (!qm.valid || !qm.imageValid) {
                    std::cerr << "[FAIL] Invalid quality metrics for " << CompressionModeShortName(mode) << "\n";
                    return 1;
                }
                if (mode != CompressionMode::M0_Baseline && qm.psnr < 25.0) {
                    std::cerr << "[FAIL] Unexpectedly low PSNR for " << CompressionModeShortName(mode) << ": " << qm.psnr << "\n";
                    return 1;
                }
                if (GPUProfiler::IsDecodeIntegrated(mode, dm)) {
                    auto decOpt = profiler.GetLatestFrame().scopeMs[static_cast<size_t>(ProfileScope::Decode)];
                    if (decOpt.has_value()) {
                        std::cerr << "[FAIL] Integrated decode mode reported numeric Decode_ms!\n";
                        return 1;
                    }
                }
            }
        }

        // ---------------------------------------------------------------
        // Test 3: Control Grid LS Fitting vs Direct Sampling & M10 Tight 35B vs Aligned 36B
        // ---------------------------------------------------------------
        {
            auto evalCG = [&](CompressionMode mode, ControlGridFittingMethod fit, M10PackingMode pack) -> double {
                ResourceConfig cfg{};
                cfg.width = 64; cfg.height = 64; cfg.depth = 64;
                cfg.renderWidth = 64; cfg.renderHeight = 64;
                cfg.mode = mode; cfg.decodeMethod = DecodeMethod::Direct; cfg.m10Packing = pack;
                cfg.enableQualityEval = true;
                std::string err;
                resources.ApplyConfig(cfg, err);

                VolumeParams vp{}; vp.width = vp.height = vp.depth = 64; vp.pattern = VolumePattern::AnimatedSmoke; vp.time = 0.75f;
                CodecParams cp{}; cp.mode = mode; cp.decodeMethod = DecodeMethod::Direct; cp.cgFitting = fit; cp.m10Packing = pack;

                auto* cmd = ctx.BeginSingleTimeCommands();
                generator.Generate(cmd, resources.SourceVolume(), vp);
                compression.Execute(cmd, resources, cp, 0);
                auto compB = compression.GetCompressedSampleBinding(resources, cp);
                qualityEval.EvaluateVolume(cmd, resources, compB, 0, false);
                uint64_t fv = ctx.EndAndSubmitCommands(cmd);
                ctx.WaitForFenceValue(fv);
                qualityEval.CollectResults(resources, 0, false, false);
                return qualityEval.GetLatestMetrics().psnr;
            };

            const double psnrDirectSamp = evalCG(CompressionMode::M10_ControlGrid_8_3, ControlGridFittingMethod::DirectSampling, M10PackingMode::Tight35Byte);
            const double psnrLS         = evalCG(CompressionMode::M10_ControlGrid_8_3, ControlGridFittingMethod::LeastSquares, M10PackingMode::Tight35Byte);
            const double psnrLSRefTight = evalCG(CompressionMode::M10_ControlGrid_8_3, ControlGridFittingMethod::LeastSquaresQuantRefine, M10PackingMode::Tight35Byte);
            const double psnrLSRefAlign = evalCG(CompressionMode::M10_ControlGrid_8_3, ControlGridFittingMethod::LeastSquaresQuantRefine, M10PackingMode::Aligned36Byte);

            std::cout << "[M10 CG Fitting] DirectSample=" << psnrDirectSamp
                      << " dB | LS=" << psnrLS
                      << " dB | LS+Refine(35B Tight)=" << psnrLSRefTight
                      << " dB | LS+Refine(36B Aligned)=" << psnrLSRefAlign << " dB\n";

            if (psnrLS <= psnrDirectSamp) {
                std::cerr << "[FAIL] Least Squares Fitting did not beat Direct Sampling!\n";
                return 1;
            }
            if (std::abs(psnrLSRefTight - psnrLSRefAlign) > 1e-4) {
                std::cerr << "[FAIL] M10 Tight 35B and Aligned 36B PSNR mismatch!\n";
                return 1;
            }
        }

        // ---------------------------------------------------------------
        // Test 4: Non-multiple-of-4/8 boundary test (37 x 29 x 19)
        // ---------------------------------------------------------------
        {
            const CompressionMode edgeModes[] = {
                CompressionMode::M2_BC7_SW,
                CompressionMode::M5_VBC3D_DirectOpt,
                CompressionMode::M6_VBC3D_2Bit,
                CompressionMode::M10_ControlGrid_8_3,
                CompressionMode::M12_AdaptiveVBC3D
            };
            for (CompressionMode m : edgeModes) {
                ResourceConfig cfg{};
                cfg.width = 37; cfg.height = 29; cfg.depth = 19;
                cfg.renderWidth = 160; cfg.renderHeight = 90;
                cfg.mode = m; cfg.decodeMethod = DecodeMethod::Direct; cfg.enableQualityEval = true;
                std::string err;
                if (!resources.ApplyConfig(cfg, err)) {
                    std::cerr << "[FAIL] Non-mul4/8 ApplyConfig: " << err << "\n";
                    return 1;
                }
                VolumeParams vp{}; vp.width = 37; vp.height = 29; vp.depth = 19; vp.pattern = VolumePattern::GradientX;
                CodecParams cp{}; cp.mode = m; cp.decodeMethod = DecodeMethod::Direct;

                auto* cmd = ctx.BeginSingleTimeCommands();
                generator.Generate(cmd, resources.SourceVolume(), vp);
                compression.Execute(cmd, resources, cp, 0);
                auto compB = compression.GetCompressedSampleBinding(resources, cp);
                qualityEval.EvaluateVolume(cmd, resources, compB, 0, false);
                uint64_t fv = ctx.EndAndSubmitCommands(cmd);
                ctx.WaitForFenceValue(fv);
                qualityEval.CollectResults(resources, 0, false, false);
                const auto& qm = qualityEval.GetLatestMetrics();
                std::cout << "[NonMul 37x29x19 " << CompressionModeShortName(m) << "] PSNR=" << qm.psnr << " dB\n";
                if (!qm.valid || qm.psnr < 28.0) {
                    std::cerr << "[FAIL] Non-mul quality failed for " << CompressionModeShortName(m) << "\n";
                    return 1;
                }
            }
        }

        // Verify ZERO D3D12 Debug Layer errors
        const uint64_t dbgErrs = ctx.GetDebugErrorCount();
        if (dbgErrs > 0) {
            std::cerr << "[FAIL] D3D12 Debug Layer reported " << dbgErrs << " error(s):\n";
            for (const auto& s : ctx.PopDebugMessages()) std::cerr << "  " << s << "\n";
            return 1;
        }
        std::cout << "[PASS] CompressionTests: M0-M12, M4==M5 equivalence, CG LS fitting, M10 35B/36B, Adaptive Prefix Sum, and Debug Layer (0 errors) passed!\n";

        qualityEval.Shutdown();
        renderer.Shutdown();
        compression.Shutdown();
        generator.Shutdown();
        resources.Shutdown();
        profiler.Shutdown(&memTracker);
        ctx.Shutdown();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[EXCEPTION] " << e.what() << "\n";
        return 1;
    }
}
