#include "Application.h"
#include <chrono>
#include <iostream>
#include <fstream>
#include <filesystem>
#include <iomanip>

namespace rvc {

namespace {

LRESULT CALLBACK StaticWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    Application* app = nullptr;
    if (msg == WM_NCCREATE) {
        auto* cs = reinterpret_cast<CREATESTRUCTW*>(lParam);
        app = reinterpret_cast<Application*>(cs->lpCreateParams);
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(app));
    } else {
        app = reinterpret_cast<Application*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    }
    if (app) return app->HandleMessage(hwnd, msg, wParam, lParam);
    return DefWindowProcW(hwnd, msg, wParam, lParam);
}

} // namespace

LRESULT Application::HandleMessage(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    if (m_ui.HandleWndProc(hwnd, msg, wParam, lParam)) return 1;

    switch (msg) {
        case WM_SIZE:
            if (wParam != SIZE_MINIMIZED) {
                m_windowWidth = LOWORD(lParam);
                m_windowHeight = HIWORD(lParam);
                if (m_ctx.GetDevice() && m_windowWidth > 0 && m_windowHeight > 0) {
                    m_ctx.ResizeSwapChain(m_windowWidth, m_windowHeight);
                }
            }
            return 0;
        case WM_DESTROY:
            m_running = false;
            PostQuitMessage(0);
            return 0;
        default:
            return DefWindowProcW(hwnd, msg, wParam, lParam);
    }
}

bool Application::InitEngine(HWND hwnd, uint32_t winW, uint32_t winH, const LaunchOptions& opts) {
    m_volParams.width = m_volParams.height = m_volParams.depth = opts.initialResolution;

    if (!m_ctx.Initialize(hwnd, winW, winH, opts.enableDebugLayer)) return false;

    if (m_ctx.GetEnvironmentInfo().bc7HwBackend != BC7HardwareBackend::None) {
        m_codecParams.mode = CompressionMode::M5_VBC3D_DirectOpt;
    } else {
        m_codecParams.mode = CompressionMode::M2_BC7_SW;
        m_uiState.errorBanner = m_ctx.GetEnvironmentInfo().bc7HwReason;
    }

    m_profiler.Initialize(m_ctx.GetDevice(), m_ctx.GetCommandQueue(), &m_memTracker);
    m_resources.Initialize(&m_ctx, &m_memTracker);
    m_generator.Initialize(&m_ctx);
    m_compression.Initialize(&m_ctx);
    m_renderer.Initialize(&m_ctx);
    m_qualityEval.Initialize(&m_ctx);

    ApplyCurrentResourceConfig();

    if (hwnd != nullptr) m_ui.Initialize(hwnd, &m_ctx);
    return true;
}

void Application::ShutdownEngine() {
    m_ctx.WaitForGpu();
    m_ui.Shutdown();
    m_qualityEval.Shutdown();
    m_renderer.Shutdown();
    m_compression.Shutdown();
    m_generator.Shutdown();
    m_resources.Shutdown();
    m_profiler.Shutdown(&m_memTracker);
    m_ctx.Shutdown();
}

void Application::ApplyCurrentResourceConfig() {
    ResourceConfig cfg{};
    cfg.width = m_volParams.width;
    cfg.height = m_volParams.height;
    cfg.depth = m_volParams.depth;
    cfg.renderWidth = m_renderParams.renderWidth;
    cfg.renderHeight = m_renderParams.renderHeight;
    cfg.mode = m_codecParams.mode;
    cfg.decodeMethod = m_codecParams.decodeMethod;
    cfg.m10Packing = m_codecParams.m10Packing;
    cfg.standaloneBenchmark = false;
    cfg.enableQualityEval = m_uiState.enableQualityEvaluation;
    cfg.enableTemporalError = m_uiState.enableTemporalError;

    std::string err;
    if (!m_resources.ApplyConfig(cfg, err)) {
        m_uiState.errorBanner = err;
        const auto& active = m_resources.GetConfig();
        m_volParams.width = active.width;
        m_volParams.height = active.height;
        m_volParams.depth = active.depth;
        m_codecParams.mode = active.mode;
        m_codecParams.decodeMethod = active.decodeMethod;
        m_codecParams.m10Packing = active.m10Packing;
    } else {
        m_uiState.errorBanner.clear();
        m_qualityEval.ResetMetrics();
        m_renderer.ResetDirectStats();
        m_compression.GetAdaptiveCodec().ResetStats();
        for (uint32_t i = 0; i < kFrameCount; ++i) {
            m_qualitySlotPending[i] = false;
            m_directStatsSlotPending[i] = false;
            m_adaptiveStatsSlotPending[i] = false;
        }
    }
}

void Application::RenderOneInteractiveFrame(float dt) {
    const uint64_t completedFence = m_ctx.GetCompletedFenceValue();
    m_profiler.CollectCompleted(completedFence);
    m_memTracker.UpdateDxgiVideoMemoryInfo(m_ctx.GetAdapter());

    for (uint32_t s = 0; s < kFrameCount; ++s) {
        if (m_slotFences[s] <= completedFence) {
            if (m_qualitySlotPending[s]) {
                m_qualityEval.CollectResults(m_resources, s, m_qualitySlotHadImage[s], m_qualitySlotHadTemporal[s]);
                m_qualitySlotPending[s] = false;
            }
            if (m_directStatsSlotPending[s]) {
                m_renderer.CollectDirectStats(m_resources, s);
                m_directStatsSlotPending[s] = false;
            }
            if (m_adaptiveStatsSlotPending[s]) {
                m_compression.GetAdaptiveCodec().CollectStats(m_resources, s);
                m_adaptiveStatsSlotPending[s] = false;
            }
        }
    }

    if (m_volParams.playing) m_volParams.time += dt;

    m_ctx.BeginFrame();
    auto* cmd = m_ctx.GetCommandList();
    const uint32_t profSlot = m_profiler.BeginFrame(cmd, m_frameIndex, m_codecParams.mode, m_codecParams.decodeMethod);
    const uint32_t ringSlot = static_cast<uint32_t>(m_frameIndex % kFrameCount);

    const uint32_t W = m_volParams.width, H = m_volParams.height, D = m_volParams.depth;

    if (m_volParams.playing || m_frameIndex == 0 || m_volParams.recompressWhenPaused) {
        m_generator.Generate(cmd, m_resources.SourceVolume(), m_volParams, &m_profiler);
        m_compression.Execute(cmd, m_resources, m_codecParams, ringSlot, &m_profiler);
    }

    const SampleBinding baselineBinding{ &m_resources.SourceVolume(), nullptr, VolumeSampleKind::Texture3D, 1.0f, 1.0f, 4, 32 };
    const SampleBinding compressedBinding = m_compression.GetCompressedSampleBinding(m_resources, m_codecParams);
    const uint32_t optMask = m_codecParams.directOpt.PackBitmask();

    if (m_renderParams.viewMode == ViewMode::VolumeSlice) {
        m_renderer.RenderSlice(cmd, baselineBinding, m_resources.SourceVolume(), m_resources.SliceBaselineImage(), W, H, D, m_renderParams);
        m_renderer.RenderSlice(cmd, compressedBinding, m_resources.SourceVolume(), m_resources.SliceCompressedImage(), W, H, D, m_renderParams);
    } else {
        m_renderer.RenderRaymarch(cmd, m_resources, baselineBinding, m_resources.BaselineImage(), W, H, D, m_renderParams, m_camera, 0u, ringSlot, &m_profiler, ProfileScope::BaselineRender);
        m_renderer.RenderRaymarch(cmd, m_resources, compressedBinding, m_resources.CompressedImage(), W, H, D, m_renderParams, m_camera, optMask, ringSlot, &m_profiler, ProfileScope::CompressedRender);
    }

    bool didImgEval = false;
    bool didTemporal = false;
    if (m_uiState.enableQualityEvaluation) {
        const bool canTemp = m_uiState.enableTemporalError && m_qualityEval.HasTemporalHistory();
        m_qualityEval.EvaluateVolume(cmd, m_resources, compressedBinding, ringSlot, m_uiState.enableTemporalError, &m_profiler);
        didTemporal = canTemp && m_resources.PrevDecodedVolume().IsValid();

        if (m_renderParams.viewMode != ViewMode::VolumeSlice) {
            const bool heatmap = (m_renderParams.viewMode != ViewMode::Difference);
            m_qualityEval.EvaluateImage(cmd, m_resources, ringSlot, m_renderParams.errorGain, heatmap);
            didImgEval = true;
        }
        if (m_uiState.enableTemporalError) m_qualityEval.SaveTemporalHistory(cmd, m_resources);
    }

    m_resources.BaselineImage().Transition(cmd, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    m_resources.CompressedImage().Transition(cmd, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    m_resources.DifferenceImage().Transition(cmd, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    m_resources.SliceBaselineImage().Transition(cmd, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    m_resources.SliceCompressedImage().Transition(cmd, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

    ID3D12Resource* backBuffer = m_ctx.GetCurrentBackBuffer();
    D3D12_RESOURCE_BARRIER toRt{};
    toRt.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    toRt.Transition.pResource = backBuffer;
    toRt.Transition.StateBefore = D3D12_RESOURCE_STATE_PRESENT;
    toRt.Transition.StateAfter = D3D12_RESOURCE_STATE_RENDER_TARGET;
    toRt.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    cmd->ResourceBarrier(1, &toRt);

    auto rtv = m_ctx.GetCurrentBackBufferRtv();
    const float clearColor[4] = { 0.06f, 0.07f, 0.09f, 1.0f };
    cmd->ClearRenderTargetView(rtv, clearColor, 0, nullptr);
    cmd->OMSetRenderTargets(1, &rtv, FALSE, nullptr);

    m_ui.Render(cmd);

    D3D12_RESOURCE_BARRIER toPresent{};
    toPresent.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    toPresent.Transition.pResource = backBuffer;
    toPresent.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
    toPresent.Transition.StateAfter = D3D12_RESOURCE_STATE_PRESENT;
    toPresent.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    cmd->ResourceBarrier(1, &toPresent);

    m_profiler.EndFrame(cmd);
    const uint64_t signaledFence = m_ctx.EndFrameAndPresent(m_renderParams.vsync);

    m_profiler.MarkSubmitted(profSlot, signaledFence);
    m_slotFences[ringSlot] = signaledFence;
    if (m_uiState.enableQualityEvaluation) {
        m_qualitySlotPending[ringSlot] = true;
        m_qualitySlotHadImage[ringSlot] = didImgEval;
        m_qualitySlotHadTemporal[ringSlot] = didTemporal;
    }
    if (m_codecParams.directOpt.enableDebugCounters && static_cast<uint32_t>(compressedBinding.kind) >= 3u) {
        m_directStatsSlotPending[ringSlot] = true;
    }
    if (m_codecParams.mode == CompressionMode::M12_AdaptiveVBC3D) {
        m_adaptiveStatsSlotPending[ringSlot] = true;
    }

    ++m_frameIndex;
}

int Application::Run(HINSTANCE hInstance, const LaunchOptions& opts) {
    if (opts.headlessSmoke || opts.headlessBenchmark || !opts.captureShowcaseDir.empty() || opts.benchmark2048 || opts.benchmarkOpt || !opts.rawVolumePath.empty()) return RunHeadless(opts);

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = StaticWndProc;
    wc.hInstance = hInstance;
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.lpszClassName = L"RealtimeVolumeCompressionWindow";
    RegisterClassExW(&wc);

    RECT rc{ 0, 0, static_cast<LONG>(m_windowWidth), static_cast<LONG>(m_windowHeight) };
    AdjustWindowRect(&rc, WS_OVERLAPPEDWINDOW, FALSE);

    m_hwnd = CreateWindowExW(
        0, wc.lpszClassName, L"Realtime Volume Compression Lab v2.0 (D3D12)",
        WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT,
        rc.right - rc.left, rc.bottom - rc.top,
        nullptr, nullptr, hInstance, this);

    if (!m_hwnd) return 1;
    if (!InitEngine(m_hwnd, m_windowWidth, m_windowHeight, opts)) return 1;

    ShowWindow(m_hwnd, SW_SHOWDEFAULT);
    UpdateWindow(m_hwnd);
    m_running = true;

    auto prevTime = std::chrono::high_resolution_clock::now();
    float smoothedFps = 60.0f;

    MSG msg{};
    while (m_running) {
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
            if (msg.message == WM_QUIT) m_running = false;
        }
        if (!m_running) break;

        auto now = std::chrono::high_resolution_clock::now();
        float dt = std::clamp(std::chrono::duration<float>(now - prevTime).count(), 0.0001f, 0.1f);
        prevTime = now;
        smoothedFps = smoothedFps * 0.92f + (1.0f / dt) * 0.08f;

        m_ui.BeginFrame();
        UIActions actions = m_ui.Draw(
            m_ctx, m_memTracker, m_profiler, m_resources,
            m_volParams, m_codecParams, m_renderParams, m_camera,
            m_qualityEval.GetLatestMetrics(),
            m_renderer.GetLatestDirectStats(),
            m_compression.GetAdaptiveCodec().GetLatestStats(),
            m_samplingResult, m_benchRunner,
            m_uiState, smoothedFps);

        if (actions.requestResetCamera) m_camera = CameraState{};
        if (actions.requestResetPeakMemory) m_memTracker.ResetPeak();
        if (actions.requestStepOneFrame) { m_volParams.time += 1.0f / 60.0f; m_volParams.recompressWhenPaused = true; }
        if (actions.requestReallocateResources) ApplyCurrentResourceConfig();
        if (actions.requestResetProfiler) m_profiler.ResetHistory();

        RenderOneInteractiveFrame(dt);

        if (actions.requestRunSamplingBenchmark) {
            m_samplingResult = m_renderer.RunSamplingBenchmark(m_ctx, m_resources, m_compression, m_codecParams, m_profiler);
        }

        if (actions.requestRunAutoBenchmark) {
            BenchmarkConfig bc{};
            bc.resolutions.clear();
            if (m_uiState.benchRes64)   bc.resolutions.push_back(64);
            if (m_uiState.benchRes128)  bc.resolutions.push_back(128);
            if (m_uiState.benchRes256)  bc.resolutions.push_back(256);
            if (m_uiState.benchRes512)  bc.resolutions.push_back(512);
            if (m_uiState.benchRes1024) bc.resolutions.push_back(1024);
            if (bc.resolutions.empty()) bc.resolutions.push_back(m_volParams.width);

            bc.modes.clear();
            for (int i = 0; i < static_cast<int>(CompressionMode::Count); ++i) {
                if (m_uiState.benchModes[i]) bc.modes.push_back(static_cast<CompressionMode>(i));
            }
            if (bc.modes.empty()) bc.modes.push_back(m_codecParams.mode);

            bc.patterns.clear();
            for (int i = 0; i < static_cast<int>(VolumePattern::Count); ++i) {
                if (m_uiState.benchPatterns[i]) bc.patterns.push_back(static_cast<VolumePattern>(i));
            }
            if (bc.patterns.empty()) bc.patterns.push_back(m_volParams.pattern);

            bc.benchmarkBothSwAndDirect = m_uiState.benchBothSwAndDirect;
            bc.warmupFrames = static_cast<uint32_t>(std::max(m_uiState.benchWarmupFrames, 1));
            bc.measureFrames = static_cast<uint32_t>(std::max(m_uiState.benchMeasureFrames, 1));
            bc.runQualityPassSeparately = m_uiState.benchSeparateQuality;
#ifdef RVC_BENCHMARK_DIR
            bc.outputDir = RVC_BENCHMARK_DIR;
#endif
            m_benchRunner.Run(
                m_ctx, m_memTracker, m_profiler, m_resources,
                m_generator, m_compression, m_renderer, m_qualityEval,
                m_volParams, m_codecParams, m_renderParams, m_camera,
                bc, m_uiState.statusMessage);
        }
    }

    ShutdownEngine();
    DestroyWindow(m_hwnd);
    UnregisterClassW(wc.lpszClassName, hInstance);
    return 0;
}

int Application::RunHeadless(const LaunchOptions& opts) {
    if (!InitEngine(nullptr, kDefaultRenderWidth, kDefaultRenderHeight, opts)) {
        std::cerr << "Failed to initialize headless D3D12 engine.\n";
        return 1;
    }

    const auto& env = m_ctx.GetEnvironmentInfo();
    std::cout << "GPU: " << env.gpuName << " | Driver: " << env.driverVersion << "\n";
    std::cout << "BC7 HW Backend: " << env.bc7HwReason << "\n";

    int exitCode = 0;

    if (opts.headlessSmoke) {
        for (uint32_t mi = 0; mi < static_cast<uint32_t>(CompressionMode::Count); ++mi) {
            CompressionMode m = static_cast<CompressionMode>(mi);
            if (m == CompressionMode::M1_BC7_HW && env.bc7HwBackend == BC7HardwareBackend::None) continue;

            m_codecParams.mode = m;
            m_codecParams.decodeMethod = DecodeMethod::Direct;
            m_codecParams.directOpt.enableDebugCounters = true;
            ApplyCurrentResourceConfig();
            m_profiler.ResetHistory();

            for (uint32_t f = 0; f < opts.smokeFrames; ++f) {
                m_volParams.time = static_cast<float>(f) / 60.0f;
                auto* cmd = m_ctx.BeginSingleTimeCommands();
                const uint32_t slot = m_profiler.BeginFrame(cmd, f, m, m_codecParams.decodeMethod);
                m_generator.Generate(cmd, m_resources.SourceVolume(), m_volParams, &m_profiler);
                m_compression.Execute(cmd, m_resources, m_codecParams, 0, &m_profiler);
                SampleBinding baseB{ &m_resources.SourceVolume(), nullptr, VolumeSampleKind::Texture3D, 1.0f, 1.0f, 4, 32 };
                SampleBinding compB = m_compression.GetCompressedSampleBinding(m_resources, m_codecParams);
                m_renderer.RenderRaymarch(cmd, m_resources, baseB, m_resources.BaselineImage(), m_volParams.width, m_volParams.height, m_volParams.depth, m_renderParams, m_camera, 0u, 0, &m_profiler, ProfileScope::BaselineRender);
                m_renderer.RenderRaymarch(cmd, m_resources, compB, m_resources.CompressedImage(), m_volParams.width, m_volParams.height, m_volParams.depth, m_renderParams, m_camera, m_codecParams.directOpt.PackBitmask(), 0, &m_profiler, ProfileScope::CompressedRender);
                m_qualityEval.EvaluateVolume(cmd, m_resources, compB, 0, false, &m_profiler);
                m_qualityEval.EvaluateImage(cmd, m_resources, 0, 10.0f, true);
                m_profiler.EndFrame(cmd);
                uint64_t fv = m_ctx.EndAndSubmitCommands(cmd);
                m_profiler.MarkSubmitted(slot, fv);
                m_ctx.WaitForFenceValue(fv);
                m_profiler.CollectCompleted(fv);
                m_qualityEval.CollectResults(m_resources, 0, true, false);
                m_renderer.CollectDirectStats(m_resources, 0);
                if (m == CompressionMode::M12_AdaptiveVBC3D) m_compression.GetAdaptiveCodec().CollectStats(m_resources, 0);
            }

            const auto& qm = m_qualityEval.GetLatestMetrics();
            const auto encSt = m_profiler.GetStats(ProfileScope::Encode);
            const auto renSt = m_profiler.GetStats(ProfileScope::CompressedRender);
            const auto& ds = m_renderer.GetLatestDirectStats();
            std::cout << std::fixed << std::setprecision(3)
                      << "[" << CompressionModeShortName(m) << "] " << m_volParams.width << "^3"
                      << " | Enc=" << (encSt.hasData ? encSt.avgMs : 0.0) << "ms"
                      << " | Ren=" << (renSt.hasData ? renSt.avgMs : 0.0) << "ms"
                      << " | PSNR=" << std::setprecision(2) << qm.psnr
                      << " | DenPSNR=" << qm.densityPsnr
                      << " | NE-PSNR=" << qm.nonEmptyPsnr
                      << " | ImgPSNR=" << qm.imagePsnr;
            if (ds.valid && static_cast<uint32_t>(m) >= 5) {
                std::cout << " | Fast=" << std::setprecision(1) << ds.FastPathHitRatePct()
                          << "% Cache=" << ds.BlockCacheHitRatePct() << "%";
            }
            std::cout << "\n";
        }
    }

    if (!opts.captureShowcaseDir.empty()) {
        std::filesystem::create_directories(opts.captureShowcaseDir);
        auto saveTexF16 = [&](GpuResource& tex, const std::string& filename) {
            const uint32_t rw = static_cast<uint32_t>(tex.desc.Width);
            const uint32_t rh = tex.desc.Height;
            D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
            UINT numRows = 0;
            UINT64 rowSizeInBytes = 0, totalBytes = 0;
            m_ctx.GetDevice()->GetCopyableFootprints(&tex.desc, 0, 1, 0, &fp, &numRows, &rowSizeInBytes, &totalBytes);

            D3D12_HEAP_PROPERTIES hp{};
            hp.Type = D3D12_HEAP_TYPE_READBACK;
            D3D12_RESOURCE_DESC bd{};
            bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            bd.Width = totalBytes;
            bd.Height = 1;
            bd.DepthOrArraySize = 1;
            bd.MipLevels = 1;
            bd.SampleDesc.Count = 1;
            bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

            ComPtr<ID3D12Resource> rb;
            ThrowIfFailed(m_ctx.GetDevice()->CreateCommittedResource(
                &hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb)),
                "Create showcase readback buffer");

            auto* cmd = m_ctx.BeginSingleTimeCommands();
            tex.Transition(cmd, D3D12_RESOURCE_STATE_COPY_SOURCE);
            D3D12_TEXTURE_COPY_LOCATION srcLoc{};
            srcLoc.pResource = tex.resource.Get();
            srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            srcLoc.SubresourceIndex = 0;
            D3D12_TEXTURE_COPY_LOCATION dstLoc{};
            dstLoc.pResource = rb.Get();
            dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            dstLoc.PlacedFootprint = fp;
            cmd->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);
            uint64_t fv = m_ctx.EndAndSubmitCommands(cmd);
            m_ctx.WaitForFenceValue(fv);

            void* mapped = nullptr;
            D3D12_RANGE rr{ 0, static_cast<SIZE_T>(totalBytes) };
            ThrowIfFailed(rb->Map(0, &rr, &mapped));
            std::ofstream ofs(opts.captureShowcaseDir + "/" + filename, std::ios::binary);
            const uint8_t* ptr = static_cast<const uint8_t*>(mapped);
            const size_t tightRow = static_cast<size_t>(rw) * 8u; // R16G16B16A16_FLOAT
            for (uint32_t y = 0; y < rh; ++y) {
                ofs.write(reinterpret_cast<const char*>(ptr + static_cast<size_t>(y) * fp.Footprint.RowPitch), tightRow);
            }
            D3D12_RANGE wr{ 0, 0 };
            rb->Unmap(0, &wr);
        };

        struct ShowcaseJob {
            const char* name;
            VolumePattern pattern;
            float timeSec;
            float camYaw;
            float camPitch;
            float camDist;
            CompressionMode mode;
            DecodeMethod decodeMethod;
            float adaptiveRmse;
            float densityScale;
        };
        const ShowcaseJob jobs[] = {
            { "smoke_m11",     VolumePattern::AnimatedSmoke, 1.2f, 0.55f, 0.30f, 1.75f, CompressionMode::M11_ControlGrid_8_2, DecodeMethod::Software, 0.008f, 4.5f },
            { "smoke_m9_t0",   VolumePattern::AnimatedSmoke, 0.0f, 0.55f, 0.30f, 1.75f, CompressionMode::M9_ControlGrid_8_4,  DecodeMethod::Software, 0.008f, 4.5f },
            { "vortex_m10",    VolumePattern::Vortex,        1.0f, 0.40f, 0.38f, 1.85f, CompressionMode::M10_ControlGrid_8_3, DecodeMethod::Software, 0.008f, 5.5f },
            { "metaballs_m12", VolumePattern::Metaballs,     0.9f, 0.70f, 0.28f, 1.75f, CompressionMode::M12_AdaptiveVBC3D,   DecodeMethod::Software, 0.008f, 6.0f },
        };

        for (const auto& j : jobs) {
            m_volParams.pattern = j.pattern;
            m_volParams.time = j.timeSec;
            m_codecParams.mode = j.mode;
            m_codecParams.decodeMethod = j.decodeMethod;
            m_codecParams.adaptiveErrorThresholdRmse = j.adaptiveRmse;
            m_camera.yaw = j.camYaw;
            m_camera.pitch = j.camPitch;
            m_camera.distance = j.camDist;
            m_renderParams.densityScale = j.densityScale;
            m_renderParams.backgroundColor[0] = 0.025f;
            m_renderParams.backgroundColor[1] = 0.032f;
            m_renderParams.backgroundColor[2] = 0.048f;
            ApplyCurrentResourceConfig();
            m_profiler.ResetHistory();

            for (uint32_t f = 0; f < 45; ++f) {
                auto* cmd = m_ctx.BeginSingleTimeCommands();
                const uint32_t slot = m_profiler.BeginFrame(cmd, f, j.mode, j.decodeMethod);
                m_generator.Generate(cmd, m_resources.SourceVolume(), m_volParams, &m_profiler);
                m_compression.Execute(cmd, m_resources, m_codecParams, 0, &m_profiler);
                SampleBinding baseB{ &m_resources.SourceVolume(), nullptr, VolumeSampleKind::Texture3D, 1.0f, 1.0f, 4, 32 };
                SampleBinding compB = m_compression.GetCompressedSampleBinding(m_resources, m_codecParams);
                m_renderer.RenderRaymarch(cmd, m_resources, baseB, m_resources.BaselineImage(), m_volParams.width, m_volParams.height, m_volParams.depth, m_renderParams, m_camera, 0u, 0, &m_profiler, ProfileScope::BaselineRender);
                m_renderer.RenderRaymarch(cmd, m_resources, compB, m_resources.CompressedImage(), m_volParams.width, m_volParams.height, m_volParams.depth, m_renderParams, m_camera, 0u, 0, &m_profiler, ProfileScope::CompressedRender);
                if (f == 44) {
                    m_qualityEval.EvaluateVolume(cmd, m_resources, compB, 0, false, &m_profiler);
                    m_qualityEval.EvaluateImage(cmd, m_resources, 0, 15.0f, true);
                }
                m_profiler.EndFrame(cmd);
                uint64_t fv = m_ctx.EndAndSubmitCommands(cmd);
                m_profiler.MarkSubmitted(slot, fv);
                m_ctx.WaitForFenceValue(fv);
                m_profiler.CollectCompleted(fv);
                if (f == 44) {
                    m_qualityEval.CollectResults(m_resources, 0, true, false);
                    if (j.mode == CompressionMode::M12_AdaptiveVBC3D) {
                        m_compression.GetAdaptiveCodec().CollectStats(m_resources, 0);
                    }
                }
            }

            saveTexF16(m_resources.BaselineImage(),   std::string(j.name) + "_orig.f16");
            saveTexF16(m_resources.CompressedImage(), std::string(j.name) + "_comp.f16");
            saveTexF16(m_resources.DifferenceImage(), std::string(j.name) + "_diff.f16");

            const auto& qm = m_qualityEval.GetLatestMetrics();
            const auto encSt = m_profiler.GetStats(ProfileScope::Encode);
            const auto decSt = m_profiler.GetStats(ProfileScope::Decode);
            const auto renSt = m_profiler.GetStats(ProfileScope::CompressedRender);
            const auto& adSt = m_compression.GetAdaptiveCodec().GetLatestStats();
            const auto mem = MemoryTracker::CalculateLogicalMetrics(
                m_volParams.width, m_volParams.height, m_volParams.depth,
                j.mode, 0, j.decodeMethod, m_codecParams.m10Packing,
                (j.mode == CompressionMode::M12_AdaptiveVBC3D) ? &adSt : nullptr);

            std::cout << std::fixed << std::setprecision(3)
                      << "[SHOWCASE] " << j.name
                      << " | Ratio=" << std::setprecision(2) << mem.effectiveCompressionRatio << ":1"
                      << " | TotalMiB=" << std::setprecision(3) << (static_cast<double>(mem.totalCompressedRepBytes) / (1024.0 * 1024.0))
                      << " | Enc=" << (encSt.hasData ? encSt.avgMs : 0.0) << "ms"
                      << " | Dec=" << (decSt.hasData ? decSt.avgMs : 0.0) << "ms"
                      << " | Ren=" << (renSt.hasData ? renSt.avgMs : 0.0) << "ms"
                      << " | PSNR=" << std::setprecision(2) << qm.psnr << "dB"
                      << " | ImgPSNR=" << qm.imagePsnr << "dB\n";
        }
    }

    if (opts.benchmark2048) {
        constexpr uint32_t kFullDim = 2048u;
        constexpr uint32_t kTileDim = 256u;
        constexpr uint32_t kTilesPerAxis = kFullDim / kTileDim; // 8 -> 512 tiles
        constexpr uint64_t kOrigBytes = static_cast<uint64_t>(kFullDim) * kFullDim * kFullDim * 4ULL; // 32.0 GiB

        auto createStandaloneBuf = [&](GpuResource& out, uint64_t byteSize, uint32_t structStride) -> bool {
            const uint64_t alignedSize = std::max<uint64_t>(AlignUp(byteSize, 16ULL), 16ULL);
            D3D12_HEAP_PROPERTIES hp{};
            hp.Type = D3D12_HEAP_TYPE_DEFAULT;
            D3D12_RESOURCE_DESC desc{};
            desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            desc.Width = alignedSize;
            desc.Height = 1; desc.DepthOrArraySize = 1; desc.MipLevels = 1;
            desc.Format = DXGI_FORMAT_UNKNOWN;
            desc.SampleDesc.Count = 1;
            desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

            ComPtr<ID3D12Resource> res;
            HRESULT hr = m_ctx.GetDevice()->CreateCommittedResource(
                &hp, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&res));
            if (FAILED(hr)) return false;

            out.resource = res;
            out.desc = desc;
            out.state = D3D12_RESOURCE_STATE_COMMON;
            out.srv = m_ctx.AllocateSrvUav();
            out.uav = m_ctx.AllocateSrvUav();

            D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc{};
            srvDesc.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
            srvDesc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            D3D12_UNORDERED_ACCESS_VIEW_DESC uavDesc{};
            uavDesc.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
            if (structStride == 0) {
                srvDesc.Format = DXGI_FORMAT_R32_TYPELESS;
                srvDesc.Buffer.NumElements = static_cast<UINT>(alignedSize / 4ULL);
                srvDesc.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
                uavDesc.Format = DXGI_FORMAT_R32_TYPELESS;
                uavDesc.Buffer.NumElements = static_cast<UINT>(alignedSize / 4ULL);
                uavDesc.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
            } else {
                srvDesc.Format = DXGI_FORMAT_UNKNOWN;
                srvDesc.Buffer.NumElements = static_cast<UINT>(alignedSize / structStride);
                srvDesc.Buffer.StructureByteStride = structStride;
                uavDesc.Format = DXGI_FORMAT_UNKNOWN;
                uavDesc.Buffer.NumElements = static_cast<UINT>(alignedSize / structStride);
                uavDesc.Buffer.StructureByteStride = structStride;
            }
            m_ctx.GetDevice()->CreateShaderResourceView(res.Get(), &srvDesc, out.srv.cpu);
            m_ctx.GetDevice()->CreateUnorderedAccessView(res.Get(), nullptr, &uavDesc, out.uav.cpu);
            return true;
        };

        struct Mode2048Spec {
            CompressionMode mode;
            const char* name;
            VolumeSampleKind sampleKind;
            uint32_t blockSize;
            uint32_t gridSize;
            uint32_t strideBytes;
        };
        const Mode2048Spec specs[] = {
            { CompressionMode::M6_VBC3D_2Bit,       "M6_VBC3D_2Bit",   VolumeSampleKind::VBC3D2BitDirect, 4, 0, 24 },
            { CompressionMode::M7_VBC3D_1Bit,       "M7_VBC3D_1Bit",   VolumeSampleKind::VBC3D1BitDirect, 4, 0, 16 },
            { CompressionMode::M8_ControlGrid_4_2,  "M8_CG_4_2",       VolumeSampleKind::CG_4_2_Direct,   4, 2, 16 },
            { CompressionMode::M9_ControlGrid_8_4,  "M9_CG_8_4",       VolumeSampleKind::CG_8_4_Direct,   8, 4, 72 },
            { CompressionMode::M10_ControlGrid_8_3, "M10_CG_8_3_35B",  VolumeSampleKind::CG_8_3_Direct,   8, 3, 35 },
            { CompressionMode::M11_ControlGrid_8_2, "M11_CG_8_2",      VolumeSampleKind::CG_8_2_Direct,   8, 2, 16 },
            { CompressionMode::M12_AdaptiveVBC3D,   "M12_Adaptive",    VolumeSampleKind::AdaptiveDirect,  8, 0,  0 },
        };

        std::string outDir = "benchmark_results";
#ifdef RVC_BENCHMARK_DIR
        outDir = RVC_BENCHMARK_DIR;
#endif
        std::filesystem::create_directories(outDir);
        const std::string csvPath = outDir + "/benchmark_2048_streaming.csv";
        std::ofstream csv(csvPath);
        csv << "Resolution,Pattern,Mode,DecodeMethod,OriginalBytes,CompressedBytes,MetadataBytes,TotalCompressedBytes,"
            << "EffectiveRatio,BitsPerVoxel,TotalGen_ms,TotalEncode_ms,EncodeThroughput_GBs,"
            << "Render512Steps_ms,Render2048Nyquist_ms,PSNR,DensityPSNR,NonEmptyPSNR\n";

        std::cout << "\n=== 2048^3 (32.0 GiB Raw / 8.59B Voxels) Streaming GPU Benchmark ===\n";
        std::cout << "Tile size: 256^3 (64 MiB working Texture3D) x 512 tiles | Direct Decode Raymarch @ 1280x720\n\n";

        m_volParams.width = kTileDim; m_volParams.height = kTileDim; m_volParams.depth = kTileDim;
        m_volParams.pattern = VolumePattern::AnimatedSmoke;
        m_volParams.time = 0.0f;
        m_codecParams.cgFitting = ControlGridFittingMethod::LeastSquaresQuantRefine;
        m_codecParams.m10Packing = M10PackingMode::Tight35Byte;
        m_codecParams.adaptiveErrorThresholdRmse = (opts.adaptiveRmseOverride > 0.0f) ? opts.adaptiveRmseOverride : 0.008f;

        for (const auto& sp : specs) {
            m_codecParams.mode = sp.mode;
            m_codecParams.decodeMethod = DecodeMethod::Direct;
            ApplyCurrentResourceConfig(); // Allocates 256^3 tile working buffers + eval + render target
            m_profiler.ResetHistory();

            const uint32_t fullBlocks = kFullDim / sp.blockSize;
            const uint32_t tileBlocks = kTileDim / sp.blockSize;
            const uint64_t totalBlocks64 = static_cast<uint64_t>(fullBlocks) * fullBlocks * fullBlocks;

            GpuResource globalMain{};
            GpuResource globalMeta{};
            uint64_t logicalPayloadBytes = 0;
            uint64_t metadataBytes = 0;
            bool allocOk = false;

            if (sp.mode == CompressionMode::M12_AdaptiveVBC3D) {
                metadataBytes = totalBlocks64 * 8ULL; // 128 MiB
                const uint64_t payloadCap = 1536ULL * 1024ULL * 1024ULL; // 1.5 GiB compacted payload capacity
                allocOk = createStandaloneBuf(globalMeta, metadataBytes, 8) &&
                          createStandaloneBuf(globalMain, payloadCap, 0);
            } else {
                logicalPayloadBytes = totalBlocks64 * sp.strideBytes;
                allocOk = createStandaloneBuf(globalMain, logicalPayloadBytes + 16ULL, 0);
            }

            if (!allocOk) {
                std::cout << "[" << sp.name << "] SKIPPED (GPU allocation failed)\n";
                continue;
            }

            SampleBinding globalBinding{};
            globalBinding.resource = &globalMain;
            globalBinding.secondaryMetadata = (sp.mode == CompressionMode::M12_AdaptiveVBC3D) ? &globalMeta : nullptr;
            globalBinding.kind = sp.sampleKind;
            globalBinding.blockSize = sp.blockSize;
            globalBinding.blockStrideBytes = sp.strideBytes;

            double sumGenMs = 0.0;
            double sumEncMs = 0.0;
            double accSumSq = 0.0, accSumAlphaSq = 0.0, accNeSumSq = 0.0, accNeCount = 0.0, accCount = 0.0;
            uint32_t runningPayloadOffset = 0;
            uint64_t m12ActualPayload = 0;
            uint64_t m12LogicalPayload = 0;
            bool payloadOverflow = false;

            // Stream all 512 tiles of 256^3 covering 2048^3
            for (uint32_t tz = 0; tz < kTilesPerAxis && !payloadOverflow; ++tz) {
                for (uint32_t ty = 0; ty < kTilesPerAxis && !payloadOverflow; ++ty) {
                    for (uint32_t tx = 0; tx < kTilesPerAxis && !payloadOverflow; ++tx) {
                        TileDispatchInfo voxelTile{};
                        voxelTile.offset[0] = tx * kTileDim;
                        voxelTile.offset[1] = ty * kTileDim;
                        voxelTile.offset[2] = tz * kTileDim;
                        voxelTile.fullDim[0] = kFullDim;
                        voxelTile.fullDim[1] = kFullDim;
                        voxelTile.fullDim[2] = kFullDim;

                        TileDispatchInfo blockTile{};
                        blockTile.offset[0] = tx * tileBlocks;
                        blockTile.offset[1] = ty * tileBlocks;
                        blockTile.offset[2] = tz * tileBlocks;
                        blockTile.fullDim[0] = fullBlocks;
                        blockTile.fullDim[1] = fullBlocks;
                        blockTile.fullDim[2] = fullBlocks;
                        blockTile.payloadBaseOffset = runningPayloadOffset;

                        auto* cmd = m_ctx.BeginSingleTimeCommands();
                        const uint32_t slot = m_profiler.BeginFrame(cmd, 0, sp.mode, DecodeMethod::Direct);

                        m_generator.Generate(cmd, m_resources.SourceVolume(), m_volParams, &m_profiler, &voxelTile);

                        if (sp.mode == CompressionMode::M6_VBC3D_2Bit || sp.mode == CompressionMode::M7_VBC3D_1Bit) {
                            const uint32_t bits = (sp.mode == CompressionMode::M6_VBC3D_2Bit) ? 2u : 1u;
                            m_compression.GetLowBitCodec().Encode(
                                cmd, m_resources.SourceVolume(), globalMain,
                                kTileDim, kTileDim, kTileDim, bits, m_codecParams.vbc3dAlphaWeight,
                                &m_profiler, &blockTile);
                        } else if (sp.mode == CompressionMode::M12_AdaptiveVBC3D) {
                            m_compression.GetAdaptiveCodec().EncodeTile(
                                cmd, m_resources, globalMeta, globalMain,
                                m_codecParams, 0, blockTile, &m_profiler);
                        } else {
                            m_compression.GetControlGridCodec().Encode(
                                cmd, m_resources.SourceVolume(), globalMain,
                                kTileDim, kTileDim, kTileDim,
                                sp.blockSize, sp.gridSize, sp.strideBytes,
                                m_codecParams.cgFitting, m_codecParams.vbc3dAlphaWeight,
                                &m_profiler, &blockTile);
                        }

                        // Exact voxel-level error evaluation on this 256^3 tile against the full 2048^3 compressed buffer
                        m_qualityEval.EvaluateVolume(cmd, m_resources, globalBinding, 0, false, nullptr, &voxelTile);

                        m_profiler.EndFrame(cmd);
                        const uint64_t fv = m_ctx.EndAndSubmitCommands(cmd);
                        m_profiler.MarkSubmitted(slot, fv);
                        m_ctx.WaitForFenceValue(fv);
                        m_profiler.CollectCompleted(fv);

                        const auto& lastRec = m_profiler.GetLatestFrame();
                        if (auto v = lastRec.scopeMs[static_cast<size_t>(ProfileScope::VolumeGeneration)]; v.has_value()) {
                            sumGenMs += *v;
                        }
                        if (auto v = lastRec.scopeMs[static_cast<size_t>(ProfileScope::Encode)]; v.has_value()) {
                            sumEncMs += *v;
                        }

                        double sSq = 0, sASq = 0, neSq = 0, neCnt = 0, cnt = 0;
                        if (m_qualityEval.ReadRawVolumeAccum(m_resources, 0, sSq, sASq, neSq, neCnt, cnt)) {
                            accSumSq += sSq;
                            accSumAlphaSq += sASq;
                            accNeSumSq += neSq;
                            accNeCount += neCnt;
                            accCount += cnt;
                        }

                        if (sp.mode == CompressionMode::M12_AdaptiveVBC3D) {
                            m_compression.GetAdaptiveCodec().CollectStats(m_resources, 0);
                            const auto& st = m_compression.GetAdaptiveCodec().GetLatestStats();
                            m12ActualPayload += st.actualPayloadBytes;
                            m12LogicalPayload += st.logicalPayloadBytes;
                            const uint64_t nextOff = static_cast<uint64_t>(runningPayloadOffset) + AlignUp(st.actualPayloadBytes, 4ULL);
                            if (nextOff > globalMain.desc.Width - (32ULL * 1024ULL * 1024ULL)) {
                                payloadOverflow = true;
                            } else {
                                runningPayloadOffset = static_cast<uint32_t>(nextOff);
                            }
                        }
                    }
                }
            }

            if (payloadOverflow) {
                std::cout << "[" << sp.name << "] Payload exceeded 1.5 GiB cap.\n";
                globalMain.resource.Reset();
                globalMeta.resource.Reset();
                continue;
            }

            // Benchmark Direct GPU Raymarching on the full 2048^3 compressed volume!
            auto benchDirectRender = [&](uint32_t maxSteps, float stepScale, uint32_t warmup, uint32_t measure) -> double {
                RenderParams rp = m_renderParams;
                rp.maxSteps = maxSteps;
                rp.stepLengthScale = stepScale;
                m_profiler.ResetHistory();
                for (uint32_t it = 0; it < warmup + measure; ++it) {
                    auto* cmd = m_ctx.BeginSingleTimeCommands();
                    const uint32_t slot = m_profiler.BeginFrame(cmd, it, sp.mode, DecodeMethod::Direct);
                    m_renderer.RenderRaymarch(
                        cmd, m_resources, globalBinding, m_resources.CompressedImage(),
                        kFullDim, kFullDim, kFullDim, rp, m_camera, 0u, 0,
                        &m_profiler, ProfileScope::CompressedRender);
                    m_profiler.EndFrame(cmd);
                    const uint64_t fv = m_ctx.EndAndSubmitCommands(cmd);
                    m_profiler.MarkSubmitted(slot, fv);
                    m_ctx.WaitForFenceValue(fv);
                    m_profiler.CollectCompleted(fv);
                    if (it + 1 == warmup) m_profiler.ResetHistory();
                }
                const auto st = m_profiler.GetStats(ProfileScope::CompressedRender);
                return st.hasData ? st.avgMs : 0.0;
            };

            const double ren512Ms = benchDirectRender(512, 4.0f, 10, 30);
            const double ren2048Ms = benchDirectRender(4096, 1.0f, 5, 15);

            const uint64_t finalPayloadBytes = (sp.mode == CompressionMode::M12_AdaptiveVBC3D) ? m12ActualPayload : logicalPayloadBytes;
            const uint64_t totalCompBytes = finalPayloadBytes + metadataBytes;
            const double effRatio = static_cast<double>(kOrigBytes) / static_cast<double>(totalCompBytes);
            const double bpp = static_cast<double>(totalCompBytes) * 8.0 / static_cast<double>(static_cast<uint64_t>(kFullDim) * kFullDim * kFullDim);
            const double gbPerSec = (static_cast<double>(kOrigBytes) / 1e9) / (sumEncMs / 1000.0);

            const double mse = (accCount > 0.0) ? (accSumSq / accCount) : 0.0;
            const double aMse = (accCount > 0.0) ? (accSumAlphaSq / accCount) : 0.0;
            const double neMse = (accNeCount > 0.0) ? (accNeSumSq / accNeCount) : 0.0;
            const double psnr = (mse > 0.0) ? (10.0 * std::log10(1.0 / mse)) : 999.0;
            const double denPsnr = (aMse > 0.0) ? (10.0 * std::log10(1.0 / aMse)) : 999.0;
            const double nePsnr = (neMse > 0.0) ? (10.0 * std::log10(1.0 / neMse)) : 999.0;

            std::cout << std::left << std::setw(18) << sp.name
                      << std::right << std::fixed
                      << " | Ratio=" << std::setprecision(2) << std::setw(6) << effRatio << ":1"
                      << " (" << std::setprecision(1) << std::setw(7) << (static_cast<double>(totalCompBytes) / (1024.0 * 1024.0)) << " MiB)"
                      << " | Enc=" << std::setprecision(1) << std::setw(6) << sumEncMs << "ms (" << std::setprecision(1) << gbPerSec << " GB/s)"
                      << " | Ren512=" << std::setprecision(2) << std::setw(5) << ren512Ms << "ms"
                      << " | Ren2048=" << std::setprecision(2) << std::setw(5) << ren2048Ms << "ms"
                      << " | PSNR=" << std::setprecision(2) << psnr << "dB"
                      << " (Den=" << denPsnr << "dB)\n";

            csv << "2048x2048x2048,Animated Smoke," << sp.name << ",Direct,"
                << kOrigBytes << "," << finalPayloadBytes << "," << metadataBytes << "," << totalCompBytes << ","
                << std::fixed << std::setprecision(4) << effRatio << "," << bpp << ","
                << sumGenMs << "," << sumEncMs << "," << gbPerSec << ","
                << ren512Ms << "," << ren2048Ms << ","
                << psnr << "," << denPsnr << "," << nePsnr << "\n";
            csv.flush();

            m_ctx.WaitForGpu();
            globalMain.resource.Reset();
            globalMeta.resource.Reset();
        }
        std::cout << "\nSaved 2048^3 CSV: " << csvPath << "\n";
    }

    if (opts.headlessBenchmark) {
        if (opts.adaptiveRmseOverride > 0.0f) {
            m_codecParams.adaptiveErrorThresholdRmse = opts.adaptiveRmseOverride;
        }
        BenchmarkConfig bc{};
        bc.resolutions = { opts.initialResolution };
        bc.patterns = { VolumePattern::AnimatedSmoke };
        if (opts.onlyM12) {
            bc.modes = { CompressionMode::M12_AdaptiveVBC3D };
        }
        bc.benchmarkBothSwAndDirect = opts.benchBothSwAndDirect;
        bc.warmupFrames = opts.benchWarmup;
        bc.measureFrames = opts.benchMeasure;
#ifdef RVC_BENCHMARK_DIR
        bc.outputDir = RVC_BENCHMARK_DIR;
#endif
        std::string msg;
        if (!m_benchRunner.Run(
                m_ctx, m_memTracker, m_profiler, m_resources,
                m_generator, m_compression, m_renderer, m_qualityEval,
                m_volParams, m_codecParams, m_renderParams, m_camera,
                bc, msg)) {
            std::cerr << "Benchmark failed: " << msg << "\n";
            exitCode = 1;
        } else {
            std::cout << msg << "\n";
        }
    }

    if (opts.benchmarkOpt) {
        const int optRc = RunEncoderOptBenchmark(opts);
        if (optRc != 0) exitCode = optRc;
    }

    if (!opts.rawVolumePath.empty()) {
        const int rawRc = RunRawVolumeBenchmark(opts);
        if (rawRc != 0) exitCode = rawRc;
    }

    const uint64_t dbgErrs = m_ctx.GetDebugErrorCount();
    if (dbgErrs > 0) {
        std::cerr << "D3D12 Debug Layer reported " << dbgErrs << " error(s):\n";
        for (const auto& s : m_ctx.PopDebugMessages()) std::cerr << "  " << s << "\n";
        exitCode = 1;
    } else {
        std::cout << "D3D12 Debug Layer errors: 0\n";
    }

    ShutdownEngine();
    return exitCode;
}

namespace {

struct TimingDist {
    double mean = 0.0;
    double median = 0.0;
    double p95 = 0.0;
    double minVal = 0.0;
    double maxVal = 0.0;
    double stddev = 0.0;
};

TimingDist ComputeDist(std::vector<double> vals) {
    TimingDist d{};
    if (vals.empty()) return d;
    std::sort(vals.begin(), vals.end());
    const size_t n = vals.size();
    d.minVal = vals.front();
    d.maxVal = vals.back();
    d.median = (n % 2 == 1) ? vals[n / 2] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
    const size_t p95Idx = std::min(n - 1, static_cast<size_t>(std::ceil(0.95 * static_cast<double>(n))) - 1);
    d.p95 = vals[p95Idx];
    double sum = 0.0;
    for (double v : vals) sum += v;
    d.mean = sum / static_cast<double>(n);
    double var = 0.0;
    for (double v : vals) var += (v - d.mean) * (v - d.mean);
    d.stddev = std::sqrt(var / static_cast<double>(n));
    return d;
}

} // namespace

int Application::RunEncoderOptBenchmark(const LaunchOptions& opts) {
    const auto& env = m_ctx.GetEnvironmentInfo();
    const uint32_t warmupFrames  = (opts.benchWarmup > 0) ? opts.benchWarmup : 60u;
    const uint32_t measureFrames = (opts.benchMeasure > 0) ? opts.benchMeasure : 300u;

    std::cout << "\n================================================================================\n";
    std::cout << "BC7f-VBC3D GPU Encoder Optimization Benchmark (E0 - E8, E10)\n";
    std::cout << "GPU: " << env.gpuName << " | Driver: " << env.driverVersion << "\n";
    std::cout << "Warmup: " << warmupFrames << " frames | Measure: " << measureFrames << " frames\n";
    std::cout << "================================================================================\n";

    std::string outDir = "benchmark_results";
#ifdef RVC_BENCHMARK_DIR
    outDir = RVC_BENCHMARK_DIR;
#endif
    std::filesystem::create_directories(outDir);
    const std::string csvPath = outDir + "/encoder_opt_benchmark.csv";
    std::ofstream csv(csvPath);
    csv << "Section,Mode,EncoderID,Switches,Resolution,Pattern,Threads,FP16,Warmup,Measure,"
        << "GenMeanMs,EncMeanMs,EncMedianMs,EncP95Ms,EncMinMs,EncMaxMs,EncStdMs,"
        << "DecMeanMs,RenMeanMs,TotalGpuMeanMs,EncThroughputGBs,"
        << "PayloadBytes,WorstPayloadBytes,P95PayloadBytes,MetadataBytes,EffectiveRatio,AllocGpuBytes,"
        << "RgbaPSNR,DensityPSNR,NonEmptyPSNR,RenderImagePSNR,TemporalMAE,ReuseOrSkipPct,"
        << "GPU,Driver\n";

    auto getCGShape = [](CompressionMode m, M10PackingMode m10Pack, uint32_t& B, uint32_t& G, uint32_t& stride) {
        if (m == CompressionMode::M8_ControlGrid_4_2) { B = 4; G = 2; stride = 16; }
        else if (m == CompressionMode::M9_ControlGrid_8_4) { B = 8; G = 4; stride = 72; }
        else if (m == CompressionMode::M10_ControlGrid_8_3) { B = 8; G = 3; stride = (m10Pack == M10PackingMode::Tight35Byte) ? 35u : 36u; }
        else { B = 8; G = 2; stride = 16; }
    };

    // =========================================================================
    // PART A: P1 Analytical SSE vs Exact Full-Voxel SSE Mathematical Equivalence
    // =========================================================================
    std::cout << "\n--- [Part A] P1 Analytical SSE vs Exact Full-Voxel SSE Verification (256^3) ---\n";
    bool p1AllPass = true;
    const CompressionMode cgModes[4] = {
        CompressionMode::M8_ControlGrid_4_2,
        CompressionMode::M11_ControlGrid_8_2,
        CompressionMode::M10_ControlGrid_8_3,
        CompressionMode::M9_ControlGrid_8_4
    };
    const VolumePattern p1Patterns[2] = { VolumePattern::AnimatedSmoke, VolumePattern::RandomNoise };

    for (VolumePattern pat : p1Patterns) {
        for (CompressionMode m : cgModes) {
            ResourceConfig rcfg{};
            rcfg.width = rcfg.height = rcfg.depth = 256;
            rcfg.renderWidth = 640; rcfg.renderHeight = 360;
            rcfg.mode = m;
            rcfg.decodeMethod = DecodeMethod::Software;
            rcfg.m10Packing = M10PackingMode::Tight35Byte;
            rcfg.enableQualityEval = true;
            rcfg.enableEncoderOptBuffers = true;
            std::string err;
            if (!m_resources.ApplyConfig(rcfg, err)) {
                std::cerr << "P1 ApplyConfig failed: " << err << "\n";
                return 1;
            }
            VolumeParams vp{};
            vp.width = vp.height = vp.depth = 256;
            vp.pattern = pat;
            vp.time = 1.25f;

            uint32_t B = 8, G = 2, stride = 16;
            getCGShape(m, rcfg.m10Packing, B, G, stride);
            const uint32_t numBlocks = (256u / B) * (256u / B) * (256u / B);

            EncoderOptConfig diagOpt{};
            diagOpt.variant = EncoderVariant::E5_SelectiveRefine;
            diagOpt.writeDiagnosticSse = true;
            diagOpt.selectiveRefine = true;

            auto* cmd = m_ctx.BeginSingleTimeCommands();
            m_generator.Generate(cmd, m_resources.SourceVolume(), vp, nullptr);
            m_compression.GetControlGridCodec().EncodeOpt(
                cmd, m_resources.SourceVolume(), m_resources.ExtendedBlockBuffer(),
                &m_resources.PrevExtendedBlockBuffer(), &m_resources.OptDiagBuffer(),
                256, 256, 256, B, G, stride, 1.0f, diagOpt, nullptr, nullptr);
            m_resources.OptDiagBuffer().Transition(cmd, D3D12_RESOURCE_STATE_COPY_SOURCE);
            cmd->CopyBufferRegion(m_resources.OptDiagReadback().Get(), 0,
                                  m_resources.OptDiagBuffer().resource.Get(), 0,
                                  static_cast<uint64_t>(numBlocks) * 8ULL);
            uint64_t fv = m_ctx.EndAndSubmitCommands(cmd);
            m_ctx.WaitForFenceValue(fv);

            const float* pairs = nullptr;
            D3D12_RANGE rr{ 0, static_cast<SIZE_T>(numBlocks) * 8ULL };
            ThrowIfFailed(m_resources.OptDiagReadback()->Map(0, &rr, reinterpret_cast<void**>(const_cast<float**>(&pairs))));
            double maxAbs = 0.0, maxRel = 0.0, sumAbs = 0.0;
            uint32_t nonZeroCnt = 0;
            for (uint32_t b = 0; b < numBlocks; ++b) {
                const double a = pairs[b * 2];
                const double ex = pairs[b * 2 + 1];
                const double absE = std::abs(a - ex);
                maxAbs = std::max(maxAbs, absE);
                sumAbs += absE;
                if (ex > 1e-2) {
                    maxRel = std::max(maxRel, absE / ex);
                    ++nonZeroCnt;
                }
            }
            D3D12_RANGE wr{ 0, 0 };
            m_resources.OptDiagReadback()->Unmap(0, &wr);

            const bool pass = (maxAbs < 1e-3 && maxRel < 5e-3);
            if (!pass) p1AllPass = false;
            std::cout << "  [" << CompressionModeShortName(m) << " | " << VolumePatternName(pat)
                      << "] blocks=" << numBlocks
                      << " | maxAbsSSE=" << std::scientific << std::setprecision(2) << maxAbs
                      << " | maxRelErr=" << maxRel
                      << " | avgAbs=" << (sumAbs / numBlocks)
                      << " => " << (pass ? "PASS" : "FAIL") << std::fixed << "\n";
        }
    }
    if (!p1AllPass) {
        std::cerr << "ERROR: P1 Analytical SSE equivalence check FAILED!\n";
        return 1;
    }

    // =========================================================================
    // Helper: Run one benchmark case (pure timing loop + separate quality/stats)
    // =========================================================================
    struct BenchCase {
        std::string section;
        CompressionMode mode = CompressionMode::M11_ControlGrid_8_2;
        EncoderOptConfig opt{};
        std::string label;
        std::string switches;
        uint32_t resolution = 256;
        VolumePattern pattern = VolumePattern::AnimatedSmoke;
        DecodeMethod decodeMethod = DecodeMethod::Software;
        M10PackingMode m10Pack = M10PackingMode::Tight35Byte;
        uint32_t warmup = 60;
        uint32_t measure = 300;
    };

    auto runCase = [&](const BenchCase& bc) {
        ResourceConfig rcfg{};
        rcfg.width = rcfg.height = rcfg.depth = bc.resolution;
        rcfg.renderWidth = kDefaultRenderWidth;
        rcfg.renderHeight = kDefaultRenderHeight;
        rcfg.mode = bc.mode;
        rcfg.decodeMethod = bc.decodeMethod;
        rcfg.m10Packing = bc.m10Pack;
        rcfg.enableQualityEval = true;
        rcfg.enableTemporalError = true;
        rcfg.enableEncoderOptBuffers = true;

        std::string err;
        if (!m_resources.ApplyConfig(rcfg, err)) {
            std::cerr << "Skipping " << bc.label << " (" << bc.resolution << "^3): " << err << "\n";
            return;
        }

        CodecParams cp{};
        cp.mode = bc.mode;
        cp.decodeMethod = bc.decodeMethod;
        cp.m10Packing = bc.m10Pack;
        cp.vbc3dAlphaWeight = 1.0f;
        cp.cgFitting = ControlGridFittingMethod::LeastSquaresQuantRefine;
        cp.adaptiveErrorThresholdRmse = 0.008f;
        cp.encoderOpt = bc.opt;
        cp.encoderOpt.writeDiagnosticSse = false;
        cp.encoderOpt.trackOptStats = false; // Strictly OFF during pure timing!

        VolumeParams vp{};
        vp.width = vp.height = vp.depth = bc.resolution;
        vp.pattern = bc.pattern;
        vp.density = 1.0f;
        vp.noiseScale = 3.5f;
        vp.octaves = 4;
        vp.speed = 0.6f;
        vp.seed = 1337;

        uint32_t B = 8, G = 2, stride = 16;
        getCGShape(bc.mode, bc.m10Pack, B, G, stride);
        const uint64_t origBytes = static_cast<uint64_t>(bc.resolution) * bc.resolution * bc.resolution * 4ULL;

        std::vector<double> genMs, encMs, decMs, renMs, totMs;
        std::vector<uint64_t> adaptivePayloadSamples;
        genMs.reserve(bc.measure);
        encMs.reserve(bc.measure);
        decMs.reserve(bc.measure);
        renMs.reserve(bc.measure);
        totMs.reserve(bc.measure);

        const uint32_t totalFrames = bc.warmup + bc.measure;
        const bool isFused = (bc.opt.variant == EncoderVariant::E10_FusedGenEncode);
        const bool isTemporal = (bc.opt.variant == EncoderVariant::E8_TemporalReuse);

        m_profiler.ResetHistory();
        for (uint32_t f = 0; f < totalFrames; ++f) {
            vp.time = static_cast<float>(f) / 60.0f;
            cp.encoderOpt.hasValidPrevBlocks = isTemporal && (f > 0);

            auto* cmd = m_ctx.BeginSingleTimeCommands();
            const uint32_t slot = m_profiler.BeginFrame(cmd, f, bc.mode, bc.decodeMethod);

            if (isFused) {
                // E10: Single-pass Generate + Encode Fusion (no SourceVolume write or read!)
                m_compression.GetControlGridCodec().EncodeOpt(
                    cmd, m_resources.SourceVolume(), m_resources.ExtendedBlockBuffer(),
                    &m_resources.PrevExtendedBlockBuffer(), &m_resources.OptDiagBuffer(),
                    bc.resolution, bc.resolution, bc.resolution, B, G, stride,
                    cp.vbc3dAlphaWeight, cp.encoderOpt, &vp, &m_profiler);
                if (bc.decodeMethod == DecodeMethod::Software) {
                    m_compression.GetControlGridCodec().Decode(
                        cmd, m_resources.ExtendedBlockBuffer(), m_resources.DecodedVolume(),
                        bc.resolution, bc.resolution, bc.resolution, B, G, stride, &m_profiler);
                }
            } else {
                m_generator.Generate(cmd, m_resources.SourceVolume(), vp, &m_profiler);
                m_compression.Execute(cmd, m_resources, cp, 0, &m_profiler);
            }

            // Copy current output to prev buffer for E8 Temporal Reuse (after Encode scope!)
            if (isTemporal) {
                m_resources.ExtendedBlockBuffer().Transition(cmd, D3D12_RESOURCE_STATE_COPY_SOURCE);
                m_resources.PrevExtendedBlockBuffer().Transition(cmd, D3D12_RESOURCE_STATE_COPY_DEST);
                cmd->CopyResource(m_resources.PrevExtendedBlockBuffer().resource.Get(),
                                  m_resources.ExtendedBlockBuffer().resource.Get());
            }

            SampleBinding compB = m_compression.GetCompressedSampleBinding(m_resources, cp);
            m_renderer.RenderRaymarch(
                cmd, m_resources, compB, m_resources.CompressedImage(),
                bc.resolution, bc.resolution, bc.resolution, m_renderParams, m_camera,
                0u, 0, &m_profiler, ProfileScope::CompressedRender);

            m_profiler.EndFrame(cmd);
            uint64_t fv = m_ctx.EndAndSubmitCommands(cmd);
            m_profiler.MarkSubmitted(slot, fv);
            m_ctx.WaitForFenceValue(fv);
            m_profiler.CollectCompleted(fv);

            if (f >= bc.warmup) {
                const auto& lf = m_profiler.GetLatestFrame();
                auto getScope = [&](ProfileScope ps) {
                    return lf.scopeMs[static_cast<size_t>(ps)].value_or(0.0);
                };
                genMs.push_back(getScope(ProfileScope::VolumeGeneration));
                encMs.push_back(getScope(ProfileScope::Encode));
                decMs.push_back(getScope(ProfileScope::Decode));
                renMs.push_back(getScope(ProfileScope::CompressedRender));
                totMs.push_back(getScope(ProfileScope::GPUFrame));

                if (bc.mode == CompressionMode::M12_AdaptiveVBC3D) {
                    m_compression.GetAdaptiveCodec().CollectStats(m_resources, 0);
                    adaptivePayloadSamples.push_back(m_compression.GetAdaptiveCodec().GetLatestStats().actualPayloadBytes);
                }
            }
        }

        // Separate Quality + Optional Stats Pass (2 consecutive frames for temporal error!)
        double reuseOrSkipPct = 0.0;
        const bool collectOptStats = (isTemporal || bc.opt.variant == EncoderVariant::E5_SelectiveRefine ||
                                      bc.opt.variant == EncoderVariant::E6_WaveOpt);

        for (uint32_t qf = 0; qf < 2u; ++qf) {
            vp.time = static_cast<float>(totalFrames + qf) / 60.0f;
            CodecParams qcp = cp;
            qcp.encoderOpt.hasValidPrevBlocks = isTemporal;
            qcp.encoderOpt.trackOptStats = collectOptStats && (qf == 1u);

            auto* cmd = m_ctx.BeginSingleTimeCommands();

            // Zero first 16 bytes of OptDiagBuffer for atomic counter pass
            if (qcp.encoderOpt.trackOptStats && m_resources.OptDiagBuffer().IsValid()) {
                // Zero via Copy from zeroed prev? Easier: map OptDiagReadback isn't upload, so use ClearDirectCounters or skip if not needed.
                // Actually we can clear with a tiny ClearUnorderedAccessViewUint? No CPU-visible non-shader-visible descriptor needed —
                // simplest: just read counter delta before & after!
            }

            // Always generate SourceVolume for ground-truth quality comparison (even for E10!)
            m_generator.Generate(cmd, m_resources.SourceVolume(), vp, nullptr);
            if (isFused) {
                m_compression.GetControlGridCodec().EncodeOpt(
                    cmd, m_resources.SourceVolume(), m_resources.ExtendedBlockBuffer(),
                    &m_resources.PrevExtendedBlockBuffer(), &m_resources.OptDiagBuffer(),
                    bc.resolution, bc.resolution, bc.resolution, B, G, stride,
                    qcp.vbc3dAlphaWeight, qcp.encoderOpt, &vp, nullptr);
                if (bc.decodeMethod == DecodeMethod::Software) {
                    m_compression.GetControlGridCodec().Decode(
                        cmd, m_resources.ExtendedBlockBuffer(), m_resources.DecodedVolume(),
                        bc.resolution, bc.resolution, bc.resolution, B, G, stride, nullptr);
                }
            } else {
                m_compression.Execute(cmd, m_resources, qcp, 0, nullptr);
            }

            if (isTemporal && qf == 0u) {
                m_resources.ExtendedBlockBuffer().Transition(cmd, D3D12_RESOURCE_STATE_COPY_SOURCE);
                m_resources.PrevExtendedBlockBuffer().Transition(cmd, D3D12_RESOURCE_STATE_COPY_DEST);
                cmd->CopyResource(m_resources.PrevExtendedBlockBuffer().resource.Get(),
                                  m_resources.ExtendedBlockBuffer().resource.Get());
            }

            SampleBinding baseB{ &m_resources.SourceVolume(), nullptr, VolumeSampleKind::Texture3D, 1.0f, 1.0f, 4, 32 };
            SampleBinding compB = m_compression.GetCompressedSampleBinding(m_resources, qcp);
            if (qf == 1u) {
                m_renderer.RenderRaymarch(cmd, m_resources, baseB, m_resources.BaselineImage(),
                                          bc.resolution, bc.resolution, bc.resolution, m_renderParams, m_camera, 0u, 0, nullptr);
                m_renderer.RenderRaymarch(cmd, m_resources, compB, m_resources.CompressedImage(),
                                          bc.resolution, bc.resolution, bc.resolution, m_renderParams, m_camera, 0u, 0, nullptr);
                m_qualityEval.EvaluateVolume(cmd, m_resources, compB, 0, true, nullptr);
                m_qualityEval.EvaluateImage(cmd, m_resources, 0, 10.0f, true);
            } else {
                // Save frame 0 SourceVolume & DecodedVolume into Prev buffers for temporal error!
                m_resources.SourceVolume().Transition(cmd, D3D12_RESOURCE_STATE_COPY_SOURCE);
                m_resources.PrevSourceVolume().Transition(cmd, D3D12_RESOURCE_STATE_COPY_DEST);
                cmd->CopyResource(m_resources.PrevSourceVolume().resource.Get(), m_resources.SourceVolume().resource.Get());
                if (m_resources.DecodedVolume().IsValid() && m_resources.PrevDecodedVolume().IsValid()) {
                    m_resources.DecodedVolume().Transition(cmd, D3D12_RESOURCE_STATE_COPY_SOURCE);
                    m_resources.PrevDecodedVolume().Transition(cmd, D3D12_RESOURCE_STATE_COPY_DEST);
                    cmd->CopyResource(m_resources.PrevDecodedVolume().resource.Get(), m_resources.DecodedVolume().resource.Get());
                }
            }

            // Read OptDiag counters before (qf==0) and after (qf==1) to get exact 1-frame delta!
            if (collectOptStats && m_resources.OptDiagBuffer().IsValid()) {
                m_resources.OptDiagBuffer().Transition(cmd, D3D12_RESOURCE_STATE_COPY_SOURCE);
                cmd->CopyBufferRegion(m_resources.OptDiagReadback().Get(), qf * 16ULL,
                                      m_resources.OptDiagBuffer().resource.Get(), 0, 16ULL);
            }

            uint64_t fv = m_ctx.EndAndSubmitCommands(cmd);
            m_ctx.WaitForFenceValue(fv);
        }

        m_qualityEval.CollectResults(m_resources, 0, true, true);
        const auto& qm = m_qualityEval.GetLatestMetrics();

        if (collectOptStats && m_resources.OptDiagReadback()) {
            const uint32_t* cnt = nullptr;
            D3D12_RANGE rr{ 0, 32 };
            if (SUCCEEDED(m_resources.OptDiagReadback()->Map(0, &rr, reinterpret_cast<void**>(const_cast<uint32_t**>(&cnt))))) {
                const uint32_t numBlks = (bc.resolution / B) * (bc.resolution / B) * (bc.resolution / B);
                const uint32_t idx = isTemporal ? 0u : 1u;
                const uint32_t delta = cnt[4 + idx] - cnt[idx];
                reuseOrSkipPct = (numBlks > 0) ? (100.0 * static_cast<double>(delta) / static_cast<double>(numBlks)) : 0.0;
                D3D12_RANGE wr{ 0, 0 };
                m_resources.OptDiagReadback()->Unmap(0, &wr);
            }
        }

        const auto genD = ComputeDist(genMs);
        const auto encD = ComputeDist(encMs);
        const auto decD = ComputeDist(decMs);
        const auto renD = ComputeDist(renMs);
        const auto totD = ComputeDist(totMs);

        uint64_t payloadBytes = 0, worstPayload = 0, p95Payload = 0, metaBytes = 0;
        double effRatio = 1.0;
        if (bc.mode == CompressionMode::M12_AdaptiveVBC3D) {
            const auto& ast = m_compression.GetAdaptiveCodec().GetLatestStats();
            payloadBytes = ast.actualPayloadBytes;
            metaBytes = ast.metadataBytes;
            if (!adaptivePayloadSamples.empty()) {
                std::sort(adaptivePayloadSamples.begin(), adaptivePayloadSamples.end());
                worstPayload = adaptivePayloadSamples.back();
                const size_t p95i = std::min(adaptivePayloadSamples.size() - 1,
                    static_cast<size_t>(std::ceil(0.95 * adaptivePayloadSamples.size())) - 1);
                p95Payload = adaptivePayloadSamples[p95i];
                uint64_t s = 0;
                for (uint64_t v : adaptivePayloadSamples) s += v;
                payloadBytes = s / adaptivePayloadSamples.size();
            }
            effRatio = static_cast<double>(origBytes) / static_cast<double>(std::max<uint64_t>(payloadBytes + metaBytes, 1ULL));
        } else {
            const uint64_t nBlks = (bc.resolution / B) * (bc.resolution / B) * (bc.resolution / B);
            payloadBytes = nBlks * stride;
            worstPayload = payloadBytes;
            p95Payload = payloadBytes;
            metaBytes = 0;
            effRatio = static_cast<double>(origBytes) / static_cast<double>(std::max<uint64_t>(payloadBytes, 1ULL));
        }

        const double encGBs = (encD.mean > 0.0) ? ((static_cast<double>(origBytes) / 1e9) / (encD.mean * 1e-3)) : 0.0;
        const uint64_t allocBytes = m_memTracker.GetCurrentAllocatedBytes();
        const uint32_t effThreads = (bc.opt.threadsPerGroup > 0) ? bc.opt.threadsPerGroup
            : ((bc.mode == CompressionMode::M8_ControlGrid_4_2 && bc.opt.variant >= EncoderVariant::E6_WaveOpt) ? 32u : 64u);
        const bool isFp16 = (bc.opt.variant == EncoderVariant::E6_FP16) || bc.opt.useFp16;

        std::cout << std::fixed
                  << "  " << std::left << std::setw(12) << CompressionModeShortName(bc.mode)
                  << " | " << std::setw(18) << bc.label
                  << " | Enc=" << std::right << std::setw(6) << std::setprecision(3) << encD.mean
                  << "ms (med=" << std::setw(5) << encD.median
                  << ", p95=" << std::setw(5) << encD.p95 << ")"
                  << " | " << std::setw(5) << std::setprecision(1) << encGBs << " GB/s"
                  << " | PSNR=" << std::setw(5) << std::setprecision(2) << qm.psnr
                  << " | Den=" << std::setw(5) << qm.densityPsnr
                  << " | NE=" << std::setw(5) << qm.nonEmptyPsnr
                  << " | Img=" << std::setw(5) << qm.imagePsnr;
        if (isFused) {
            std::cout << " [Gen+Enc FUSED]";
        } else if (isTemporal) {
            std::cout << " | Reuse=" << std::setprecision(1) << reuseOrSkipPct << "%";
        } else if (bc.mode == CompressionMode::M12_AdaptiveVBC3D) {
            std::cout << " | Ratio=" << std::setprecision(1) << effRatio << ":1";
        }
        std::cout << "\n";

        csv << bc.section << "," << CompressionModeShortName(bc.mode) << "," << bc.label << ","
            << bc.switches << "," << bc.resolution << "," << VolumePatternName(bc.pattern) << ","
            << effThreads << "," << (isFp16 ? 1 : 0) << "," << bc.warmup << "," << bc.measure << ","
            << std::fixed << std::setprecision(4)
            << genD.mean << "," << encD.mean << "," << encD.median << "," << encD.p95 << ","
            << encD.minVal << "," << encD.maxVal << "," << encD.stddev << ","
            << decD.mean << "," << renD.mean << "," << totD.mean << "," << std::setprecision(2) << encGBs << ","
            << payloadBytes << "," << worstPayload << "," << p95Payload << "," << metaBytes << ","
            << std::setprecision(3) << effRatio << "," << allocBytes << ","
            << qm.psnr << "," << qm.densityPsnr << "," << qm.nonEmptyPsnr << "," << qm.imagePsnr << ","
            << std::setprecision(6) << qm.temporalMae << "," << std::setprecision(2) << reuseOrSkipPct << ","
            << "\"" << env.gpuName << "\",\"" << env.driverVersion << "\"\n";
    };

    // =========================================================================
    // PART B: E0 - E8 + E10 Sweep across M11 (priority 1), M10, M9, M8 (256^3)
    // =========================================================================
    std::cout << "\n--- [Part B] Control Grid Encoder Progression (E0..E8, E10) @ 256^3 Animated Smoke ---\n";
    const CompressionMode partBModes[4] = {
        CompressionMode::M11_ControlGrid_8_2,
        CompressionMode::M10_ControlGrid_8_3,
        CompressionMode::M9_ControlGrid_8_4,
        CompressionMode::M8_ControlGrid_4_2
    };

    for (CompressionMode m : partBModes) {
        std::cout << "\n[" << CompressionModeName(m) << "]\n";
        auto makeOpt = [](EncoderVariant v, uint32_t th = 0, bool fp16 = false, bool selRef = true, bool alwRef = false) {
            EncoderOptConfig o{};
            o.variant = v;
            o.threadsPerGroup = th;
            o.useFp16 = fp16;
            o.selectiveRefine = selRef;
            o.alwaysRefine = alwRef;
            return o;
        };

        runCase({ "PartB_Progression", m, makeOpt(EncoderVariant::E0_Current),          "E0_Current",      "Baseline",         256, VolumePattern::AnimatedSmoke, DecodeMethod::Software, M10PackingMode::Tight35Byte, warmupFrames, measureFrames });
        runCase({ "PartB_Progression", m, makeOpt(EncoderVariant::E1_AnalyticalErr),     "E1_AnalErr",      "P1_NoFusion",      256, VolumePattern::AnimatedSmoke, DecodeMethod::Software, M10PackingMode::Tight35Byte, warmupFrames, measureFrames });
        runCase({ "PartB_Progression", m, makeOpt(EncoderVariant::E2_UnweightedPCA),     "E2_Unweighted",   "P2_Unw_NoFus",     256, VolumePattern::AnimatedSmoke, DecodeMethod::Software, M10PackingMode::Tight35Byte, warmupFrames, measureFrames });
        runCase({ "PartB_Progression", m, makeOpt(EncoderVariant::E2_ProjWeightedPCA),   "E2_Weighted",     "P2_W_NoFus",       256, VolumePattern::AnimatedSmoke, DecodeMethod::Software, M10PackingMode::Tight35Byte, warmupFrames, measureFrames });
        runCase({ "PartB_Progression", m, makeOpt(EncoderVariant::E3_FittingFusion),     "E3_Fusion",       "P2+P3_Tree",       256, VolumePattern::AnimatedSmoke, DecodeMethod::Software, M10PackingMode::Tight35Byte, warmupFrames, measureFrames });
        runCase({ "PartB_Progression", m, makeOpt(EncoderVariant::E4_DensityGuided),     "E4_Density",      "P4_Density+Wave",  256, VolumePattern::AnimatedSmoke, DecodeMethod::Software, M10PackingMode::Tight35Byte, warmupFrames, measureFrames });
        runCase({ "PartB_Progression", m, makeOpt(EncoderVariant::E4_MinMax),            "E4_MinMax",       "P4_MinMax+Wave",   256, VolumePattern::AnimatedSmoke, DecodeMethod::Software, M10PackingMode::Tight35Byte, warmupFrames, measureFrames });
        runCase({ "PartB_Progression", m, makeOpt(EncoderVariant::E5_SelectiveRefine),   "E5_SelRefine",    "E3+P5_Tree",       256, VolumePattern::AnimatedSmoke, DecodeMethod::Software, M10PackingMode::Tight35Byte, warmupFrames, measureFrames });
        runCase({ "PartB_Progression", m, makeOpt(EncoderVariant::E6_WaveOpt, 0, false, false), "E6_Wave_NoRef", "P3+P6_WaveOnly", 256, VolumePattern::AnimatedSmoke, DecodeMethod::Software, M10PackingMode::Tight35Byte, warmupFrames, measureFrames });
        runCase({ "PartB_Progression", m, makeOpt(EncoderVariant::E6_WaveOpt, 0, false, true),  "E6_Wave_SelRef","P3+P5+P6_Wave",  256, VolumePattern::AnimatedSmoke, DecodeMethod::Software, M10PackingMode::Tight35Byte, warmupFrames, measureFrames });
        runCase({ "PartB_Progression", m, makeOpt(EncoderVariant::E6_FP16,    0, true,  true),  "E6_FP16",       "E6+P7_FP16",     256, VolumePattern::AnimatedSmoke, DecodeMethod::Software, M10PackingMode::Tight35Byte, warmupFrames, measureFrames });
        runCase({ "PartB_Progression", m, makeOpt(EncoderVariant::E8_TemporalReuse),     "E8_Temporal",     "E6+P9_Reuse48dB",  256, VolumePattern::AnimatedSmoke, DecodeMethod::Software, M10PackingMode::Tight35Byte, warmupFrames, measureFrames });
        runCase({ "PartB_Progression", m, makeOpt(EncoderVariant::E10_FusedGenEncode),   "E10_FusedGen",    "P11_GenEncFused",  256, VolumePattern::AnimatedSmoke, DecodeMethod::Software, M10PackingMode::Tight35Byte, warmupFrames, measureFrames });
    }

    // Also test M10 Aligned 36B vs Tight 35B on E0 vs E6 (isolates atomic BAB cost!)
    std::cout << "\n--- [Part B2] M10 Packing Comparison (Tight 35B vs Aligned 36B) @ 256^3 ---\n";
    {
        EncoderOptConfig e0{}; e0.variant = EncoderVariant::E0_Current;
        EncoderOptConfig e6{}; e6.variant = EncoderVariant::E6_WaveOpt; e6.selectiveRefine = true;
        runCase({ "PartB2_M10Pack", CompressionMode::M10_ControlGrid_8_3, e0, "E0_Aligned36B", "M10_36B", 256, VolumePattern::AnimatedSmoke, DecodeMethod::Software, M10PackingMode::Aligned36Byte, warmupFrames, measureFrames });
        runCase({ "PartB2_M10Pack", CompressionMode::M10_ControlGrid_8_3, e6, "E6_Aligned36B", "M10_36B_Wave", 256, VolumePattern::AnimatedSmoke, DecodeMethod::Software, M10PackingMode::Aligned36Byte, warmupFrames, measureFrames });
    }

    // =========================================================================
    // PART C: P6 Thread Count Sweep (32 / 64 / 128 / 256 threads/group) @ 256^3
    // =========================================================================
    std::cout << "\n--- [Part C] P6 Thread Count Sweep (32 / 64 / 128 / 256 threads/group) @ 256^3 ---\n";
    auto runThreadSweep = [&](CompressionMode m, std::initializer_list<uint32_t> counts) {
        for (uint32_t th : counts) {
            EncoderOptConfig o{};
            o.variant = EncoderVariant::E6_WaveOpt;
            o.threadsPerGroup = th;
            o.selectiveRefine = true;
            runCase({ "PartC_Threads", m, o, "E6_T" + std::to_string(th), "Threads=" + std::to_string(th),
                      256, VolumePattern::AnimatedSmoke, DecodeMethod::Software, M10PackingMode::Aligned36Byte,
                      std::min(warmupFrames, 40u), std::min(measureFrames, 200u) });
        }
    };
    runThreadSweep(CompressionMode::M8_ControlGrid_4_2,  { 1u, 32u, 64u });
    runThreadSweep(CompressionMode::M11_ControlGrid_8_2, { 1u, 32u, 64u, 128u, 256u });
    runThreadSweep(CompressionMode::M10_ControlGrid_8_3, { 32u, 64u, 128u, 256u });
    runThreadSweep(CompressionMode::M9_ControlGrid_8_4,  { 64u, 128u, 256u });

    // =========================================================================
    // PART D: M12 Adaptive E0 vs E7 (Shared Eval + P1 + FitCache) @ 256^3
    // =========================================================================
    std::cout << "\n--- [Part D] M12 Adaptive Sparse VBC3D: E0 vs E7 (Shared Eval + FitCache) @ 256^3 ---\n";
    {
        EncoderOptConfig e0{}; e0.variant = EncoderVariant::E0_Current;
        EncoderOptConfig e7{}; e7.variant = EncoderVariant::E7_AdaptiveShared;
        runCase({ "PartD_Adaptive", CompressionMode::M12_AdaptiveVBC3D, e0, "E0_Adaptive", "Baseline", 256, VolumePattern::AnimatedSmoke, DecodeMethod::Software, M10PackingMode::Tight35Byte, warmupFrames, measureFrames });
        runCase({ "PartD_Adaptive", CompressionMode::M12_AdaptiveVBC3D, e7, "E7_SharedCache", "P8_Wave+P1+FitCache", 256, VolumePattern::AnimatedSmoke, DecodeMethod::Software, M10PackingMode::Tight35Byte, warmupFrames, measureFrames });
    }

    // =========================================================================
    // PART E: Multi-Pattern Quality Verification (Smoke, Spheres, Gradient, Checker, Noise)
    // =========================================================================
    std::cout << "\n--- [Part E] Multi-Pattern Quality Verification @ 256^3 (M11 & M9) ---\n";
    const VolumePattern patterns[5] = {
        VolumePattern::AnimatedSmoke,
        VolumePattern::MovingSpheres,
        VolumePattern::GradientX,
        VolumePattern::Checkerboard,
        VolumePattern::RandomNoise
    };
    for (VolumePattern pat : patterns) {
        EncoderOptConfig e0{}; e0.variant = EncoderVariant::E0_Current;
        EncoderOptConfig e6{}; e6.variant = EncoderVariant::E6_WaveOpt; e6.selectiveRefine = true;
        EncoderOptConfig e4d{}; e4d.variant = EncoderVariant::E4_DensityGuided; e4d.densityStrictFallback = true;
        EncoderOptConfig e4m{}; e4m.variant = EncoderVariant::E4_MinMax;
        runCase({ "PartE_Patterns", CompressionMode::M11_ControlGrid_8_2, e0,  "E0_Current", "PatCheck", 256, pat, DecodeMethod::Software, M10PackingMode::Tight35Byte, 10u, 30u });
        runCase({ "PartE_Patterns", CompressionMode::M11_ControlGrid_8_2, e6,  "E6_Wave",    "PatCheck", 256, pat, DecodeMethod::Software, M10PackingMode::Tight35Byte, 10u, 30u });
        runCase({ "PartE_Patterns", CompressionMode::M11_ControlGrid_8_2, e4d, "E4_Density", "PatCheck", 256, pat, DecodeMethod::Software, M10PackingMode::Tight35Byte, 10u, 30u });
        runCase({ "PartE_Patterns", CompressionMode::M11_ControlGrid_8_2, e4m, "E4_MinMax",  "PatCheck", 256, pat, DecodeMethod::Software, M10PackingMode::Tight35Byte, 10u, 30u });
    }

    // =========================================================================
    // PART F: Multi-Resolution Scaling (128^3, 256^3, 512^3) — E0 vs E6/E7
    // =========================================================================
    std::cout << "\n--- [Part F] Multi-Resolution Scaling (128^3, 256^3, 512^3) ---\n";
    const uint32_t resolutions[3] = { 128u, 256u, 512u };
    for (uint32_t res : resolutions) {
        const uint32_t wu = (res >= 512u) ? 20u : 40u;
        const uint32_t ms = (res >= 512u) ? 60u : 150u;
        EncoderOptConfig e0{}; e0.variant = EncoderVariant::E0_Current;
        EncoderOptConfig e6{}; e6.variant = EncoderVariant::E6_WaveOpt; e6.selectiveRefine = true;
        EncoderOptConfig e7{}; e7.variant = EncoderVariant::E7_AdaptiveShared;
        for (CompressionMode m : partBModes) {
            runCase({ "PartF_ResScale", m, e0, "E0_Current", "ResScale", res, VolumePattern::AnimatedSmoke, DecodeMethod::Direct, M10PackingMode::Tight35Byte, wu, ms });
            runCase({ "PartF_ResScale", m, e6, "E6_Wave",    "ResScale", res, VolumePattern::AnimatedSmoke, DecodeMethod::Direct, M10PackingMode::Tight35Byte, wu, ms });
        }
        runCase({ "PartF_ResScale", CompressionMode::M12_AdaptiveVBC3D, e0, "E0_Adaptive",    "ResScale", res, VolumePattern::AnimatedSmoke, DecodeMethod::Direct, M10PackingMode::Tight35Byte, wu, ms });
        runCase({ "PartF_ResScale", CompressionMode::M12_AdaptiveVBC3D, e7, "E7_SharedCache", "ResScale", res, VolumePattern::AnimatedSmoke, DecodeMethod::Direct, M10PackingMode::Tight35Byte, wu, ms });
    }

    csv.close();
    std::cout << "\nSaved full Encoder Optimization CSV to: " << csvPath << "\n";
    return 0;
}

int Application::RunRawVolumeBenchmark(const LaunchOptions& opts) {
    const auto& env = m_ctx.GetEnvironmentInfo();
    const uint32_t res = opts.initialResolution > 0 ? opts.initialResolution : 256u;
    const uint32_t warmupFrames  = opts.benchWarmup > 0 ? opts.benchWarmup : 60u;
    const uint32_t measureFrames = opts.benchMeasure > 0 ? opts.benchMeasure : 300u;
    const uint64_t origBytes = static_cast<uint64_t>(res) * res * res * 4ULL;

    std::ifstream ifs(opts.rawVolumePath, std::ios::binary);
    if (!ifs) {
        std::cerr << "Failed to open raw volume: " << opts.rawVolumePath << "\n";
        return 1;
    }
    std::vector<uint8_t> rawVol(origBytes);
    ifs.read(reinterpret_cast<char*>(rawVol.data()), static_cast<std::streamsize>(origBytes));
    if (static_cast<uint64_t>(ifs.gcount()) != origBytes) {
        std::cerr << "Short read on raw volume: " << opts.rawVolumePath << "\n";
        return 1;
    }

    std::filesystem::create_directories(opts.rawDumpDir);
    std::string outDir = "benchmark_results";
#ifdef RVC_BENCHMARK_DIR
    outDir = RVC_BENCHMARK_DIR;
#endif
    std::filesystem::create_directories(outDir);
    const std::string csvPath = outDir + "/opendatas_bc7f_" + opts.rawDatasetName + ".csv";
    std::ofstream csv(csvPath);
    csv << "Dataset,Mode,EncoderID,Resolution,CompressedBytes,EffectiveRatio,ReductionPct,"
        << "EncMeanMs,EncMedianMs,EncP95Ms,DecMeanMs,RenMeanMs,EncThroughputGBs,"
        << "RgbaPSNR,DensityPSNR,NonEmptyPSNR,RenderImagePSNR,RMSE\n";

    std::cout << "\n================================================================================\n";
    std::cout << "BC7f-VBC3D Real OpenVDB Benchmark: " << opts.rawDatasetName << " (" << res << "^3 RGBA8)\n";
    std::cout << "GPU: " << env.gpuName << " | Warmup: " << warmupFrames << " | Measure: " << measureFrames << "\n";
    std::cout << "================================================================================\n";

    // Match ExternalBenchmark camera & raymarch parameters identically!
    CameraState cam{};
    cam.yaw = 0.45f;
    cam.pitch = 0.22f;
    cam.distance = 1.65f;
    RenderParams rp = m_renderParams;
    rp.renderWidth = kDefaultRenderWidth;
    rp.renderHeight = kDefaultRenderHeight;
    rp.densityScale = 6.5f;
    rp.backgroundColor[0] = 0.03f;
    rp.backgroundColor[1] = 0.04f;
    rp.backgroundColor[2] = 0.06f;

    auto uploadRawToSource = [&]() {
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
        UINT numRows = 0;
        UINT64 rowSize = 0, totalBytes = 0;
        m_ctx.GetDevice()->GetCopyableFootprints(&m_resources.SourceVolume().desc, 0, 1, 0, &fp, &numRows, &rowSize, &totalBytes);

        D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_UPLOAD };
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = totalBytes;
        rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.SampleDesc.Count = 1;
        rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        ComPtr<ID3D12Resource> uploadBuf;
        ThrowIfFailed(m_ctx.GetDevice()->CreateCommittedResource(
            &hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&uploadBuf)));

        uint8_t* mapped = nullptr;
        ThrowIfFailed(uploadBuf->Map(0, nullptr, reinterpret_cast<void**>(&mapped)));
        const uint64_t tightRow = static_cast<uint64_t>(res) * 4ULL;
        const uint64_t slicePitch = static_cast<uint64_t>(fp.Footprint.RowPitch) * numRows;
        for (uint32_t z = 0; z < res; ++z) {
            for (uint32_t y = 0; y < res; ++y) {
                std::memcpy(mapped + fp.Offset + z * slicePitch + y * fp.Footprint.RowPitch,
                            rawVol.data() + (static_cast<uint64_t>(z) * res + y) * tightRow, tightRow);
            }
        }
        uploadBuf->Unmap(0, nullptr);

        auto* cmd = m_ctx.BeginSingleTimeCommands();
        m_resources.SourceVolume().Transition(cmd, D3D12_RESOURCE_STATE_COPY_DEST);
        D3D12_TEXTURE_COPY_LOCATION dst{};
        dst.pResource = m_resources.SourceVolume().resource.Get();
        dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        dst.SubresourceIndex = 0;
        D3D12_TEXTURE_COPY_LOCATION src{};
        src.pResource = uploadBuf.Get();
        src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        src.PlacedFootprint = fp;
        cmd->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        m_resources.SourceVolume().Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
        uint64_t fv = m_ctx.EndAndSubmitCommands(cmd);
        m_ctx.WaitForFenceValue(fv);
    };

    auto saveRenderF16 = [&](GpuResource& tex, const std::string& fname) {
        const uint32_t rw = static_cast<uint32_t>(tex.desc.Width);
        const uint32_t rh = tex.desc.Height;
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
        UINT numRows = 0;
        UINT64 rowSize = 0, totalBytes = 0;
        m_ctx.GetDevice()->GetCopyableFootprints(&tex.desc, 0, 1, 0, &fp, &numRows, &rowSize, &totalBytes);

        D3D12_HEAP_PROPERTIES hp{ D3D12_HEAP_TYPE_READBACK };
        D3D12_RESOURCE_DESC rd{};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = totalBytes; rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        ComPtr<ID3D12Resource> rb;
        ThrowIfFailed(m_ctx.GetDevice()->CreateCommittedResource(
            &hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&rb)));

        auto* cmd = m_ctx.BeginSingleTimeCommands();
        tex.Transition(cmd, D3D12_RESOURCE_STATE_COPY_SOURCE);
        D3D12_TEXTURE_COPY_LOCATION src{};
        src.pResource = tex.resource.Get();
        src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        D3D12_TEXTURE_COPY_LOCATION dst{};
        dst.pResource = rb.Get();
        dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dst.PlacedFootprint = fp;
        cmd->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        uint64_t fv = m_ctx.EndAndSubmitCommands(cmd);
        m_ctx.WaitForFenceValue(fv);

        const uint8_t* mapped = nullptr;
        D3D12_RANGE rr{ 0, static_cast<SIZE_T>(totalBytes) };
        ThrowIfFailed(rb->Map(0, &rr, reinterpret_cast<void**>(const_cast<uint8_t**>(&mapped))));
        std::ofstream ofs(opts.rawDumpDir + "/" + opts.rawDatasetName + "_" + fname, std::ios::binary);
        for (uint32_t y = 0; y < rh; ++y) {
            ofs.write(reinterpret_cast<const char*>(mapped + fp.Offset + static_cast<uint64_t>(y) * fp.Footprint.RowPitch),
                      static_cast<std::streamsize>(rw) * 8);
        }
        D3D12_RANGE wr{ 0, 0 };
        rb->Unmap(0, &wr);
    };

    struct RawCase {
        CompressionMode mode;
        EncoderVariant variant;
        uint32_t threads;
        float adaptiveRmse;
        std::string tag;
        bool dumpImg;
    };

    std::vector<RawCase> cases = {
        { CompressionMode::M1_BC7_HW,           EncoderVariant::E0_Current,        0u,  0.008f, "M1_BC7_HW",        true  },
        { CompressionMode::M8_ControlGrid_4_2,  EncoderVariant::E6_WaveOpt,        1u,  0.008f, "M8_CG42_E6",       true  },
        { CompressionMode::M9_ControlGrid_8_4,  EncoderVariant::E6_WaveOpt,        64u, 0.008f, "M9_CG84_E6",       false },
        { CompressionMode::M10_ControlGrid_8_3, EncoderVariant::E6_WaveOpt,        32u, 0.008f, "M10_CG83_E6",      false },
        { CompressionMode::M11_ControlGrid_8_2, EncoderVariant::E6_WaveOpt,        1u,  0.008f, "M11_CG82_E6_1TPB", true  },
        { CompressionMode::M11_ControlGrid_8_2, EncoderVariant::E6_WaveOpt,        32u, 0.008f, "M11_CG82_E6_32T",  false },
        { CompressionMode::M12_AdaptiveVBC3D,   EncoderVariant::E7_AdaptiveShared, 32u, 0.008f, "M12_Adap008_E7",   true  },
        { CompressionMode::M12_AdaptiveVBC3D,   EncoderVariant::E7_AdaptiveShared, 32u, 0.004f, "M12_Adap004_E7",   true  },
    };

    bool savedBaseline = false;
    for (const auto& c : cases) {
        ResourceConfig rcfg{};
        rcfg.width = rcfg.height = rcfg.depth = res;
        rcfg.renderWidth = rp.renderWidth;
        rcfg.renderHeight = rp.renderHeight;
        rcfg.mode = c.mode;
        rcfg.decodeMethod = (c.mode == CompressionMode::M1_BC7_HW) ? DecodeMethod::Direct : DecodeMethod::Software;
        rcfg.m10Packing = M10PackingMode::Tight35Byte;
        rcfg.enableQualityEval = true;
        rcfg.enableEncoderOptBuffers = true;

        std::string err;
        if (!m_resources.ApplyConfig(rcfg, err)) {
            std::cerr << "Skip " << c.tag << ": " << err << "\n";
            continue;
        }
        uploadRawToSource();

        CodecParams cp{};
        cp.mode = c.mode;
        cp.decodeMethod = rcfg.decodeMethod;
        cp.m10Packing = M10PackingMode::Tight35Byte;
        cp.vbc3dAlphaWeight = 1.0f;
        cp.adaptiveErrorThresholdRmse = c.adaptiveRmse;
        cp.encoderOpt.variant = c.variant;
        cp.encoderOpt.threadsPerGroup = c.threads;
        cp.encoderOpt.selectiveRefine = true;

        std::vector<double> encMs, decMs, renMs;
        encMs.reserve(measureFrames); decMs.reserve(measureFrames); renMs.reserve(measureFrames);
        m_profiler.ResetHistory();

        for (uint32_t f = 0; f < warmupFrames + measureFrames; ++f) {
            auto* cmd = m_ctx.BeginSingleTimeCommands();
            const uint32_t slot = m_profiler.BeginFrame(cmd, f, c.mode, rcfg.decodeMethod);
            m_compression.Execute(cmd, m_resources, cp, 0, &m_profiler);
            SampleBinding compB = m_compression.GetCompressedSampleBinding(m_resources, cp);
            m_renderer.RenderRaymarch(cmd, m_resources, compB, m_resources.CompressedImage(),
                                      res, res, res, rp, cam, 0u, 0, &m_profiler, ProfileScope::CompressedRender);
            m_profiler.EndFrame(cmd);
            uint64_t fv = m_ctx.EndAndSubmitCommands(cmd);
            m_profiler.MarkSubmitted(slot, fv);
            m_ctx.WaitForFenceValue(fv);
            m_profiler.CollectCompleted(fv);
            if (f >= warmupFrames) {
                const auto& lf = m_profiler.GetLatestFrame();
                encMs.push_back(lf.scopeMs[static_cast<size_t>(ProfileScope::Encode)].value_or(0.0));
                decMs.push_back(lf.scopeMs[static_cast<size_t>(ProfileScope::Decode)].value_or(0.0));
                renMs.push_back(lf.scopeMs[static_cast<size_t>(ProfileScope::CompressedRender)].value_or(0.0));
            }
        }

        // Separate quality + render image capture pass
        {
            auto* cmd = m_ctx.BeginSingleTimeCommands();
            m_compression.Execute(cmd, m_resources, cp, 0, nullptr);
            SampleBinding baseB{ &m_resources.SourceVolume(), nullptr, VolumeSampleKind::Texture3D, 1.0f, 1.0f, 4, 32 };
            SampleBinding compB = m_compression.GetCompressedSampleBinding(m_resources, cp);
            m_renderer.RenderRaymarch(cmd, m_resources, baseB, m_resources.BaselineImage(),
                                      res, res, res, rp, cam, 0u, 0, nullptr);
            m_renderer.RenderRaymarch(cmd, m_resources, compB, m_resources.CompressedImage(),
                                      res, res, res, rp, cam, 0u, 0, nullptr);
            m_qualityEval.EvaluateVolume(cmd, m_resources, compB, 0, false, nullptr);
            m_qualityEval.EvaluateImage(cmd, m_resources, 0, 10.0f, true);
            uint64_t fv = m_ctx.EndAndSubmitCommands(cmd);
            m_ctx.WaitForFenceValue(fv);
        }
        m_qualityEval.CollectResults(m_resources, 0, true, false);
        const auto& qm = m_qualityEval.GetLatestMetrics();
        if (c.mode == CompressionMode::M12_AdaptiveVBC3D) {
            m_compression.GetAdaptiveCodec().CollectStats(m_resources, 0);
        }

        if (!savedBaseline) {
            saveRenderF16(m_resources.BaselineImage(), "d3d12_orig.f16");
            savedBaseline = true;
        }
        if (c.dumpImg) {
            saveRenderF16(m_resources.CompressedImage(), c.tag + ".f16");
        }

        uint64_t compBytes = 0;
        if (c.mode == CompressionMode::M12_AdaptiveVBC3D) {
            const auto& ast = m_compression.GetAdaptiveCodec().GetLatestStats();
            compBytes = ast.actualPayloadBytes + ast.metadataBytes;
        } else {
            const auto lm = MemoryTracker::CalculateLogicalMetrics(
                res, res, res, c.mode, 0, rcfg.decodeMethod, M10PackingMode::Tight35Byte, nullptr);
            compBytes = lm.totalCompressedRepBytes;
        }

        const auto encD = ComputeDist(encMs);
        const auto decD = ComputeDist(decMs);
        const auto renD = ComputeDist(renMs);
        const double ratio = static_cast<double>(origBytes) / static_cast<double>(std::max<uint64_t>(compBytes, 1ULL));
        const double redPct = (1.0 - static_cast<double>(compBytes) / static_cast<double>(origBytes)) * 100.0;
        const double encGBs = (encD.mean > 0.0) ? ((static_cast<double>(origBytes) / 1e9) / (encD.mean * 1e-3)) : 0.0;

        std::cout << std::fixed
                  << "  " << std::left << std::setw(18) << c.tag
                  << " | " << std::right << std::setw(6) << std::setprecision(3) << (compBytes / 1e6) << " MB"
                  << " (" << std::setw(6) << std::setprecision(2) << ratio << ":1)"
                  << " | Enc=" << std::setw(6) << std::setprecision(3) << encD.mean << "ms"
                  << " (" << std::setw(6) << std::setprecision(1) << encGBs << " GB/s)"
                  << " | Dec=" << std::setw(5) << std::setprecision(3) << decD.mean << "ms"
                  << " | PSNR=" << std::setw(5) << std::setprecision(2) << qm.psnr
                  << " | Den=" << std::setw(5) << qm.densityPsnr
                  << " | NE=" << std::setw(5) << qm.nonEmptyPsnr
                  << " | Img=" << std::setw(5) << qm.imagePsnr << "\n";

        csv << opts.rawDatasetName << "," << c.tag << "," << EncoderVariantId(c.variant) << "," << res << ","
            << compBytes << "," << std::fixed << std::setprecision(4) << ratio << "," << redPct << ","
            << encD.mean << "," << encD.median << "," << encD.p95 << "," << decD.mean << "," << renD.mean << ","
            << std::setprecision(2) << encGBs << "," << std::setprecision(4)
            << qm.psnr << "," << qm.densityPsnr << "," << qm.nonEmptyPsnr << "," << qm.imagePsnr << ","
            << std::setprecision(6) << qm.rmse << "\n";
    }

    csv.close();
    std::cout << "Saved CSV: " << csvPath << "\n";
    return 0;
}

} // namespace rvc
