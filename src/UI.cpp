#include "UI.h"
#include "imgui.h"
#include "imgui_impl_win32.h"
#include "imgui_impl_dx12.h"
#include <cstdio>

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam);

namespace rvc {

void UI::Initialize(HWND hwnd, DX12Context* ctx) {
    m_ctx = ctx;
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    ImGui::StyleColorsDark();

    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding = 4.0f;
    style.FrameRounding = 3.0f;
    style.GrabRounding = 3.0f;

    m_imguiFontDesc = ctx->AllocateSrvUav();

    ImGui_ImplWin32_Init(hwnd);
    ImGui_ImplDX12_Init(
        ctx->GetDevice(),
        kFrameCount,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        ctx->GetSrvUavHeap(),
        m_imguiFontDesc.cpu,
        m_imguiFontDesc.gpu);

    m_initialized = true;
}

void UI::Shutdown() {
    if (!m_initialized) return;
    ImGui_ImplDX12_Shutdown();
    ImGui_ImplWin32_Shutdown();
    ImGui::DestroyContext();
    if (m_ctx) m_ctx->FreeSrvUav(m_imguiFontDesc);
    m_initialized = false;
}

bool UI::HandleWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    if (!m_initialized) return false;
    return ImGui_ImplWin32_WndProcHandler(hwnd, msg, wParam, lParam) != 0;
}

void UI::BeginFrame() {
    ImGui_ImplDX12_NewFrame();
    ImGui_ImplWin32_NewFrame();
    ImGui::NewFrame();
}

void UI::Render(ID3D12GraphicsCommandList* cmd) {
    ImGui::Render();
    ImGui_ImplDX12_RenderDrawData(ImGui::GetDrawData(), cmd);
}

UIActions UI::Draw(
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
    float appFps)
{
    UIActions actions{};

    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(vp->Pos);
    ImGui::SetNextWindowSize(vp->Size);

    ImGuiWindowFlags rootFlags =
        ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings |
        ImGuiWindowFlags_NoBringToFrontOnFocus;

    ImGui::Begin("RealtimeVolumeCompressionLab", nullptr, rootFlags);

    // Top Header Bar
    {
        const auto& env = ctx.GetEnvironmentInfo();
        const auto gpuStats = profiler.GetStats(ProfileScope::GPUFrame);
        ImGui::Text("Realtime Volume Compression Lab v%s", kAppVersion);
        ImGui::SameLine();
        ImGui::TextDisabled("| GPU: %s | BC7 HW: %s",
            env.gpuName.c_str(),
            env.bc7HwBackend == BC7HardwareBackend::Texture3D ? "Tex3D"
            : (env.bc7HwBackend == BC7HardwareBackend::Texture2DArray ? "Tex2DArray" : "Unavailable"));

        char perfBuf[128];
        std::snprintf(perfBuf, sizeof(perfBuf), "FPS: %.1f  |  GPU Frame: %.3f ms",
            appFps, gpuStats.hasData ? gpuStats.currentMs : 0.0);
        float textW = ImGui::CalcTextSize(perfBuf).x;
        ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 16.0f, ImGui::GetContentRegionAvail().x - textW));
        ImGui::TextColored(ImVec4(0.45f, 0.92f, 0.55f, 1.0f), "%s", perfBuf);
    }

    if (!uiState.errorBanner.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.35f, 0.35f, 1.0f));
        ImGui::TextWrapped("[ERROR] %s", uiState.errorBanner.c_str());
        ImGui::PopStyleColor();
        ImGui::SameLine();
        if (ImGui::SmallButton("Dismiss")) uiState.errorBanner.clear();
    }

    ImGui::Separator();

    // Quick Controls Bar
    {
        const uint32_t resChoices[] = { 64, 128, 256, 512, 1024 };
        const char* resLabels[] = { "64^3", "128^3", "256^3", "512^3", "1024^3 (VRAM)" };
        int curResIdx = 2;
        for (int i = 0; i < 5; ++i) {
            if (volParams.width == resChoices[i]) { curResIdx = i; break; }
        }
        ImGui::SetNextItemWidth(115.0f);
        if (ImGui::Combo("Res", &curResIdx, resLabels, 5)) {
            volParams.width = volParams.height = volParams.depth = resChoices[curResIdx];
            actions.requestReallocateResources = true;
            actions.requestResetProfiler = true;
        }

        ImGui::SameLine();
        int patIdx = static_cast<int>(volParams.pattern);
        const char* patNames[static_cast<int>(VolumePattern::Count)];
        for (int i = 0; i < static_cast<int>(VolumePattern::Count); ++i) {
            patNames[i] = VolumePatternName(static_cast<VolumePattern>(i));
        }
        ImGui::SetNextItemWidth(135.0f);
        if (ImGui::Combo("Pattern", &patIdx, patNames, static_cast<int>(VolumePattern::Count))) {
            volParams.pattern = static_cast<VolumePattern>(patIdx);
            actions.requestResetProfiler = true;
        }

        ImGui::SameLine();
        int modeIdx = static_cast<int>(codecParams.mode);
        const char* modeNames[static_cast<int>(CompressionMode::Count)];
        for (int i = 0; i < static_cast<int>(CompressionMode::Count); ++i) {
            modeNames[i] = CompressionModeName(static_cast<CompressionMode>(i));
        }
        ImGui::SetNextItemWidth(215.0f);
        if (ImGui::Combo("Mode", &modeIdx, modeNames, static_cast<int>(CompressionMode::Count))) {
            codecParams.mode = static_cast<CompressionMode>(modeIdx);
            actions.requestReallocateResources = true;
            actions.requestResetProfiler = true;
        }

        // Software / Direct Decode toggle for M6..M12 (Spec Section 7)
        if (ModeSupportsDecodeMethodToggle(codecParams.mode)) {
            ImGui::SameLine();
            int dmIdx = static_cast<int>(codecParams.decodeMethod);
            const char* dmLabels[] = { "SW Decode", "Direct Decode" };
            ImGui::SetNextItemWidth(115.0f);
            if (ImGui::Combo("##DecMethod", &dmIdx, dmLabels, 2)) {
                codecParams.decodeMethod = static_cast<DecodeMethod>(dmIdx);
                actions.requestReallocateResources = true;
                actions.requestResetProfiler = true;
            }
        }

        ImGui::SameLine();
        if (ImGui::Button(volParams.playing ? "Pause" : "Play")) volParams.playing = !volParams.playing;
        ImGui::SameLine();
        if (ImGui::Button("Step+1")) { volParams.playing = false; actions.requestStepOneFrame = true; }

        ImGui::SameLine();
        int viewIdx = static_cast<int>(renderParams.viewMode);
        const char* viewNames[static_cast<int>(ViewMode::Count)];
        for (int i = 0; i < static_cast<int>(ViewMode::Count); ++i) {
            viewNames[i] = ViewModeName(static_cast<ViewMode>(i));
        }
        ImGui::SetNextItemWidth(140.0f);
        if (ImGui::Combo("View", &viewIdx, viewNames, static_cast<int>(ViewMode::Count))) {
            renderParams.viewMode = static_cast<ViewMode>(viewIdx);
        }

        ImGui::SameLine();
        if (ImGui::Button("Reset Cam")) actions.requestResetCamera = true;
    }

    ImGui::Separator();

    // Main Comparison Viewport
    const float availH = ImGui::GetContentRegionAvail().y;
    const float viewportH = std::max(220.0f, availH * 0.46f);
    ImGui::BeginChild("ViewportRegion", ImVec2(0, viewportH), true, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    DrawViewport(resources, codecParams, renderParams, camera);
    ImGui::EndChild();

    // Always-visible Data Size & Memory Strip
    ImGui::BeginChild("DataSizeStrip", ImVec2(0, 96.0f), true, ImGuiWindowFlags_NoScrollbar);
    DrawDataSizeStrip(memTracker, profiler, resources, volParams, codecParams, adaptiveStats);
    ImGui::EndChild();

    // Bottom Tabbed Panels
    ImGui::BeginChild("BottomTabs", ImVec2(0, 0), true);
    if (ImGui::BeginTabBar("LabTabs")) {
        if (ImGui::BeginTabItem("Timing & Direct Opt Stats")) {
            DrawProfilerTab(profiler, volParams, codecParams, directStats, actions);
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Data Size, Metadata & GPU Memory")) {
            DrawMemoryBreakdownTab(memTracker, resources, volParams, codecParams, adaptiveStats, actions);
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Quality Metrics")) {
            DrawQualityTab(qualityMetrics, renderParams, uiState, actions);
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Codec, Direct Opt & Render Settings")) {
            ImGui::Columns(3, "SettingsCols", true);

            // Col 1: Volume Generator
            ImGui::Text("Volume Generator");
            ImGui::SliderFloat("Density", &volParams.density, 0.05f, 3.0f);
            ImGui::SliderFloat("Noise Scale", &volParams.noiseScale, 0.5f, 16.0f);
            int oct = static_cast<int>(volParams.octaves);
            if (ImGui::SliderInt("Octaves", &oct, 1, 8)) volParams.octaves = static_cast<uint32_t>(oct);
            ImGui::SliderFloat("Speed", &volParams.speed, 0.0f, 3.0f);
            int seed = static_cast<int>(volParams.seed);
            if (ImGui::InputInt("Seed", &seed)) volParams.seed = static_cast<uint32_t>(std::max(seed, 0));
            ImGui::Checkbox("Recompress while paused", &volParams.recompressWhenPaused);
            if (volParams.pattern == VolumePattern::ConstantEmpty) {
                ImGui::Checkbox("Empty (All Zero)", &volParams.emptyConstant);
                if (!volParams.emptyConstant) ImGui::ColorEdit4("Constant RGBA", volParams.constantValue);
            }

            ImGui::NextColumn();
            // Col 2: Codec & Direct Optimization Toggles (Spec 3.3, 6.2, 6.4, 8.3)
            ImGui::Text("Codec & Direct Decode Options");
            if (ImGui::Checkbox("BC7 Partial Refinement (K=2)", &codecParams.bc7PartialRefinement)) actions.requestResetProfiler = true;
            if (ImGui::SliderFloat("VBC3D Alpha Weight", &codecParams.vbc3dAlphaWeight, 0.1f, 8.0f)) actions.requestResetProfiler = true;
            if (ImGui::Checkbox("VBC3D Least-Squares Refine", &codecParams.vbc3dLeastSquaresRefine)) actions.requestResetProfiler = true;

            ImGui::Separator();
            ImGui::Text("M5 Direct Decode Optimizations (toggleable):");
            if (ImGui::Checkbox("Fast Path Scalar Index Interp", &codecParams.directOpt.enableFastPathScalarInterp)) actions.requestResetProfiler = true;
            if (ImGui::Checkbox("Per-Ray Block & Endpoint Cache", &codecParams.directOpt.enableBlockCache)) actions.requestResetProfiler = true;
            if (ImGui::Checkbox("Wave Intrinsics Block Sharing", &codecParams.directOpt.enableWaveShare)) actions.requestResetProfiler = true;
            if (ImGui::Checkbox("Debug Hit-Rate Counters (off in bench)", &codecParams.directOpt.enableDebugCounters)) actions.requestResetProfiler = true;

            ImGui::Separator();
            ImGui::Text("M8-M11 Control Grid & M12 Adaptive:");
            int fitIdx = static_cast<int>(codecParams.cgFitting);
            const char* fitNames[] = { "Direct Sampling", "Least Squares (Separable 1D)", "LS + Post-Quant Refine" };
            if (ImGui::Combo("CG Fitting", &fitIdx, fitNames, 3)) {
                codecParams.cgFitting = static_cast<ControlGridFittingMethod>(fitIdx);
                actions.requestResetProfiler = true;
            }
            int packIdx = static_cast<int>(codecParams.m10Packing);
            const char* packNames[] = { "M10 Tight 35B (ByteAddressBuffer)", "M10 Aligned 36B" };
            if (ImGui::Combo("M10 Stride", &packIdx, packNames, 2)) {
                codecParams.m10Packing = static_cast<M10PackingMode>(packIdx);
                actions.requestReallocateResources = true;
                actions.requestResetProfiler = true;
            }
            if (ImGui::SliderFloat("M12 RMSE Threshold", &codecParams.adaptiveErrorThresholdRmse, 0.001f, 0.05f, "%.4f")) {
                actions.requestResetProfiler = true;
            }
            if (ImGui::Checkbox("M12 Lossy Empty Threshold", &codecParams.adaptiveLossyEmpty)) actions.requestResetProfiler = true;
            if (codecParams.adaptiveLossyEmpty) {
                ImGui::SliderFloat("Empty Density Cutoff", &codecParams.adaptiveEmptyDensityThreshold, 0.0005f, 0.05f, "%.4f");
            }

            ImGui::NextColumn();
            // Col 3: Render & Slice
            ImGui::Text("Raymarching & Slice");
            int steps = static_cast<int>(renderParams.maxSteps);
            if (ImGui::SliderInt("Max Steps", &steps, 32, 1024)) {
                renderParams.maxSteps = static_cast<uint32_t>(steps);
                actions.requestResetProfiler = true;
            }
            ImGui::SliderFloat("Step Length Scale", &renderParams.stepLengthScale, 0.5f, 4.0f);
            ImGui::SliderFloat("Density Scale", &renderParams.densityScale, 0.5f, 16.0f);
            ImGui::SliderFloat("Error Gain (Diff/Heatmap)", &renderParams.errorGain, 1.0f, 50.0f);
            if (renderParams.viewMode == ViewMode::SplitView) {
                ImGui::SliderFloat("Split Position", &renderParams.splitPosition, 0.0f, 1.0f);
            }
            if (renderParams.viewMode == ViewMode::VolumeSlice) {
                int ax = static_cast<int>(renderParams.sliceAxis);
                const char* axNames[] = { "XY", "YZ", "ZX" };
                if (ImGui::Combo("Slice Axis", &ax, axNames, 3)) renderParams.sliceAxis = static_cast<SliceAxis>(ax);
                ImGui::SliderFloat("Slice Position", &renderParams.slicePosition, 0.0f, 1.0f);
                int ch = static_cast<int>(renderParams.sliceChannel);
                const char* chNames[] = { "RGB (Premul)", "Red", "Green", "Blue", "Alpha / Density", "Error Heatmap" };
                if (ImGui::Combo("Slice Channel", &ch, chNames, 6)) renderParams.sliceChannel = static_cast<SliceChannel>(ch);
            }
            ImGui::Checkbox("VSync", &renderParams.vsync);
            ImGui::Separator();
            ImGui::TextWrapped("BC7 HW Status: %s", ctx.GetEnvironmentInfo().bc7HwReason.c_str());

            ImGui::Columns(1);
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Benchmark & Rate-Distortion")) {
            DrawBenchmarkTab(samplingResult, benchRunner, uiState, actions);
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
    ImGui::EndChild();

    ImGui::End();
    return actions;
}

void UI::DrawViewport(
    ResourceManager& resources,
    const CodecParams& codecParams,
    RenderParams& renderParams,
    CameraState& camera)
{
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const bool isSlice = (renderParams.viewMode == ViewMode::VolumeSlice);

    GpuResource& baseImg = isSlice ? resources.SliceBaselineImage() : resources.BaselineImage();
    GpuResource& compImg = isSlice ? resources.SliceCompressedImage() : resources.CompressedImage();
    GpuResource& diffImg = resources.DifferenceImage();

    auto handleCameraInput = [&]() {
        if (ImGui::IsItemHovered() && !isSlice) {
            ImGuiIO& io = ImGui::GetIO();
            if (ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
                ImVec2 d = io.MouseDelta;
                if (io.KeyShift) {
                    float pos[3], r[3], u[3], f[3];
                    camera.GetBasis(pos, r, u, f);
                    float panScale = camera.distance * 0.002f;
                    for (int k = 0; k < 3; ++k) {
                        camera.target[k] -= r[k] * d.x * panScale;
                        camera.target[k] += u[k] * d.y * panScale;
                    }
                } else {
                    camera.yaw -= d.x * 0.007f;
                    camera.pitch = std::clamp(camera.pitch + d.y * 0.007f, -1.52f, 1.52f);
                }
            }
            if (ImGui::IsMouseDragging(ImGuiMouseButton_Middle)) {
                ImVec2 d = io.MouseDelta;
                float pos[3], r[3], u[3], f[3];
                camera.GetBasis(pos, r, u, f);
                float panScale = camera.distance * 0.002f;
                for (int k = 0; k < 3; ++k) {
                    camera.target[k] -= r[k] * d.x * panScale;
                    camera.target[k] += u[k] * d.y * panScale;
                }
            }
            if (std::abs(io.MouseWheel) > 0.001f) {
                camera.distance = std::clamp(camera.distance * std::pow(0.9f, io.MouseWheel), 0.7f, 6.0f);
            }
        }
    };

    auto drawFitImage = [&](GpuResource& img, const char* label, float maxW, float maxH) {
        if (!img.IsValid()) return;
        const float aspect = static_cast<float>(img.desc.Width) / static_cast<float>(std::max<UINT>(img.desc.Height, 1));
        float w = maxW;
        float h = w / aspect;
        if (h > maxH - 22.0f) {
            h = std::max(maxH - 22.0f, 32.0f);
            w = h * aspect;
        }
        ImGui::BeginGroup();
        ImGui::TextColored(ImVec4(0.85f, 0.90f, 1.0f, 1.0f), "%s", label);
        ImGui::Image(static_cast<ImTextureID>(img.srv.gpu.ptr), ImVec2(w, h));
        handleCameraInput();
        ImGui::EndGroup();
    };

    std::string modeLabel = std::string(CompressionModeName(codecParams.mode));
    if (ModeSupportsDecodeMethodToggle(codecParams.mode)) {
        modeLabel += " [";
        modeLabel += DecodeMethodName(codecParams.decodeMethod);
        modeLabel += "]";
    }

    switch (renderParams.viewMode) {
        case ViewMode::SideBySide:
        case ViewMode::VolumeSlice:
        {
            const float halfW = std::max(avail.x * 0.5f - 8.0f, 64.0f);
            std::string rightLabel = std::string(isSlice ? "Slice: " : "Compressed / ") + modeLabel;
            drawFitImage(baseImg, isSlice ? "Slice: Baseline (RGBA8)" : "Baseline / RGBA8 (Uncompressed)", halfW, avail.y);
            ImGui::SameLine(0.0f, 12.0f);
            drawFitImage(compImg, rightLabel.c_str(), halfW, avail.y);
            break;
        }
        case ViewMode::BaselineOnly:
            drawFitImage(baseImg, "Baseline / RGBA8 (Uncompressed)", avail.x, avail.y);
            break;
        case ViewMode::CompressedOnly:
            drawFitImage(compImg, modeLabel.c_str(), avail.x, avail.y);
            break;
        case ViewMode::Difference:
        case ViewMode::DifferenceHeatmap:
        {
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "%s (Gain: %.1fx)",
                renderParams.viewMode == ViewMode::DifferenceHeatmap ? "Difference Heatmap" : "Absolute Difference",
                renderParams.errorGain);
            drawFitImage(diffImg, lbl, avail.x, avail.y);
            break;
        }
        case ViewMode::SplitView:
        {
            if (baseImg.IsValid() && compImg.IsValid()) {
                const float aspect = static_cast<float>(baseImg.desc.Width) / static_cast<float>(std::max<UINT>(baseImg.desc.Height, 1));
                float w = avail.x;
                float h = w / aspect;
                if (h > avail.y - 24.0f) {
                    h = std::max(avail.y - 24.0f, 32.0f);
                    w = h * aspect;
                }
                ImGui::Text("Split View: Left = Baseline | Right = %s", modeLabel.c_str());
                ImGui::SameLine();
                ImGui::SetNextItemWidth(160.0f);
                ImGui::SliderFloat("##split", &renderParams.splitPosition, 0.05f, 0.95f, "");
                const float sp = std::clamp(renderParams.splitPosition, 0.01f, 0.99f);
                ImVec2 origin = ImGui::GetCursorScreenPos();
                ImGui::Image(static_cast<ImTextureID>(baseImg.srv.gpu.ptr), ImVec2(w * sp, h), ImVec2(0, 0), ImVec2(sp, 1));
                handleCameraInput();
                ImGui::SameLine(0.0f, 0.0f);
                ImGui::Image(static_cast<ImTextureID>(compImg.srv.gpu.ptr), ImVec2(w * (1.0f - sp), h), ImVec2(sp, 0), ImVec2(1, 1));
                handleCameraInput();
                ImGui::GetWindowDrawList()->AddLine(
                    ImVec2(origin.x + w * sp, origin.y),
                    ImVec2(origin.x + w * sp, origin.y + h),
                    IM_COL32(255, 220, 80, 220), 2.0f);
            }
            break;
        }
        default: break;
    }
}

void UI::DrawDataSizeStrip(
    const MemoryTracker& memTracker,
    const GPUProfiler& profiler,
    const ResourceManager& resources,
    const VolumeParams& volParams,
    const CodecParams& codecParams,
    const AdaptiveStats& adaptiveStats)
{
    const uint64_t footprint = (codecParams.mode == CompressionMode::M1_BC7_HW)
        ? resources.GetBC7FootprintInfo().totalFootprintBytes : 0ULL;
    const auto lm = MemoryTracker::CalculateLogicalMetrics(
        volParams.width, volParams.height, volParams.depth, codecParams.mode, footprint,
        codecParams.decodeMethod, codecParams.m10Packing,
        codecParams.mode == CompressionMode::M12_AdaptiveVBC3D ? &adaptiveStats : nullptr);

    const auto encSt  = profiler.GetStats(ProfileScope::Encode);
    const auto copySt = profiler.GetStats(ProfileScope::Copy);
    const auto decSt  = profiler.GetStats(ProfileScope::Decode);
    const auto renSt  = profiler.GetStats(
        codecParams.mode == CompressionMode::M0_Baseline ? ProfileScope::BaselineRender : ProfileScope::CompressedRender);
    const bool isIntegrated = GPUProfiler::IsDecodeIntegrated(codecParams.mode, codecParams.decodeMethod);

    ImGui::Columns(4, "StripCols", true);

    ImGui::Text("Original: %s (%s)", FormatBytes(lm.originalBytes).c_str(), FormatBytesWithCommas(lm.originalBytes).c_str());
    ImGui::Text("Logical Payload: %s", FormatBytes(lm.compressedBytes).c_str());
    ImGui::Text("Total Compressed (+Meta): %s", FormatBytes(lm.totalCompressedRepBytes).c_str());
    ImGui::TextDisabled("Block: %s | CG: %s | Idx: %s", lm.blockSizeStr.c_str(), lm.controlGridStr.c_str(), lm.indexBitDepthStr.c_str());

    ImGui::NextColumn();
    if (std::isinf(lm.compressionRatio)) {
        ImGui::TextColored(ImVec4(0.45f, 0.85f, 1.0f, 1.0f), "Logical: Inf:1 | Eff: %.2f:1 | %.3f b/vox",
            lm.effectiveCompressionRatio, lm.bitsPerVoxel);
    } else {
        ImGui::TextColored(ImVec4(0.45f, 0.85f, 1.0f, 1.0f), "Logical: %.2f:1 | Eff: %.2f:1 | %.2f b/vox",
            lm.compressionRatio, lm.effectiveCompressionRatio, lm.bitsPerVoxel);
    }
    ImGui::Text("Saved: %s (%.1f%%)",
        FormatBytes(lm.savedBytes >= 0 ? static_cast<uint64_t>(lm.savedBytes) : 0ULL).c_str(), lm.reductionPct);
    ImGui::Text("Decoded: %s", lm.decodedMaterialized ? (FormatBytes(lm.decodedBytes) + " (Mat.)").c_str() : "0 B (Not materialized)");
    ImGui::Text("Render Input: %s | Meta: %s", FormatBytes(lm.renderInputBytes).c_str(), FormatBytes(lm.metadataBytes).c_str());

    ImGui::NextColumn();
    if (codecParams.mode == CompressionMode::M0_Baseline) {
        ImGui::Text("Encode: 0.000 ms (Baseline)");
        ImGui::Text("Decode: 0.000 ms (Baseline)");
    } else {
        if (encSt.hasData) ImGui::Text("Encode: %.3f ms", encSt.currentMs);
        else ImGui::Text("Encode: -- ms");

        if (isIntegrated) {
            ImGui::TextColored(ImVec4(1.0f, 0.82f, 0.40f, 1.0f), "Decode: N/A (Integrated)");
        } else {
            if (decSt.hasData) ImGui::Text("Decode: %.3f ms", decSt.currentMs);
            else ImGui::Text("Decode: -- ms");
        }
    }
    if (copySt.hasData) ImGui::Text("Copy: %.3f ms | Footprint: %s", copySt.currentMs, FormatBytes(lm.copyFootprintBytes).c_str());
    else ImGui::Text("Copy: N/A");
    if (renSt.hasData) ImGui::Text("Render: %.3f ms", renSt.currentMs);
    else ImGui::Text("Render: -- ms");

    ImGui::NextColumn();
    ImGui::Text("GPU Allocation: %s", FormatBytes(memTracker.GetCurrentAllocatedBytes()).c_str());
    ImGui::Text("Peak Allocation: %s", FormatBytes(memTracker.GetPeakAllocatedBytes()).c_str());
    if (memTracker.GetDxgiMemoryInfo().available) {
        ImGui::TextDisabled("DXGI VRAM: %s / %s",
            FormatBytes(memTracker.GetDxgiMemoryInfo().localUsageBytes).c_str(),
            FormatBytes(memTracker.GetDxgiMemoryInfo().localBudgetBytes).c_str());
    }
    if (codecParams.mode == CompressionMode::M12_AdaptiveVBC3D && adaptiveStats.valid) {
        ImGui::TextColored(ImVec4(0.60f, 0.95f, 0.70f, 1.0f), "Empty Blocks: %.1f%% (%llu/%llu)",
            adaptiveStats.EmptyBlockRatioPct(),
            static_cast<unsigned long long>(adaptiveStats.modeCounts[0]),
            static_cast<unsigned long long>(adaptiveStats.totalBlocks));
    } else if (encSt.hasData && encSt.currentMs > 1e-5 && lm.totalCompressedRepBytes > 0) {
        double mibS = (static_cast<double>(lm.totalCompressedRepBytes) / (1024.0 * 1024.0)) / (encSt.currentMs * 0.001);
        ImGui::Text("Payload Rate: %.1f MiB/s", mibS);
    }

    ImGui::Columns(1);
}

void UI::DrawMemoryBreakdownTab(
    const MemoryTracker& memTracker,
    const ResourceManager& resources,
    const VolumeParams& volParams,
    const CodecParams& codecParams,
    const AdaptiveStats& adaptiveStats,
    UIActions& actions)
{
    const uint64_t footprint = (codecParams.mode == CompressionMode::M1_BC7_HW)
        ? resources.GetBC7FootprintInfo().totalFootprintBytes : 0ULL;
    const auto lm = MemoryTracker::CalculateLogicalMetrics(
        volParams.width, volParams.height, volParams.depth, codecParams.mode, footprint,
        codecParams.decodeMethod, codecParams.m10Packing,
        codecParams.mode == CompressionMode::M12_AdaptiveVBC3D ? &adaptiveStats : nullptr);

    ImGui::Columns(2, "MemCols", true);

    ImGui::Text("Logical Payload, Metadata & Compression Specs (%ux%ux%u)", volParams.width, volParams.height, volParams.depth);
    if (ImGui::BeginTable("LogicalTable", 3, ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("Metric");
        ImGui::TableSetupColumn("Value");
        ImGui::TableSetupColumn("Exact / Detail");
        ImGui::TableHeadersRow();

        auto addRow = [](const char* k, const std::string& h, const std::string& e) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0); ImGui::TextUnformatted(k);
            ImGui::TableSetColumnIndex(1); ImGui::TextUnformatted(h.c_str());
            ImGui::TableSetColumnIndex(2); ImGui::TextUnformatted(e.c_str());
        };
        addRow("Block / Grid / Bits", lm.blockSizeStr + " / " + lm.controlGridStr, lm.indexBitDepthStr);
        addRow("Fitting / Decode", ControlGridFittingName(codecParams.cgFitting),
               IsModeDirectDecode(codecParams.mode, codecParams.decodeMethod) ? "Direct Decode" : "Software Decode");
        addRow("Original Data Size", FormatBytes(lm.originalBytes), FormatBytesWithCommas(lm.originalBytes));
        addRow("Logical Payload Size", FormatBytes(lm.compressedBytes), FormatBytesWithCommas(lm.compressedBytes));
        addRow("Actual Stride/Packed Buffer", FormatBytes(lm.actualCompressedBufferBytes), FormatBytesWithCommas(lm.actualCompressedBufferBytes));
        addRow("Metadata / Offset Table", FormatBytes(lm.metadataBytes), FormatBytesWithCommas(lm.metadataBytes));
        addRow("Total Compressed Rep.", FormatBytes(lm.totalCompressedRepBytes), FormatBytesWithCommas(lm.totalCompressedRepBytes));
        addRow("Decoded Volume Size",
            lm.decodedMaterialized ? FormatBytes(lm.decodedBytes) : "0 B (Not materialized)",
            FormatBytesWithCommas(lm.decodedBytes));

        char buf[96];
        std::snprintf(buf, sizeof(buf), "Log %.2f:1 | Eff %.2f:1", lm.compressionRatio, lm.effectiveCompressionRatio);
        char bpv[64];
        std::snprintf(bpv, sizeof(bpv), "%.3f bit/voxel (%.1f%% saved)", lm.bitsPerVoxel, lm.reductionPct);
        addRow("Compression Ratio", buf, bpv);
        ImGui::EndTable();
    }

    // M12 Block Mode Distribution histogram (Spec Section 9)
    if (codecParams.mode == CompressionMode::M12_AdaptiveVBC3D && adaptiveStats.valid) {
        ImGui::Separator();
        ImGui::Text("M12 Adaptive Block Mode Distribution (Empty Ratio: %.1f%%)", adaptiveStats.EmptyBlockRatioPct());
        for (size_t i = 0; i < adaptiveStats.modeCounts.size(); ++i) {
            float frac = adaptiveStats.totalBlocks > 0
                ? static_cast<float>(adaptiveStats.modeCounts[i]) / static_cast<float>(adaptiveStats.totalBlocks) : 0.0f;
            char overlay[64];
            std::snprintf(overlay, sizeof(overlay), "%u (%.1f%%)", adaptiveStats.modeCounts[i], frac * 100.0f);
            ImGui::Text("%-18s", AdaptiveBlockModeName(static_cast<AdaptiveBlockMode>(i)));
            ImGui::SameLine(145.0f);
            ImGui::ProgressBar(frac, ImVec2(-1, 14.0f), overlay);
        }
    }

    ImGui::NextColumn();

    ImGui::Text("GPU Resource Allocations (Current: %s, Peak: %s)",
        FormatBytes(memTracker.GetCurrentAllocatedBytes()).c_str(),
        FormatBytes(memTracker.GetPeakAllocatedBytes()).c_str());
    ImGui::SameLine();
    if (ImGui::SmallButton("Reset Peak")) actions.requestResetPeakMemory = true;

    const auto breakdown = memTracker.GetCategoryBreakdown();
    const uint64_t totalAlloc = std::max<uint64_t>(memTracker.GetCurrentAllocatedBytes(), 1ULL);

    const ImU32 colors[static_cast<size_t>(ResourceCategory::Count)] = {
        IM_COL32(76, 154, 240, 255),
        IM_COL32(80, 200, 120, 255),
        IM_COL32(240, 175, 65, 255),
        IM_COL32(215, 95, 190, 255),
        IM_COL32(235, 115, 85, 255),
        IM_COL32(145, 130, 240, 255),
        IM_COL32(150, 155, 165, 255)
    };

    ImVec2 barStart = ImGui::GetCursorScreenPos();
    const float barW = std::max(ImGui::GetContentRegionAvail().x - 8.0f, 60.0f);
    const float barH = 20.0f;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(barStart, ImVec2(barStart.x + barW, barStart.y + barH), IM_COL32(35, 35, 42, 255));
    float curX = barStart.x;
    for (size_t i = 0; i < breakdown.size(); ++i) {
        if (breakdown[i].actualAllocatedBytes == 0) continue;
        float frac = static_cast<float>(breakdown[i].actualAllocatedBytes) / static_cast<float>(totalAlloc);
        float segW = std::max(frac * barW, 2.0f);
        dl->AddRectFilled(ImVec2(curX, barStart.y), ImVec2(std::min(curX + segW, barStart.x + barW), barStart.y + barH), colors[i]);
        curX += segW;
    }
    dl->AddRect(barStart, ImVec2(barStart.x + barW, barStart.y + barH), IM_COL32(120, 120, 135, 255));
    ImGui::Dummy(ImVec2(barW, barH + 4.0f));

    if (ImGui::BeginTable("AllocTable", 4, ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("Category");
        ImGui::TableSetupColumn("Required");
        ImGui::TableSetupColumn("Allocated");
        ImGui::TableSetupColumn("Share");
        ImGui::TableHeadersRow();
        for (size_t i = 0; i < breakdown.size(); ++i) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::PushStyleColor(ImGuiCol_Text, colors[i]); ImGui::Text("■"); ImGui::PopStyleColor();
            ImGui::SameLine(); ImGui::TextUnformatted(ResourceCategoryName(breakdown[i].category));
            ImGui::TableSetColumnIndex(1); ImGui::TextUnformatted(FormatBytes(breakdown[i].requiredBytes).c_str());
            ImGui::TableSetColumnIndex(2); ImGui::TextUnformatted(FormatBytes(breakdown[i].actualAllocatedBytes).c_str());
            ImGui::TableSetColumnIndex(3);
            ImGui::Text("%.1f%%", 100.0 * static_cast<double>(breakdown[i].actualAllocatedBytes) / static_cast<double>(totalAlloc));
        }
        ImGui::EndTable();
    }

    ImGui::Columns(1);
}

void UI::DrawProfilerTab(
    const GPUProfiler& profiler,
    const VolumeParams& volParams,
    const CodecParams& codecParams,
    const DirectDecodeStats& directStats,
    UIActions& actions)
{
    const uint64_t voxels = static_cast<uint64_t>(volParams.width) * volParams.height * volParams.depth;
    const auto encSt = profiler.GetStats(ProfileScope::Encode);
    const auto decSt = profiler.GetStats(ProfileScope::Decode);
    const bool isIntegrated = GPUProfiler::IsDecodeIntegrated(codecParams.mode, codecParams.decodeMethod);

    ImGui::Text("GPU Timestamp Profiler (300-frame history)");
    ImGui::SameLine();
    if (ImGui::SmallButton("Reset Stats")) actions.requestResetProfiler = true;

    if (encSt.hasData && encSt.avgMs > 1e-5) {
        double mvox = (static_cast<double>(voxels) / 1e6) / (encSt.avgMs * 0.001);
        ImGui::SameLine();
        ImGui::TextColored(ImVec4(0.45f, 0.90f, 0.95f, 1.0f), "| Encode: %.1f Mvox/s", mvox);
    }
    if (!isIntegrated && decSt.hasData && decSt.avgMs > 1e-5) {
        double mvox = (static_cast<double>(voxels) / 1e6) / (decSt.avgMs * 0.001);
        ImGui::SameLine();
        ImGui::TextColored(ImVec4(0.65f, 0.95f, 0.55f, 1.0f), "| Decode: %.1f Mvox/s", mvox);
    }

    ImGui::Columns(2, "ProfCols", true);

    if (ImGui::BeginTable("TimingTable", 6, ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("Pass");
        ImGui::TableSetupColumn("Cur (ms)");
        ImGui::TableSetupColumn("Avg (ms)");
        ImGui::TableSetupColumn("Min");
        ImGui::TableSetupColumn("Max");
        ImGui::TableSetupColumn("P95");
        ImGui::TableHeadersRow();

        const ProfileScope scopes[] = {
            ProfileScope::GPUFrame,
            ProfileScope::VolumeGeneration,
            ProfileScope::Encode,
            ProfileScope::Packing,
            ProfileScope::Copy,
            ProfileScope::Decode,
            ProfileScope::BaselineRender,
            ProfileScope::CompressedRender,
            ProfileScope::QualityEvaluation
        };
        for (ProfileScope sc : scopes) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0); ImGui::TextUnformatted(ProfileScopeLabel(sc));

            if (sc == ProfileScope::Decode && isIntegrated) {
                ImGui::TableSetColumnIndex(1);
                ImGui::TextColored(ImVec4(1.0f, 0.82f, 0.40f, 1.0f), "N/A (Integrated)");
                for (int c = 2; c < 6; ++c) { ImGui::TableSetColumnIndex(c); ImGui::TextDisabled("--"); }
                continue;
            }
            const auto st = profiler.GetStats(sc);
            if (!st.hasData) {
                for (int c = 1; c < 6; ++c) { ImGui::TableSetColumnIndex(c); ImGui::TextDisabled("--"); }
            } else {
                ImGui::TableSetColumnIndex(1); ImGui::Text("%.3f", st.currentMs);
                ImGui::TableSetColumnIndex(2); ImGui::Text("%.3f", st.avgMs);
                ImGui::TableSetColumnIndex(3); ImGui::Text("%.3f", st.minMs);
                ImGui::TableSetColumnIndex(4); ImGui::Text("%.3f", st.maxMs);
                ImGui::TableSetColumnIndex(5); ImGui::Text("%.3f", st.p95Ms);
            }
        }
        ImGui::EndTable();
    }

    ImGui::NextColumn();

    const auto gpuHist = profiler.GetStats(ProfileScope::GPUFrame);
    if (!gpuHist.history.empty()) {
        ImGui::PlotLines("GPU Frame (ms)", gpuHist.history.data(), static_cast<int>(gpuHist.history.size()),
            0, nullptr, 0.0f, static_cast<float>(std::max(gpuHist.maxMs * 1.15, 1.0)), ImVec2(-1, 56));
    }
    const auto renHist = profiler.GetStats(ProfileScope::CompressedRender);
    if (!renHist.history.empty()) {
        ImGui::PlotLines("Comp Render (ms)", renHist.history.data(), static_cast<int>(renHist.history.size()),
            0, nullptr, 0.0f, static_cast<float>(std::max(renHist.maxMs * 1.15, 0.5)), ImVec2(-1, 56));
    }

    ImGui::Separator();
    ImGui::Text("Direct Decode Telemetry (enable in Codec Settings):");
    if (directStats.valid) {
        ImGui::TextColored(ImVec4(0.45f, 0.95f, 0.65f, 1.0f),
            "Fast Path Hit Rate: %.1f%%  |  Slow Path Hit Rate: %.1f%%",
            directStats.FastPathHitRatePct(), directStats.SlowPathHitRatePct());
        ImGui::TextColored(ImVec4(0.45f, 0.85f, 1.0f, 1.0f),
            "Block Cache Hit Rate: %.1f%% (%llu / %llu lookups)",
            directStats.BlockCacheHitRatePct(),
            static_cast<unsigned long long>(directStats.blockCacheHits),
            static_cast<unsigned long long>(directStats.totalLookups));
    } else {
        ImGui::TextDisabled("Disabled (enable 'Debug Hit-Rate Counters' in Settings for M5-M12 Direct)");
    }

    ImGui::Columns(1);
}

void UI::DrawQualityTab(
    const QualityMetrics& qm,
    RenderParams& renderParams,
    UIState& uiState,
    UIActions& actions)
{
    if (ImGui::Checkbox("Enable GPU Quality Evaluation", &uiState.enableQualityEvaluation)) {
        actions.requestReallocateResources = true;
        actions.requestResetProfiler = true;
    }
    ImGui::SameLine();
    if (ImGui::Checkbox("Enable Temporal Error", &uiState.enableTemporalError)) {
        actions.requestReallocateResources = true;
        actions.requestResetProfiler = true;
    }
    ImGui::SameLine();
    ImGui::SetNextItemWidth(160.0f);
    ImGui::SliderFloat("Error Gain", &renderParams.errorGain, 1.0f, 50.0f);

    ImGui::Columns(2, "QualCols", true);
    ImGui::Text("Volume Voxel-Center Quality");
    if (qm.valid) {
        auto fmtPsnr = [](double p) {
            if (std::isinf(p)) return std::string("Infinity dB");
            char b[32]; std::snprintf(b, sizeof(b), "%.2f dB", p); return std::string(b);
        };
        ImGui::Text("Overall PSNR:      %s  (RMSE: %.6f)", fmtPsnr(qm.psnr).c_str(), qm.rmse);
        ImGui::TextColored(ImVec4(0.55f, 0.90f, 1.0f, 1.0f),
            "Density PSNR:      %s  (Alpha RMSE: %.6f)", fmtPsnr(qm.densityPsnr).c_str(), qm.alphaRmse);
        ImGui::TextColored(ImVec4(0.95f, 0.82f, 0.45f, 1.0f),
            "Non-Empty PSNR:    %s  (RMSE: %.6f, %llu voxels)",
            fmtPsnr(qm.nonEmptyPsnr).c_str(), qm.nonEmptyRmse, static_cast<unsigned long long>(qm.nonEmptyVoxelCount));
        ImGui::Text("MAE: %.6f  |  Max Error: %.5f", qm.mae, qm.maxError);
        if (qm.temporalValid) {
            ImGui::Text("Temporal Error MAE: %.6f  |  Max: %.5f", qm.temporalMae, qm.temporalMax);
        }
    } else {
        ImGui::TextDisabled("Quality evaluation disabled or pending...");
    }

    ImGui::NextColumn();
    ImGui::Text("Rendered Image Linear-Color Quality (Baseline vs Compressed)");
    if (qm.imageValid) {
        if (std::isinf(qm.imagePsnr)) ImGui::TextColored(ImVec4(0.45f, 0.95f, 0.55f, 1.0f), "Render Image PSNR: Infinity dB");
        else ImGui::Text("Render Image PSNR: %.2f dB", qm.imagePsnr);
        ImGui::Text("Image RMSE: %.6f   |   MAE: %.6f", qm.imageRmse, qm.imageMae);
        ImGui::Text("Image Max Error: %.5f", qm.imageMaxError);
    } else {
        ImGui::TextDisabled("Image evaluation pending...");
    }
    ImGui::Columns(1);
}

void UI::DrawComparisonChart(const std::vector<BenchmarkSummaryRow>& rows, int chartIdx) {
    if (rows.empty()) {
        ImGui::TextDisabled("Run Automated Benchmark Suite to plot Rate-Distortion & performance curves.");
        return;
    }

    const ImVec2 canvasSize(std::max(ImGui::GetContentRegionAvail().x - 8.0f, 200.0f), 155.0f);
    ImVec2 p0 = ImGui::GetCursorScreenPos();
    ImVec2 p1(p0.x + canvasSize.x, p0.y + canvasSize.y);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(p0, p1, IM_COL32(22, 24, 30, 255));
    dl->AddRect(p0, p1, IM_COL32(90, 95, 110, 255));

    const float padL = 48.0f, padR = 16.0f, padT = 18.0f, padB = 26.0f;
    const float plotW = std::max(canvasSize.x - padL - padR, 40.0f);
    const float plotH = std::max(canvasSize.y - padT - padB, 40.0f);

    struct Pt { float x; float y; std::string lbl; ImU32 col; };
    std::vector<Pt> pts;
    const char* xLabel = "Compression Ratio (log2)";
    const char* yLabel = "PSNR (dB)";

    for (const auto& r : rows) {
        float x = 0.0f, y = 0.0f;
        bool valid = true;
        if (chartIdx == 5) {
            xLabel = "Payload (MiB)"; yLabel = "Allocated GPU (MiB)";
            x = static_cast<float>(r.logical.totalCompressedRepBytes) / (1024.0f * 1024.0f);
            y = static_cast<float>(r.allocatedBytes) / (1024.0f * 1024.0f);
        } else {
            double ratio = std::isinf(r.logical.effectiveCompressionRatio) ? 256.0 : std::clamp(r.logical.effectiveCompressionRatio, 1.0, 256.0);
            x = static_cast<float>(std::log2(ratio));
            if (chartIdx == 0) {
                yLabel = "PSNR (dB)";
                if (!r.quality.valid || std::isinf(r.quality.psnr)) { valid = false; }
                else y = static_cast<float>(r.quality.psnr);
            } else if (chartIdx == 1) {
                yLabel = "Encode (ms)";
                if (!r.avgEncodeMs) valid = false; else y = static_cast<float>(*r.avgEncodeMs);
            } else if (chartIdx == 2) {
                yLabel = "Decode (ms)";
                if (!r.avgDecodeMs) valid = false; else y = static_cast<float>(*r.avgDecodeMs);
            } else if (chartIdx == 3) {
                yLabel = "Render (ms)";
                y = static_cast<float>(r.avgRenderMs);
            } else {
                yLabel = "GPU Frame (ms)";
                y = static_cast<float>(r.avgGpuFrameMs);
            }
        }
        if (!valid) continue;
        ImU32 col = IM_COL32(90, 210, 255, 255);
        if (r.mode == CompressionMode::M4_VBC3D_Direct) col = IM_COL32(255, 110, 90, 255);
        else if (r.mode == CompressionMode::M5_VBC3D_DirectOpt) col = IM_COL32(95, 240, 120, 255);
        else if (r.mode >= CompressionMode::M8_ControlGrid_4_2 && r.mode <= CompressionMode::M11_ControlGrid_8_2) col = IM_COL32(250, 200, 75, 255);
        else if (r.mode == CompressionMode::M12_AdaptiveVBC3D) col = IM_COL32(230, 110, 245, 255);

        std::string lbl = std::string(CompressionModeShortName(r.mode)).substr(0, 6);
        pts.push_back({ x, y, lbl, col });
    }

    if (pts.empty()) {
        ImGui::Dummy(canvasSize);
        return;
    }

    float minX = pts[0].x, maxX = pts[0].x, minY = pts[0].y, maxY = pts[0].y;
    for (const auto& pt : pts) {
        minX = std::min(minX, pt.x); maxX = std::max(maxX, pt.x);
        minY = std::min(minY, pt.y); maxY = std::max(maxY, pt.y);
    }
    if (chartIdx != 0) minY = 0.0f;
    float spanX = std::max(maxX - minX, 0.5f);
    float spanY = std::max(maxY - minY, 0.2f);

    // Draw axes & labels
    dl->AddLine(ImVec2(p0.x + padL, p0.y + padT), ImVec2(p0.x + padL, p0.y + padT + plotH), IM_COL32(140, 145, 160, 255));
    dl->AddLine(ImVec2(p0.x + padL, p0.y + padT + plotH), ImVec2(p0.x + padL + plotW, p0.y + padT + plotH), IM_COL32(140, 145, 160, 255));

    char yMaxBuf[32], yMinBuf[32];
    std::snprintf(yMaxBuf, sizeof(yMaxBuf), "%.1f", maxY);
    std::snprintf(yMinBuf, sizeof(yMinBuf), "%.1f", minY);
    dl->AddText(ImVec2(p0.x + 4, p0.y + padT - 4), IM_COL32(190, 195, 210, 255), yMaxBuf);
    dl->AddText(ImVec2(p0.x + 4, p0.y + padT + plotH - 10), IM_COL32(190, 195, 210, 255), yMinBuf);
    dl->AddText(ImVec2(p0.x + padL + 8, p0.y + 2), IM_COL32(220, 225, 240, 255), yLabel);
    dl->AddText(ImVec2(p0.x + padL + plotW * 0.4f, p1.y - 16), IM_COL32(190, 195, 210, 255), xLabel);

    // Sort by X for polyline connection
    std::sort(pts.begin(), pts.end(), [](const Pt& a, const Pt& b) { return a.x < b.x; });
    auto toScreen = [&](float x, float y) {
        float sx = p0.x + padL + ((x - minX) / spanX) * plotW;
        float sy = p0.y + padT + plotH - ((y - minY) / spanY) * plotH;
        return ImVec2(sx, sy);
    };

    for (size_t i = 1; i < pts.size(); ++i) {
        dl->AddLine(toScreen(pts[i - 1].x, pts[i - 1].y), toScreen(pts[i].x, pts[i].y), IM_COL32(120, 130, 150, 140), 1.5f);
    }
    for (const auto& pt : pts) {
        ImVec2 sp = toScreen(pt.x, pt.y);
        dl->AddCircleFilled(sp, 4.5f, pt.col);
        dl->AddText(ImVec2(sp.x + 5, sp.y - 12), pt.col, pt.lbl.c_str());
    }

    ImGui::Dummy(canvasSize);
}

void UI::DrawBenchmarkTab(
    const SamplingBenchmarkResult& samplingResult,
    const BenchmarkRunner& benchRunner,
    UIState& uiState,
    UIActions& actions)
{
    ImGui::Columns(2, "BenchCols", true);

    ImGui::Text("Automated Standalone Benchmark (M0-M12, CSV Export)");
    ImGui::Checkbox("64^3", &uiState.benchRes64); ImGui::SameLine();
    ImGui::Checkbox("128^3", &uiState.benchRes128); ImGui::SameLine();
    ImGui::Checkbox("256^3", &uiState.benchRes256); ImGui::SameLine();
    ImGui::Checkbox("512^3", &uiState.benchRes512); ImGui::SameLine();
    ImGui::Checkbox("1024^3", &uiState.benchRes1024);

    // Compact M0..M12 checkboxes
    for (int i = 0; i < static_cast<int>(CompressionMode::Count); ++i) {
        if (i % 5 != 0) ImGui::SameLine();
        char tag[16];
        std::snprintf(tag, sizeof(tag), "M%d##bm%d", i, i);
        ImGui::Checkbox(tag, &uiState.benchModes[i]);
    }
    ImGui::Checkbox("Run Both SW & Direct (M6-M12)", &uiState.benchBothSwAndDirect);
    ImGui::SetNextItemWidth(85.0f); ImGui::InputInt("Warmup", &uiState.benchWarmupFrames);
    ImGui::SameLine();
    ImGui::SetNextItemWidth(85.0f); ImGui::InputInt("Measure", &uiState.benchMeasureFrames);
    ImGui::SameLine();
    ImGui::Checkbox("Separate Quality", &uiState.benchSeparateQuality);

    if (ImGui::Button("Run Automated Benchmark Suite")) actions.requestRunAutoBenchmark = true;
    ImGui::SameLine();
    if (ImGui::Button("Run Sampling Benchmark")) actions.requestRunSamplingBenchmark = true;

    if (!uiState.statusMessage.empty()) ImGui::TextWrapped("%s", uiState.statusMessage.c_str());

    if (samplingResult.valid) {
        ImGui::TextDisabled("Sampling Bench (%u samples): Uncomp=%.3fms | BC7HW=%s | Active(%s)=%.3fms",
            samplingResult.sampleCount,
            samplingResult.uncompressedMs,
            samplingResult.bc7HwMs >= 0.0 ? (std::to_string(samplingResult.bc7HwMs).substr(0, 5) + "ms").c_str() : "N/A",
            samplingResult.activeModeLabel.c_str(),
            samplingResult.activeDirectMs >= 0.0 ? samplingResult.activeDirectMs : 0.0);
    }

    ImGui::NextColumn();

    const char* chartNames[] = {
        "Rate-Distortion: Ratio vs PSNR",
        "Ratio vs Encode Time (ms)",
        "Ratio vs Decode Time (ms)",
        "Ratio vs Render Time (ms)",
        "Ratio vs GPU Frame Time (ms)",
        "Payload Size vs Allocated GPU Memory"
    };
    ImGui::SetNextItemWidth(260.0f);
    ImGui::Combo("Chart", &uiState.selectedChartIdx, chartNames, 6);
    DrawComparisonChart(benchRunner.GetLastSummary(), uiState.selectedChartIdx);

    const auto& rows = benchRunner.GetLastSummary();
    if (!rows.empty()) {
        if (ImGui::BeginTable("BenchSummaryTbl", 8, ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY, ImVec2(0, 95))) {
            ImGui::TableSetupColumn("Mode");
            ImGui::TableSetupColumn("Dec");
            ImGui::TableSetupColumn("Ratio");
            ImGui::TableSetupColumn("Enc");
            ImGui::TableSetupColumn("Ren");
            ImGui::TableSetupColumn("GPU");
            ImGui::TableSetupColumn("PSNR");
            ImGui::TableSetupColumn("NE-PSNR");
            ImGui::TableHeadersRow();
            for (const auto& r : rows) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0); ImGui::TextUnformatted(CompressionModeShortName(r.mode));
                ImGui::TableSetColumnIndex(1); ImGui::TextUnformatted(DecodeMethodName(r.decodeMethod));
                ImGui::TableSetColumnIndex(2); ImGui::Text("%.1f:1", r.logical.effectiveCompressionRatio);
                ImGui::TableSetColumnIndex(3); if (r.avgEncodeMs) ImGui::Text("%.3f", *r.avgEncodeMs); else ImGui::TextDisabled("--");
                ImGui::TableSetColumnIndex(4); ImGui::Text("%.3f", r.avgRenderMs);
                ImGui::TableSetColumnIndex(5); ImGui::Text("%.3f", r.avgGpuFrameMs);
                ImGui::TableSetColumnIndex(6);
                if (!r.quality.valid) ImGui::TextDisabled("--");
                else if (std::isinf(r.quality.psnr)) ImGui::Text("Inf");
                else ImGui::Text("%.1f", r.quality.psnr);
                ImGui::TableSetColumnIndex(7);
                if (!r.quality.valid) ImGui::TextDisabled("--");
                else if (std::isinf(r.quality.nonEmptyPsnr)) ImGui::Text("Inf");
                else ImGui::Text("%.1f", r.quality.nonEmptyPsnr);
            }
            ImGui::EndTable();
        }
    }

    ImGui::Columns(1);
}

} // namespace rvc
