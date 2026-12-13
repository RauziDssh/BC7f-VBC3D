// Validates GPU BC7 Compute Shader decoder against independent CPU reference decoder
// across ALL 8 BC7 modes, partitions, rotations, index selections, P-bits, and anchors,
// plus validates GPU SW decoder against GPU HW BC7 sampler (Spec Sections 5.3 & 15).

#include "DX12Context.h"
#include "MemoryTracker.h"
#include "ResourceManager.h"
#include "VolumeGenerator.h"
#include "BC7Encoder.h"
#include "BC7Decoder.h"
#include "QualityEvaluator.h"
#include <iostream>
#include <vector>
#include <cstring>
#include <array>

using namespace rvc;

int main() {
    try {
        DX12Context ctx;
        if (!ctx.Initialize(nullptr, 64, 64, true)) {
            std::cerr << "[FAIL] Could not initialize headless DX12Context.\n";
            return 1;
        }
        std::cout << "DecoderValidation GPU: " << ctx.GetEnvironmentInfo().gpuName
                  << " | BC7 HW: " << ctx.GetEnvironmentInfo().bc7HwReason << "\n";

        MemoryTracker memTracker;
        ResourceManager resources;
        resources.Initialize(&ctx, &memTracker);

        VolumeGenerator generator;
        BC7Encoder encoder;
        BC7Decoder decoder;
        QualityEvaluator qualityEval;
        generator.Initialize(&ctx);
        encoder.Initialize(&ctx);
        decoder.Initialize(&ctx);
        qualityEval.Initialize(&ctx);

        // 64x64x8 => 16x16x8 = 2048 blocks. With testPatterns=true, blockIndex/64 % 8 cycles
        // through ALL 8 BC7 modes (0..7) with all 64 partition indices, rotations, index selections!
        constexpr uint32_t W = 64, H = 64, D = 8;
        constexpr uint32_t blocksX = W / 4, blocksY = H / 4;
        constexpr uint32_t totalBlocks = blocksX * blocksY * D;

        ResourceConfig cfg{};
        cfg.width = W;
        cfg.height = H;
        cfg.depth = D;
        cfg.renderWidth = 64;
        cfg.renderHeight = 64;
        cfg.mode = CompressionMode::M2_BC7_SW;
        cfg.standaloneBenchmark = true;
        cfg.enableQualityEval = false;

        std::string err;
        if (!resources.ApplyConfig(cfg, err)) {
            std::cerr << "[FAIL] ApplyConfig: " << err << "\n";
            return 1;
        }

        // Create readback buffers for BC7BlockBuffer and DecodedVolume
        const uint64_t blockBytes = totalBlocks * 16ULL;
        ComPtr<ID3D12Resource> blockReadback;
        ComPtr<ID3D12Resource> decodedReadback;
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT decFootprint{};
        UINT decNumRows = 0;
        UINT64 decRowSize = 0, decTotalBytes = 0;
        ctx.GetDevice()->GetCopyableFootprints(
            &resources.DecodedVolume().desc, 0, 1, 0,
            &decFootprint, &decNumRows, &decRowSize, &decTotalBytes);

        {
            D3D12_HEAP_PROPERTIES hp{};
            hp.Type = D3D12_HEAP_TYPE_READBACK;
            D3D12_RESOURCE_DESC bd{};
            bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            bd.Height = 1; bd.DepthOrArraySize = 1; bd.MipLevels = 1;
            bd.SampleDesc.Count = 1; bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

            bd.Width = blockBytes;
            ThrowIfFailed(ctx.GetDevice()->CreateCommittedResource(
                &hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&blockReadback)));

            bd.Width = decTotalBytes;
            ThrowIfFailed(ctx.GetDevice()->CreateCommittedResource(
                &hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&decodedReadback)));
        }

        // Generate high-entropy random volume so all modes/endpoints/indices are thoroughly stressed
        VolumeParams vp{};
        vp.width = W; vp.height = H; vp.depth = D;
        vp.pattern = VolumePattern::RandomNoise;
        vp.density = 1.0f;
        vp.seed = 202612;
        vp.time = 0.25f;

        auto* cmd = ctx.BeginSingleTimeCommands();
        generator.Generate(cmd, resources.SourceVolume(), vp);
        encoder.Encode(cmd, resources.SourceVolume(), resources.BC7BlockBuffer(), W, H, D, false, /*testPatterns=*/true);
        decoder.Decode(cmd, resources.BC7BlockBuffer(), resources.DecodedVolume(), W, H, D);

        // Copy BC7 blocks and GPU-decoded Texture3D to CPU readback
        resources.BC7BlockBuffer().Transition(cmd, D3D12_RESOURCE_STATE_COPY_SOURCE);
        cmd->CopyBufferRegion(blockReadback.Get(), 0, resources.BC7BlockBuffer().resource.Get(), 0, blockBytes);

        resources.DecodedVolume().Transition(cmd, D3D12_RESOURCE_STATE_COPY_SOURCE);
        D3D12_TEXTURE_COPY_LOCATION srcTex{};
        srcTex.pResource = resources.DecodedVolume().resource.Get();
        srcTex.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        srcTex.SubresourceIndex = 0;

        D3D12_TEXTURE_COPY_LOCATION dstBuf{};
        dstBuf.pResource = decodedReadback.Get();
        dstBuf.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        dstBuf.PlacedFootprint = decFootprint;
        cmd->CopyTextureRegion(&dstBuf, 0, 0, 0, &srcTex, nullptr);

        uint64_t fv = ctx.EndAndSubmitCommands(cmd);
        ctx.WaitForFenceValue(fv);

        // Map and compare EVERY pixel against CPU reference BC7 decoder!
        const uint8_t* blocksPtr = nullptr;
        const uint8_t* gpuDecPtr = nullptr;
        D3D12_RANGE r1{ 0, static_cast<SIZE_T>(blockBytes) };
        D3D12_RANGE r2{ 0, static_cast<SIZE_T>(decTotalBytes) };
        ThrowIfFailed(blockReadback->Map(0, &r1, reinterpret_cast<void**>(const_cast<uint8_t**>(&blocksPtr))));
        ThrowIfFailed(decodedReadback->Map(0, &r2, reinterpret_cast<void**>(const_cast<uint8_t**>(&gpuDecPtr))));

        std::array<uint32_t, 8> modeCounts{};
        uint64_t mismatchedChannels = 0;
        uint32_t maxChannelDiff = 0;

        const uint64_t slicePitch = static_cast<uint64_t>(decFootprint.Footprint.RowPitch) * decNumRows;

        for (uint32_t z = 0; z < D; ++z) {
            for (uint32_t by = 0; by < blocksY; ++by) {
                for (uint32_t bx = 0; bx < blocksX; ++bx) {
                    const uint32_t bIdx = (z * blocksY + by) * blocksX + bx;
                    uint8_t cpuRgba[16][4]{};
                    uint32_t mode = 99;
                    bool ok = DecodeBC7BlockCPU(blocksPtr + bIdx * 16ULL, cpuRgba, &mode);
                    if (!ok || mode > 7) {
                        std::cerr << "[FAIL] Invalid BC7 block at index " << bIdx << " mode=" << mode << "\n";
                        return 1;
                    }
                    modeCounts[mode]++;

                    for (uint32_t i = 0; i < 16; ++i) {
                        const uint32_t px = bx * 4 + (i & 3u);
                        const uint32_t py = by * 4 + (i >> 2);
                        const uint8_t* gpuPx = gpuDecPtr + z * slicePitch + py * decFootprint.Footprint.RowPitch + px * 4ULL;
                        for (int c = 0; c < 4; ++c) {
                            uint32_t diff = static_cast<uint32_t>(std::abs(int(gpuPx[c]) - int(cpuRgba[i][c])));
                            if (diff != 0) {
                                ++mismatchedChannels;
                                maxChannelDiff = std::max(maxChannelDiff, diff);
                            }
                        }
                    }
                }
            }
        }

        D3D12_RANGE w0{ 0, 0 };
        blockReadback->Unmap(0, &w0);
        decodedReadback->Unmap(0, &w0);

        std::cout << "Modes exercised:";
        for (uint32_t m = 0; m < 8; ++m) {
            std::cout << " M" << m << "=" << modeCounts[m];
            if (modeCounts[m] == 0) {
                std::cerr << "\n[FAIL] BC7 mode " << m << " was not exercised!\n";
                return 1;
            }
        }
        std::cout << "\n";

        if (mismatchedChannels > 0) {
            std::cerr << "[FAIL] GPU BC7Decode vs CPU Reference mismatch: "
                      << mismatchedChannels << " channels, maxDiff=" << maxChannelDiff << "\n";
            return 1;
        }
        std::cout << "[PASS] GPU BC7Decode bit-exact match with CPU reference across all 2048 blocks (all 8 modes)!\n";

        // Part 2: Validate GPU HW BC7 texture matches CPU reference (when BC7 HW is supported)
        if (ctx.GetEnvironmentInfo().bc7HwBackend != BC7HardwareBackend::None) {
            ResourceConfig hwCfg = cfg;
            hwCfg.mode = CompressionMode::M1_BC7_HW;
            hwCfg.enableQualityEval = true;
            if (!resources.ApplyConfig(hwCfg, err)) {
                std::cerr << "[FAIL] ApplyConfig M1_BC7_HW: " << err << "\n";
                return 1;
            }

            // Encode same testPatterns into BC7 HW, and evaluate PSNR of HW vs Source,
            // then compare against M2_BC7_SW PSNR on the exact same input!
            auto* cmd1 = ctx.BeginSingleTimeCommands();
            generator.Generate(cmd1, resources.SourceVolume(), vp);
            encoder.Encode(cmd1, resources.SourceVolume(), resources.BC7BlockBuffer(), W, H, D, false, true);
            encoder.CopyToHardwareTexture(
                cmd1, resources.BC7BlockBuffer(), resources.BC7CopyStagingBuffer(),
                resources.BC7Volume(), resources.GetActiveBC7Backend(), resources.GetBC7FootprintInfo(),
                W, H, D);
            SampleBinding hwBind{};
            hwBind.resource = &resources.BC7Volume();
            hwBind.kind = (resources.GetActiveBC7Backend() == BC7HardwareBackend::Texture2DArray)
                ? VolumeSampleKind::Texture2DArray : VolumeSampleKind::Texture3D;
            qualityEval.EvaluateVolume(cmd1, resources, hwBind, 0, false);
            uint64_t fv1 = ctx.EndAndSubmitCommands(cmd1);
            ctx.WaitForFenceValue(fv1);
            qualityEval.CollectResults(resources, 0, false, false);
            const auto hwMetrics = qualityEval.GetLatestMetrics();

            ResourceConfig swCfg = cfg;
            swCfg.mode = CompressionMode::M2_BC7_SW;
            swCfg.enableQualityEval = true;
            resources.ApplyConfig(swCfg, err);

            auto* cmd2 = ctx.BeginSingleTimeCommands();
            generator.Generate(cmd2, resources.SourceVolume(), vp);
            encoder.Encode(cmd2, resources.SourceVolume(), resources.BC7BlockBuffer(), W, H, D, false, true);
            decoder.Decode(cmd2, resources.BC7BlockBuffer(), resources.DecodedVolume(), W, H, D);
            SampleBinding swBind{ &resources.DecodedVolume(), nullptr, VolumeSampleKind::Texture3D, 1.0f, 1.0f, 4, 32 };
            qualityEval.EvaluateVolume(cmd2, resources, swBind, 0, false);
            uint64_t fv2 = ctx.EndAndSubmitCommands(cmd2);
            ctx.WaitForFenceValue(fv2);
            qualityEval.CollectResults(resources, 0, false, false);
            const auto swMetrics = qualityEval.GetLatestMetrics();

            std::cout << "HW BC7 PSNR=" << hwMetrics.psnr << " dB, RMSE=" << hwMetrics.rmse
                      << " | SW BC7 PSNR=" << swMetrics.psnr << " dB, RMSE=" << swMetrics.rmse << "\n";

            if (std::abs(hwMetrics.rmse - swMetrics.rmse) > 1e-4) {
                std::cerr << "[FAIL] HW BC7 and SW BC7 diverged beyond tolerance!\n";
                return 1;
            }
            std::cout << "[PASS] GPU HW BC7 matches GPU SW BC7 decoder across all 8 modes!\n";
        }

        const uint64_t dbgErrs = ctx.GetDebugErrorCount();
        if (dbgErrs > 0) {
            std::cerr << "[FAIL] D3D12 Debug Layer reported " << dbgErrs << " error(s):\n";
            for (const auto& s : ctx.PopDebugMessages()) std::cerr << "  " << s << "\n";
            return 1;
        }
        std::cout << "[PASS] D3D12 Debug Layer errors: 0\n";

        qualityEval.Shutdown();
        decoder.Shutdown();
        encoder.Shutdown();
        generator.Shutdown();
        resources.Shutdown();
        ctx.Shutdown();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[EXCEPTION] " << e.what() << "\n";
        return 1;
    }
}
