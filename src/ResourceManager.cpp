#include "ResourceManager.h"

namespace rvc {

void ResourceManager::Initialize(DX12Context* ctx, MemoryTracker* memTracker) {
    m_ctx = ctx;
    m_memTracker = memTracker;
    m_activeBC7Backend = ctx->GetEnvironmentInfo().bc7HwBackend;
}

void ResourceManager::Shutdown() {
    if (m_ctx) {
        m_ctx->WaitForGpu();
    }
    ReleaseAllResources();
    m_hasValidConfig = false;
}

void ResourceManager::ReleaseResource(GpuResource& res) {
    if (res.IsValid() && m_memTracker && !res.trackingId.empty()) {
        m_memTracker->UntrackResource(res.trackingId);
    }
    if (m_ctx) {
        m_ctx->FreeSrvUav(res.srv);
        m_ctx->FreeSrvUav(res.uav);
    }
    res.resource.Reset();
    res.state = D3D12_RESOURCE_STATE_COMMON;
    res.trackingId.clear();
}

void ResourceManager::ReleaseAllResources() {
    ReleaseResource(m_sourceVolume);
    ReleaseResource(m_prevSourceVolume);
    ReleaseResource(m_bc7BlockBuffer);
    ReleaseResource(m_bc7CopyStagingBuffer);
    ReleaseResource(m_bc7Volume);
    ReleaseResource(m_vbc3dBuffer);
    ReleaseResource(m_decodedVolume);
    ReleaseResource(m_prevDecodedVolume);
    ReleaseResource(m_extendedBlockBuffer);
    ReleaseResource(m_prevExtendedBlockBuffer);
    ReleaseResource(m_optDiagBuffer);
    if (m_optDiagReadback && m_memTracker) m_memTracker->UntrackResource("OptDiagReadback");
    m_optDiagReadback.Reset();

    ReleaseResource(m_adaptiveBlockModes);
    ReleaseResource(m_adaptiveBlockSizes);
    ReleaseResource(m_adaptiveGroupSums);
    ReleaseResource(m_adaptiveMetadata);
    ReleaseResource(m_adaptivePayload);
    ReleaseResource(m_adaptiveFitCache);
    ReleaseResource(m_adaptiveStatsBuffer);
    if (m_adaptiveStatsReadback && m_memTracker) m_memTracker->UntrackResource("AdaptiveStatsReadback");
    m_adaptiveStatsReadback.Reset();

    ReleaseResource(m_directCountersBuffer);
    if (m_directCountersReadback && m_memTracker) m_memTracker->UntrackResource("DirectCountersReadback");
    m_directCountersReadback.Reset();

    ReleaseResource(m_baselineImage);
    ReleaseResource(m_compressedImage);
    ReleaseResource(m_differenceImage);
    ReleaseResource(m_sliceBaselineImage);
    ReleaseResource(m_sliceCompressedImage);

    ReleaseResource(m_errorPartialBuffer);
    ReleaseResource(m_errorResultBuffer);
    if (m_errorReadbackBuffer && m_memTracker) m_memTracker->UntrackResource("ErrorReadbackBuffer");
    m_errorReadbackBuffer.Reset();

    ReleaseResource(m_imageErrorPartialBuffer);
    ReleaseResource(m_imageErrorResultBuffer);
    if (m_imageErrorReadbackBuffer && m_memTracker) m_memTracker->UntrackResource("ImageErrorReadbackBuffer");
    m_imageErrorReadbackBuffer.Reset();

    ReleaseResource(m_samplingBenchBuffer);
    if (m_samplingBenchReadback && m_memTracker) m_memTracker->UntrackResource("SamplingBenchReadback");
    m_samplingBenchReadback.Reset();

    m_bc7Footprint = BC7CopyFootprintInfo{};
}

uint64_t ResourceManager::EstimateRequiredBytes(const ResourceConfig& cfg) const {
    const uint64_t orig = static_cast<uint64_t>(cfg.width) * cfg.height * cfg.depth * 4ULL;
    const auto lm = MemoryTracker::CalculateLogicalMetrics(
        cfg.width, cfg.height, cfg.depth, cfg.mode, 0, cfg.decodeMethod, cfg.m10Packing, nullptr);

    uint64_t total = orig; // SourceVolume
    if (cfg.enableTemporalError && cfg.enableQualityEval) total += orig;

    if (cfg.mode == CompressionMode::M1_BC7_HW) {
        total += lm.compressedBytes * 2ULL;
    } else if (cfg.mode == CompressionMode::M12_AdaptiveVBC3D) {
        // Worst-case dynamic payload capacity (orig) + metadata + scratch
        const uint64_t blocks8 = CeilDiv(cfg.width, 8ULL) * CeilDiv(cfg.height, 8ULL) * CeilDiv(cfg.depth, 8ULL);
        total += orig + blocks8 * 16ULL;
    } else if (cfg.mode != CompressionMode::M0_Baseline) {
        total += lm.actualCompressedBufferBytes;
    }

    if (lm.decodedMaterialized) {
        total += orig;
        if (cfg.enableTemporalError && cfg.enableQualityEval) total += orig;
    }

    const uint64_t imgBytes = static_cast<uint64_t>(cfg.renderWidth) * cfg.renderHeight * 8ULL;
    total += cfg.standaloneBenchmark ? imgBytes : (imgBytes * 5ULL);
    return total;
}

bool ResourceManager::ApplyConfig(const ResourceConfig& newConfig, std::string& outError) {
    outError.clear();

    if (newConfig.mode == CompressionMode::M1_BC7_HW && m_activeBC7Backend == BC7HardwareBackend::None) {
        outError = "M1 (BC7 HW) is unavailable on this GPU: " + m_ctx->GetEnvironmentInfo().bc7HwReason;
        return false;
    }

    if (m_memTracker && m_ctx->GetAdapter()) {
        m_memTracker->UpdateDxgiVideoMemoryInfo(m_ctx->GetAdapter());
        const auto& dxgi = m_memTracker->GetDxgiMemoryInfo();
        const uint64_t estimated = EstimateRequiredBytes(newConfig);
        if (dxgi.available && dxgi.localBudgetBytes > 0 && estimated > (dxgi.localBudgetBytes * 95ULL) / 100ULL) {
            std::ostringstream oss;
            oss << "Insufficient VRAM budget for " << newConfig.width << "x" << newConfig.height << "x" << newConfig.depth
                << " (" << CompressionModeShortName(newConfig.mode) << "): estimated "
                << FormatBytes(estimated) << " exceeds 95% of DXGI local budget ("
                << FormatBytes(dxgi.localBudgetBytes) << "). Keeping previous configuration.";
            outError = oss.str();
            return false;
        }
    }

    const ResourceConfig prevConfig = m_config;
    const bool hadPrev = m_hasValidConfig;

    m_ctx->WaitForGpu();
    ReleaseAllResources();

    std::string allocErr;
    if (AllocateAllForConfig(newConfig, allocErr)) {
        m_config = newConfig;
        m_hasValidConfig = true;
        return true;
    }

    outError = allocErr;
    ReleaseAllResources();
    if (hadPrev) {
        std::string rollbackErr;
        if (!AllocateAllForConfig(prevConfig, rollbackErr)) {
            outError += " (Rollback also failed: " + rollbackErr + ")";
            m_hasValidConfig = false;
        } else {
            m_config = prevConfig;
            m_hasValidConfig = true;
        }
    }
    return false;
}

bool ResourceManager::AllocateAllForConfig(const ResourceConfig& cfg, std::string& outError) {
    const uint32_t W = cfg.width;
    const uint32_t H = cfg.height;
    const uint32_t D = cfg.depth;

    // 1. SourceVolume: Texture3D RGBA8 UAV/SRV
    if (!CreateTexture3D(m_sourceVolume, "SourceVolume", ResourceCategory::SourceVolume,
                         W, H, D, DXGI_FORMAT_R8G8B8A8_UNORM, true, outError)) {
        return false;
    }

    if (cfg.enableTemporalError && cfg.enableQualityEval && !cfg.standaloneBenchmark) {
        if (!CreateTexture3D(m_prevSourceVolume, "PrevSourceVolume", ResourceCategory::SourceVolume,
                             W, H, D, DXGI_FORMAT_R8G8B8A8_UNORM, true, outError)) {
            return false;
        }
    }

    const uint64_t bc7BlocksX = CeilDiv(W, 4ULL);
    const uint64_t bc7BlocksY = CeilDiv(H, 4ULL);
    const uint64_t bc7BufferBytes = bc7BlocksX * bc7BlocksY * D * 16ULL;

    const uint64_t blocks4 = CeilDiv(W, 4ULL) * CeilDiv(H, 4ULL) * CeilDiv(D, 4ULL);
    const uint64_t blocks8 = CeilDiv(W, 8ULL) * CeilDiv(H, 8ULL) * CeilDiv(D, 8ULL);
    const bool needsDecodedTex = !IsModeDirectDecode(cfg.mode, cfg.decodeMethod) &&
                                 cfg.mode != CompressionMode::M0_Baseline;

    // 2. Codec-specific buffers
    if (cfg.mode == CompressionMode::M1_BC7_HW || cfg.mode == CompressionMode::M2_BC7_SW) {
        if (!CreateBuffer(m_bc7BlockBuffer, "BC7BlockBuffer", ResourceCategory::CompressedBlockBuffer,
                          bc7BufferBytes, 0, true, outError)) {
            return false;
        }
    }

    if (cfg.mode == CompressionMode::M1_BC7_HW) {
        const uint32_t texW = static_cast<uint32_t>(bc7BlocksX * 4ULL);
        const uint32_t texH = static_cast<uint32_t>(bc7BlocksY * 4ULL);

        if (m_activeBC7Backend == BC7HardwareBackend::Texture3D) {
            if (!CreateTexture3D(m_bc7Volume, "BC7Volume_Tex3D", ResourceCategory::BC7Texture,
                                 texW, texH, D, DXGI_FORMAT_BC7_UNORM, false, outError)) {
                return false;
            }
            m_bc7Footprint.footprints.resize(1);
            UINT numRows = 0;
            UINT64 rowSizeInBytes = 0, totalBytes = 0;
            m_ctx->GetDevice()->GetCopyableFootprints(
                &m_bc7Volume.desc, 0, 1, 0,
                m_bc7Footprint.footprints.data(), &numRows, &rowSizeInBytes, &totalBytes);

            m_bc7Footprint.totalFootprintBytes = totalBytes;
            m_bc7Footprint.rowPitchBytes = m_bc7Footprint.footprints[0].Footprint.RowPitch;
            m_bc7Footprint.tightRowBytes = static_cast<uint32_t>(bc7BlocksX * 16ULL);
            m_bc7Footprint.numRows = numRows;
            m_bc7Footprint.slicePitchBytes = m_bc7Footprint.rowPitchBytes * numRows;
            m_bc7Footprint.needsPackingPass = (m_bc7Footprint.rowPitchBytes != m_bc7Footprint.tightRowBytes) ||
                                              (totalBytes != bc7BufferBytes);
        } else if (m_activeBC7Backend == BC7HardwareBackend::Texture2DArray) {
            if (!CreateTexture2D(m_bc7Volume, "BC7Volume_Tex2DArray", ResourceCategory::BC7Texture,
                                 texW, texH, D, DXGI_FORMAT_BC7_UNORM, false, outError)) {
                return false;
            }
            m_bc7Footprint.footprints.resize(D);
            std::vector<UINT> numRows(D);
            std::vector<UINT64> rowSizes(D);
            UINT64 totalBytes = 0;
            m_ctx->GetDevice()->GetCopyableFootprints(
                &m_bc7Volume.desc, 0, D, 0,
                m_bc7Footprint.footprints.data(), numRows.data(), rowSizes.data(), &totalBytes);

            m_bc7Footprint.totalFootprintBytes = totalBytes;
            m_bc7Footprint.rowPitchBytes = m_bc7Footprint.footprints[0].Footprint.RowPitch;
            m_bc7Footprint.tightRowBytes = static_cast<uint32_t>(bc7BlocksX * 16ULL);
            m_bc7Footprint.numRows = numRows[0];
            m_bc7Footprint.slicePitchBytes = (D > 1)
                ? static_cast<uint32_t>(m_bc7Footprint.footprints[1].Offset - m_bc7Footprint.footprints[0].Offset)
                : static_cast<uint32_t>(totalBytes);
            m_bc7Footprint.needsPackingPass = (m_bc7Footprint.rowPitchBytes != m_bc7Footprint.tightRowBytes) ||
                                              (totalBytes != bc7BufferBytes);
        }

        if (m_bc7Footprint.needsPackingPass) {
            if (!CreateBuffer(m_bc7CopyStagingBuffer, "BC7CopyFootprintBuffer",
                              ResourceCategory::CopyStagingScratch,
                              m_bc7Footprint.totalFootprintBytes, 0, true, outError)) {
                return false;
            }
        }
    }

    // M3, M4, M5 share the exact same 32-byte VBC3DBlock StructuredBuffer
    if (cfg.mode == CompressionMode::M3_VBC3D_SW ||
        cfg.mode == CompressionMode::M4_VBC3D_Direct ||
        cfg.mode == CompressionMode::M5_VBC3D_DirectOpt) {
        if (!CreateBuffer(m_vbc3dBuffer, "VBC3DBuffer", ResourceCategory::CompressedBlockBuffer,
                          blocks4 * 32ULL, 32, true, outError)) {
            return false;
        }
    }

    // M6..M11 fixed-length ByteAddressBuffer
    if (cfg.mode >= CompressionMode::M6_VBC3D_2Bit && cfg.mode <= CompressionMode::M11_ControlGrid_8_2) {
        uint64_t extBytes = 0;
        std::string bufName = "ExtendedBlockBuffer";
        switch (cfg.mode) {
            case CompressionMode::M6_VBC3D_2Bit:
                extBytes = blocks4 * 24ULL; bufName = "VBC3D_2Bit_Buffer"; break;
            case CompressionMode::M7_VBC3D_1Bit:
                extBytes = blocks4 * 16ULL; bufName = "VBC3D_1Bit_Buffer"; break;
            case CompressionMode::M8_ControlGrid_4_2:
                extBytes = blocks4 * 16ULL; bufName = "ControlGrid_4_2_Buffer"; break;
            case CompressionMode::M9_ControlGrid_8_4:
                extBytes = blocks8 * 72ULL; bufName = "ControlGrid_8_4_Buffer"; break;
            case CompressionMode::M10_ControlGrid_8_3:
                extBytes = AlignUp(blocks8 * (cfg.m10Packing == M10PackingMode::Tight35Byte ? 35ULL : 36ULL), 4ULL);
                bufName = (cfg.m10Packing == M10PackingMode::Tight35Byte)
                    ? "ControlGrid_8_3_Tight35B_Buffer" : "ControlGrid_8_3_Aligned36B_Buffer";
                break;
            case CompressionMode::M11_ControlGrid_8_2:
                extBytes = blocks8 * 16ULL; bufName = "ControlGrid_8_2_Buffer"; break;
            default: break;
        }
        // Add +4 bytes tail guard so unaligned ByteAddressBuffer loads on the last 35B block never read past end
        if (!CreateBuffer(m_extendedBlockBuffer, bufName, ResourceCategory::CompressedBlockBuffer,
                          extBytes + 4ULL, 0, true, outError)) {
            return false;
        }
        if (cfg.enableEncoderOptBuffers) {
            if (!CreateBuffer(m_prevExtendedBlockBuffer, bufName + "_Prev", ResourceCategory::CopyStagingScratch,
                              extBytes + 4ULL, 0, true, outError)) {
                return false;
            }
            const uint64_t numBlocks = (cfg.mode == CompressionMode::M8_ControlGrid_4_2 ||
                                        cfg.mode == CompressionMode::M6_VBC3D_2Bit ||
                                        cfg.mode == CompressionMode::M7_VBC3D_1Bit) ? blocks4 : blocks8;
            const uint64_t diagBytes = std::max<uint64_t>(numBlocks * 8ULL, 64ULL);
            if (!CreateBuffer(m_optDiagBuffer, "OptDiagBuffer", ResourceCategory::ProfilerAndOther,
                              diagBytes, 0, true, outError)) {
                return false;
            }
            if (!CreateReadbackBuffer(m_optDiagReadback, "OptDiagReadback", ResourceCategory::ProfilerAndOther,
                                      diagBytes, outError)) {
                return false;
            }
        }
    }

    // M12 Adaptive & Sparse VBC3D buffers
    if (cfg.mode == CompressionMode::M12_AdaptiveVBC3D) {
        const uint64_t numGroups = std::max<uint64_t>(CeilDiv(blocks8, 256ULL), 1ULL);
        // Worst-case payload buffer capacity: blocks8 * 2048 bytes (exact raw capacity)
        const uint64_t maxPayloadBytes = blocks8 * 2048ULL;

        if (!CreateBuffer(m_adaptiveBlockModes, "AdaptiveBlockModes", ResourceCategory::CopyStagingScratch,
                          blocks8 * sizeof(uint32_t), sizeof(uint32_t), true, outError)) return false;
        if (!CreateBuffer(m_adaptiveBlockSizes, "AdaptiveBlockSizes", ResourceCategory::CopyStagingScratch,
                          blocks8 * sizeof(uint32_t), sizeof(uint32_t), true, outError)) return false;
        if (!CreateBuffer(m_adaptiveGroupSums, "AdaptiveGroupSums", ResourceCategory::CopyStagingScratch,
                          numGroups * sizeof(uint32_t), sizeof(uint32_t), true, outError)) return false;
        if (!CreateBuffer(m_adaptiveMetadata, "AdaptiveMetadataTable", ResourceCategory::CompressedBlockBuffer,
                          blocks8 * 8ULL, 8, true, outError)) return false;
        if (!CreateBuffer(m_adaptivePayload, "AdaptivePayloadBuffer", ResourceCategory::CompressedBlockBuffer,
                          maxPayloadBytes, 0, true, outError)) return false;
        if (cfg.enableEncoderOptBuffers) {
            if (!CreateBuffer(m_adaptiveFitCache, "AdaptiveFitCache", ResourceCategory::CopyStagingScratch,
                              blocks8 * 72ULL, 0, true, outError)) return false;
        }
        if (!CreateBuffer(m_adaptiveStatsBuffer, "AdaptiveStatsBuffer", ResourceCategory::ProfilerAndOther,
                          kAdaptiveStatsUints * sizeof(uint32_t), 0, true, outError)) return false;
        if (!CreateReadbackBuffer(m_adaptiveStatsReadback, "AdaptiveStatsReadback", ResourceCategory::ProfilerAndOther,
                                  kAdaptiveStatsUints * sizeof(uint32_t) * kFrameCount, outError)) return false;
    }

    if (needsDecodedTex) {
        if (!CreateTexture3D(m_decodedVolume, "DecodedVolume", ResourceCategory::DecodedVolume,
                             W, H, D, DXGI_FORMAT_R8G8B8A8_UNORM, true, outError)) {
            return false;
        }
        if (cfg.enableTemporalError && cfg.enableQualityEval && !cfg.standaloneBenchmark) {
            if (!CreateTexture3D(m_prevDecodedVolume, "PrevDecodedVolume", ResourceCategory::DecodedVolume,
                                 W, H, D, DXGI_FORMAT_R8G8B8A8_UNORM, true, outError)) {
                return false;
            }
        }
    }

    // Direct Decode debug counters buffer (always tiny 16 bytes so shader binding u1 is always valid!)
    if (!CreateBuffer(m_directCountersBuffer, "DirectCountersBuffer", ResourceCategory::ProfilerAndOther,
                      kDirectCounterCount * sizeof(uint32_t), 0, true, outError)) {
        return false;
    }
    if (!CreateReadbackBuffer(m_directCountersReadback, "DirectCountersReadback", ResourceCategory::ProfilerAndOther,
                              kDirectCounterCount * sizeof(uint32_t) * kFrameCount, outError)) {
        return false;
    }

    // 3. Render Targets
    const uint32_t rw = std::max(cfg.renderWidth, 1u);
    const uint32_t rh = std::max(cfg.renderHeight, 1u);

    if (cfg.standaloneBenchmark) {
        if (cfg.mode == CompressionMode::M0_Baseline) {
            if (!CreateTexture2D(m_baselineImage, "BaselineImage", ResourceCategory::RenderTargetsAndEval,
                                 rw, rh, 1, DXGI_FORMAT_R16G16B16A16_FLOAT, true, outError)) return false;
        } else {
            if (!CreateTexture2D(m_compressedImage, "CompressedImage", ResourceCategory::RenderTargetsAndEval,
                                 rw, rh, 1, DXGI_FORMAT_R16G16B16A16_FLOAT, true, outError)) return false;
        }
    } else {
        if (!CreateTexture2D(m_baselineImage, "BaselineImage", ResourceCategory::RenderTargetsAndEval,
                             rw, rh, 1, DXGI_FORMAT_R16G16B16A16_FLOAT, true, outError)) return false;
        if (!CreateTexture2D(m_compressedImage, "CompressedImage", ResourceCategory::RenderTargetsAndEval,
                             rw, rh, 1, DXGI_FORMAT_R16G16B16A16_FLOAT, true, outError)) return false;
        if (!CreateTexture2D(m_differenceImage, "DifferenceImage", ResourceCategory::RenderTargetsAndEval,
                             rw, rh, 1, DXGI_FORMAT_R16G16B16A16_FLOAT, true, outError)) return false;
        if (!CreateTexture2D(m_sliceBaselineImage, "SliceBaselineImage", ResourceCategory::RenderTargetsAndEval,
                             rw, rh, 1, DXGI_FORMAT_R16G16B16A16_FLOAT, true, outError)) return false;
        if (!CreateTexture2D(m_sliceCompressedImage, "SliceCompressedImage", ResourceCategory::RenderTargetsAndEval,
                             rw, rh, 1, DXGI_FORMAT_R16G16B16A16_FLOAT, true, outError)) return false;
    }

    // 4. Error Evaluation & Reduction Buffers
    if (cfg.enableQualityEval) {
        const uint64_t volGroups = std::max<uint64_t>(CeilDiv(W, 8ULL) * CeilDiv(H, 8ULL) * CeilDiv(D, 4ULL), 1ULL);
        const uint64_t imgGroups = std::max<uint64_t>(CeilDiv(rw, 16ULL) * CeilDiv(rh, 16ULL), 1ULL);

        if (!CreateBuffer(m_errorPartialBuffer, "ErrorPartialBuffer", ResourceCategory::RenderTargetsAndEval,
                          volGroups * kErrorAccumStride, kErrorAccumStride, true, outError)) return false;
        if (!CreateBuffer(m_errorResultBuffer, "ErrorResultBuffer", ResourceCategory::RenderTargetsAndEval,
                          kErrorAccumStride, kErrorAccumStride, true, outError)) return false;
        if (!CreateReadbackBuffer(m_errorReadbackBuffer, "ErrorReadbackBuffer", ResourceCategory::RenderTargetsAndEval,
                                  kErrorAccumStride * kFrameCount, outError)) return false;

        if (!cfg.standaloneBenchmark) {
            if (!CreateBuffer(m_imageErrorPartialBuffer, "ImageErrorPartialBuffer", ResourceCategory::RenderTargetsAndEval,
                              imgGroups * kErrorAccumStride, kErrorAccumStride, true, outError)) return false;
            if (!CreateBuffer(m_imageErrorResultBuffer, "ImageErrorResultBuffer", ResourceCategory::RenderTargetsAndEval,
                              kErrorAccumStride, kErrorAccumStride, true, outError)) return false;
            if (!CreateReadbackBuffer(m_imageErrorReadbackBuffer, "ImageErrorReadbackBuffer", ResourceCategory::RenderTargetsAndEval,
                                      kErrorAccumStride * kFrameCount, outError)) return false;
        }
    }

    if (cfg.enableSamplingBenchBuffers) {
        if (!EnsureSamplingBenchmarkResources(outError)) return false;
    }

    return true;
}

bool ResourceManager::EnsureSamplingBenchmarkResources(std::string& outError) {
    if (m_samplingBenchBuffer.IsValid() && m_samplingBenchReadback) return true;
    constexpr uint64_t kBenchBytes = 4096 * sizeof(uint32_t);
    if (!CreateBuffer(m_samplingBenchBuffer, "SamplingBenchBuffer", ResourceCategory::ProfilerAndOther,
                      kBenchBytes, sizeof(uint32_t), true, outError)) return false;
    if (!CreateReadbackBuffer(m_samplingBenchReadback, "SamplingBenchReadback", ResourceCategory::ProfilerAndOther,
                              kBenchBytes, outError)) return false;
    return true;
}

bool ResourceManager::CreateTexture3D(
    GpuResource& out, const std::string& name, ResourceCategory cat,
    uint32_t w, uint32_t h, uint32_t d, DXGI_FORMAT format, bool allowUav, std::string& outError)
{
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;

    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    desc.Width = w;
    desc.Height = h;
    desc.DepthOrArraySize = static_cast<UINT16>(d);
    desc.MipLevels = 1;
    desc.Format = format;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    desc.Flags = allowUav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;

    ComPtr<ID3D12Resource> res;
    HRESULT hr = m_ctx->GetDevice()->CreateCommittedResource(
        &hp, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&res));
    if (FAILED(hr)) {
        std::ostringstream oss;
        oss << "Failed to allocate Texture3D '" << name << "' (" << w << "x" << h << "x" << d
            << "), HRESULT=0x" << std::hex << static_cast<uint32_t>(hr);
        outError = oss.str();
        return false;
    }

    out.resource = res;
    out.desc = desc;
    out.state = D3D12_RESOURCE_STATE_COMMON;
    out.trackingId = name;
    out.category = cat;

    out.srv = m_ctx->AllocateSrvUav();
    D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc{};
    srvDesc.Format = format;
    srvDesc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
    srvDesc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srvDesc.Texture3D.MipLevels = 1;
    m_ctx->GetDevice()->CreateShaderResourceView(res.Get(), &srvDesc, out.srv.cpu);

    if (allowUav) {
        out.uav = m_ctx->AllocateSrvUav();
        D3D12_UNORDERED_ACCESS_VIEW_DESC uavDesc{};
        uavDesc.Format = format;
        uavDesc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
        uavDesc.Texture3D.MipSlice = 0;
        uavDesc.Texture3D.FirstWSlice = 0;
        uavDesc.Texture3D.WSize = d;
        m_ctx->GetDevice()->CreateUnorderedAccessView(res.Get(), nullptr, &uavDesc, out.uav.cpu);
    }

    if (m_memTracker) m_memTracker->TrackResource(name, cat, m_ctx->GetDevice(), desc);
    return true;
}

bool ResourceManager::CreateTexture2D(
    GpuResource& out, const std::string& name, ResourceCategory cat,
    uint32_t w, uint32_t h, uint32_t arraySize, DXGI_FORMAT format, bool allowUav, std::string& outError)
{
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;

    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Width = w;
    desc.Height = h;
    desc.DepthOrArraySize = static_cast<UINT16>(arraySize);
    desc.MipLevels = 1;
    desc.Format = format;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
    desc.Flags = allowUav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;

    ComPtr<ID3D12Resource> res;
    HRESULT hr = m_ctx->GetDevice()->CreateCommittedResource(
        &hp, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&res));
    if (FAILED(hr)) {
        std::ostringstream oss;
        oss << "Failed to allocate Texture2D '" << name << "' (" << w << "x" << h << "x" << arraySize
            << "), HRESULT=0x" << std::hex << static_cast<uint32_t>(hr);
        outError = oss.str();
        return false;
    }

    out.resource = res;
    out.desc = desc;
    out.state = D3D12_RESOURCE_STATE_COMMON;
    out.trackingId = name;
    out.category = cat;

    out.srv = m_ctx->AllocateSrvUav();
    D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc{};
    srvDesc.Format = format;
    srvDesc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    if (arraySize > 1) {
        srvDesc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
        srvDesc.Texture2DArray.MipLevels = 1;
        srvDesc.Texture2DArray.ArraySize = arraySize;
    } else {
        srvDesc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srvDesc.Texture2D.MipLevels = 1;
    }
    m_ctx->GetDevice()->CreateShaderResourceView(res.Get(), &srvDesc, out.srv.cpu);

    if (allowUav) {
        out.uav = m_ctx->AllocateSrvUav();
        D3D12_UNORDERED_ACCESS_VIEW_DESC uavDesc{};
        uavDesc.Format = format;
        if (arraySize > 1) {
            uavDesc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            uavDesc.Texture2DArray.ArraySize = arraySize;
        } else {
            uavDesc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        }
        m_ctx->GetDevice()->CreateUnorderedAccessView(res.Get(), nullptr, &uavDesc, out.uav.cpu);
    }

    if (m_memTracker) m_memTracker->TrackResource(name, cat, m_ctx->GetDevice(), desc);
    return true;
}

bool ResourceManager::CreateBuffer(
    GpuResource& out, const std::string& name, ResourceCategory cat,
    uint64_t byteSize, uint32_t structStride, bool allowUav, std::string& outError)
{
    const uint64_t alignedSize = std::max<uint64_t>(AlignUp(byteSize, 16ULL), 16ULL);

    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;

    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = alignedSize;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = DXGI_FORMAT_UNKNOWN;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = allowUav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;

    ComPtr<ID3D12Resource> res;
    HRESULT hr = m_ctx->GetDevice()->CreateCommittedResource(
        &hp, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&res));
    if (FAILED(hr)) {
        std::ostringstream oss;
        oss << "Failed to allocate Buffer '" << name << "' (" << FormatBytes(alignedSize)
            << "), HRESULT=0x" << std::hex << static_cast<uint32_t>(hr);
        outError = oss.str();
        return false;
    }

    out.resource = res;
    out.desc = desc;
    out.state = D3D12_RESOURCE_STATE_COMMON;
    out.trackingId = name;
    out.category = cat;

    out.srv = m_ctx->AllocateSrvUav();
    D3D12_SHADER_RESOURCE_VIEW_DESC srvDesc{};
    srvDesc.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
    srvDesc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    if (structStride == 0) {
        srvDesc.Format = DXGI_FORMAT_R32_TYPELESS;
        srvDesc.Buffer.NumElements = static_cast<UINT>(alignedSize / 4ULL);
        srvDesc.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
    } else {
        srvDesc.Format = DXGI_FORMAT_UNKNOWN;
        srvDesc.Buffer.NumElements = static_cast<UINT>(alignedSize / structStride);
        srvDesc.Buffer.StructureByteStride = structStride;
    }
    m_ctx->GetDevice()->CreateShaderResourceView(res.Get(), &srvDesc, out.srv.cpu);

    if (allowUav) {
        out.uav = m_ctx->AllocateSrvUav();
        D3D12_UNORDERED_ACCESS_VIEW_DESC uavDesc{};
        uavDesc.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        if (structStride == 0) {
            uavDesc.Format = DXGI_FORMAT_R32_TYPELESS;
            uavDesc.Buffer.NumElements = static_cast<UINT>(alignedSize / 4ULL);
            uavDesc.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
        } else {
            uavDesc.Format = DXGI_FORMAT_UNKNOWN;
            uavDesc.Buffer.NumElements = static_cast<UINT>(alignedSize / structStride);
            uavDesc.Buffer.StructureByteStride = structStride;
        }
        m_ctx->GetDevice()->CreateUnorderedAccessView(res.Get(), nullptr, &uavDesc, out.uav.cpu);
    }

    if (m_memTracker) m_memTracker->TrackResource(name, cat, m_ctx->GetDevice(), desc);
    return true;
}

bool ResourceManager::CreateReadbackBuffer(
    ComPtr<ID3D12Resource>& out, const std::string& name, ResourceCategory cat,
    uint64_t byteSize, std::string& outError)
{
    const uint64_t alignedSize = std::max<uint64_t>(AlignUp(byteSize, 256ULL), 256ULL);
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_READBACK;

    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = alignedSize;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = DXGI_FORMAT_UNKNOWN;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

    HRESULT hr = m_ctx->GetDevice()->CreateCommittedResource(
        &hp, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&out));
    if (FAILED(hr)) {
        std::ostringstream oss;
        oss << "Failed to allocate ReadbackBuffer '" << name << "', HRESULT=0x"
            << std::hex << static_cast<uint32_t>(hr);
        outError = oss.str();
        return false;
    }
    if (m_memTracker) m_memTracker->TrackResource(name, cat, m_ctx->GetDevice(), desc);
    return true;
}

} // namespace rvc
