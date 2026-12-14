#include "CompressionManager.h"

namespace rvc {

void CompressionManager::Initialize(DX12Context* ctx) {
    m_bc7Encoder.Initialize(ctx);
    m_bc7Decoder.Initialize(ctx);
    m_vbc3dEncoder.Initialize(ctx);
    m_vbc3dDecoder.Initialize(ctx);
    m_lowBitCodec.Initialize(ctx);
    m_cgCodec.Initialize(ctx);
    m_adaptiveCodec.Initialize(ctx);
}

void CompressionManager::Shutdown() {
    m_adaptiveCodec.Shutdown();
    m_cgCodec.Shutdown();
    m_lowBitCodec.Shutdown();
    m_vbc3dDecoder.Shutdown();
    m_vbc3dEncoder.Shutdown();
    m_bc7Decoder.Shutdown();
    m_bc7Encoder.Shutdown();
}

void CompressionManager::Execute(
    ID3D12GraphicsCommandList* cmd,
    ResourceManager& resources,
    const CodecParams& codecParams,
    uint32_t frameSlot,
    GPUProfiler* profiler)
{
    const auto& cfg = resources.GetConfig();
    const uint32_t W = cfg.width;
    const uint32_t H = cfg.height;
    const uint32_t D = cfg.depth;
    const bool swDecode = !IsModeDirectDecode(codecParams.mode, codecParams.decodeMethod);

    switch (codecParams.mode) {
        case CompressionMode::M0_Baseline:
            break;

        case CompressionMode::M1_BC7_HW:
            m_bc7Encoder.Encode(cmd, resources.SourceVolume(), resources.BC7BlockBuffer(),
                                W, H, D, codecParams.bc7PartialRefinement, false, profiler);
            m_bc7Encoder.CopyToHardwareTexture(
                cmd, resources.BC7BlockBuffer(), resources.BC7CopyStagingBuffer(),
                resources.BC7Volume(), resources.GetActiveBC7Backend(),
                resources.GetBC7FootprintInfo(), W, H, D, profiler);
            break;

        case CompressionMode::M2_BC7_SW:
            m_bc7Encoder.Encode(cmd, resources.SourceVolume(), resources.BC7BlockBuffer(),
                                W, H, D, codecParams.bc7PartialRefinement, false, profiler);
            m_bc7Decoder.Decode(cmd, resources.BC7BlockBuffer(), resources.DecodedVolume(),
                                W, H, D, profiler);
            break;

        case CompressionMode::M3_VBC3D_SW:
            m_vbc3dEncoder.Encode(cmd, resources.SourceVolume(), resources.VBC3DBuffer(),
                                  W, H, D, codecParams.vbc3dAlphaWeight, codecParams.vbc3dLeastSquaresRefine, profiler);
            m_vbc3dDecoder.Decode(cmd, resources.VBC3DBuffer(), resources.DecodedVolume(),
                                  W, H, D, profiler);
            break;

        case CompressionMode::M4_VBC3D_Direct:
        case CompressionMode::M5_VBC3D_DirectOpt:
            // M4 & M5 use the EXACT same compressed VBC3DBuffer (Spec 3.4)!
            m_vbc3dEncoder.Encode(cmd, resources.SourceVolume(), resources.VBC3DBuffer(),
                                  W, H, D, codecParams.vbc3dAlphaWeight, codecParams.vbc3dLeastSquaresRefine, profiler);
            break;

        case CompressionMode::M6_VBC3D_2Bit:
            m_lowBitCodec.Encode(cmd, resources.SourceVolume(), resources.ExtendedBlockBuffer(),
                                 W, H, D, 2u, codecParams.vbc3dAlphaWeight, profiler);
            if (swDecode) {
                m_lowBitCodec.Decode(cmd, resources.ExtendedBlockBuffer(), resources.DecodedVolume(),
                                     W, H, D, 2u, profiler);
            }
            break;

        case CompressionMode::M7_VBC3D_1Bit:
            m_lowBitCodec.Encode(cmd, resources.SourceVolume(), resources.ExtendedBlockBuffer(),
                                 W, H, D, 1u, codecParams.vbc3dAlphaWeight, profiler);
            if (swDecode) {
                m_lowBitCodec.Decode(cmd, resources.ExtendedBlockBuffer(), resources.DecodedVolume(),
                                     W, H, D, 1u, profiler);
            }
            break;

        case CompressionMode::M8_ControlGrid_4_2:
            if (codecParams.encoderOpt.variant != EncoderVariant::E0_Current &&
                resources.OptDiagBuffer().IsValid()) {
                m_cgCodec.EncodeOpt(cmd, resources.SourceVolume(), resources.ExtendedBlockBuffer(),
                                    &resources.PrevExtendedBlockBuffer(), &resources.OptDiagBuffer(),
                                    W, H, D, 4u, 2u, 16u, codecParams.vbc3dAlphaWeight,
                                    codecParams.encoderOpt, nullptr, profiler);
            } else {
                m_cgCodec.Encode(cmd, resources.SourceVolume(), resources.ExtendedBlockBuffer(),
                                 W, H, D, 4u, 2u, 16u, codecParams.cgFitting, codecParams.vbc3dAlphaWeight, profiler);
            }
            if (swDecode) {
                m_cgCodec.Decode(cmd, resources.ExtendedBlockBuffer(), resources.DecodedVolume(),
                                 W, H, D, 4u, 2u, 16u, profiler);
            }
            break;

        case CompressionMode::M9_ControlGrid_8_4:
            if (codecParams.encoderOpt.variant != EncoderVariant::E0_Current &&
                resources.OptDiagBuffer().IsValid()) {
                m_cgCodec.EncodeOpt(cmd, resources.SourceVolume(), resources.ExtendedBlockBuffer(),
                                    &resources.PrevExtendedBlockBuffer(), &resources.OptDiagBuffer(),
                                    W, H, D, 8u, 4u, 72u, codecParams.vbc3dAlphaWeight,
                                    codecParams.encoderOpt, nullptr, profiler);
            } else {
                m_cgCodec.Encode(cmd, resources.SourceVolume(), resources.ExtendedBlockBuffer(),
                                 W, H, D, 8u, 4u, 72u, codecParams.cgFitting, codecParams.vbc3dAlphaWeight, profiler);
            }
            if (swDecode) {
                m_cgCodec.Decode(cmd, resources.ExtendedBlockBuffer(), resources.DecodedVolume(),
                                 W, H, D, 8u, 4u, 72u, profiler);
            }
            break;

        case CompressionMode::M10_ControlGrid_8_3:
        {
            const uint32_t stride = (codecParams.m10Packing == M10PackingMode::Tight35Byte) ? 35u : 36u;
            if (codecParams.encoderOpt.variant != EncoderVariant::E0_Current &&
                resources.OptDiagBuffer().IsValid()) {
                m_cgCodec.EncodeOpt(cmd, resources.SourceVolume(), resources.ExtendedBlockBuffer(),
                                    &resources.PrevExtendedBlockBuffer(), &resources.OptDiagBuffer(),
                                    W, H, D, 8u, 3u, stride, codecParams.vbc3dAlphaWeight,
                                    codecParams.encoderOpt, nullptr, profiler);
            } else {
                m_cgCodec.Encode(cmd, resources.SourceVolume(), resources.ExtendedBlockBuffer(),
                                 W, H, D, 8u, 3u, stride, codecParams.cgFitting, codecParams.vbc3dAlphaWeight, profiler);
            }
            if (swDecode) {
                m_cgCodec.Decode(cmd, resources.ExtendedBlockBuffer(), resources.DecodedVolume(),
                                 W, H, D, 8u, 3u, stride, profiler);
            }
            break;
        }

        case CompressionMode::M11_ControlGrid_8_2:
            if (codecParams.encoderOpt.variant != EncoderVariant::E0_Current &&
                resources.OptDiagBuffer().IsValid()) {
                m_cgCodec.EncodeOpt(cmd, resources.SourceVolume(), resources.ExtendedBlockBuffer(),
                                    &resources.PrevExtendedBlockBuffer(), &resources.OptDiagBuffer(),
                                    W, H, D, 8u, 2u, 16u, codecParams.vbc3dAlphaWeight,
                                    codecParams.encoderOpt, nullptr, profiler);
            } else {
                m_cgCodec.Encode(cmd, resources.SourceVolume(), resources.ExtendedBlockBuffer(),
                                 W, H, D, 8u, 2u, 16u, codecParams.cgFitting, codecParams.vbc3dAlphaWeight, profiler);
            }
            if (swDecode) {
                m_cgCodec.Decode(cmd, resources.ExtendedBlockBuffer(), resources.DecodedVolume(),
                                 W, H, D, 8u, 2u, 16u, profiler);
            }
            break;

        case CompressionMode::M12_AdaptiveVBC3D:
            m_adaptiveCodec.Encode(cmd, resources, codecParams, frameSlot, profiler);
            if (swDecode) {
                m_adaptiveCodec.Decode(cmd, resources, profiler);
            }
            break;

        default:
            break;
    }
}

SampleBinding CompressionManager::GetCompressedSampleBinding(
    ResourceManager& resources,
    const CodecParams& codecParams) const
{
    const auto& cfg = resources.GetConfig();
    SampleBinding b{};
    b.uvScaleX = 1.0f;
    b.uvScaleY = 1.0f;
    b.blockSize = 4;
    b.blockStrideBytes = 32;

    const bool isDirect = IsModeDirectDecode(codecParams.mode, codecParams.decodeMethod);

    if (!isDirect && codecParams.mode != CompressionMode::M0_Baseline) {
        b.resource = &resources.DecodedVolume();
        b.kind = VolumeSampleKind::Texture3D;
        return b;
    }

    switch (codecParams.mode) {
        case CompressionMode::M0_Baseline:
            b.resource = &resources.SourceVolume();
            b.kind = VolumeSampleKind::Texture3D;
            break;

        case CompressionMode::M1_BC7_HW:
        {
            b.resource = &resources.BC7Volume();
            b.kind = (resources.GetActiveBC7Backend() == BC7HardwareBackend::Texture2DArray)
                ? VolumeSampleKind::Texture2DArray : VolumeSampleKind::Texture3D;
            const float paddedW = static_cast<float>(CeilDiv(cfg.width, 4) * 4);
            const float paddedH = static_cast<float>(CeilDiv(cfg.height, 4) * 4);
            b.uvScaleX = static_cast<float>(cfg.width) / paddedW;
            b.uvScaleY = static_cast<float>(cfg.height) / paddedH;
            break;
        }

        case CompressionMode::M4_VBC3D_Direct:
            b.resource = &resources.VBC3DBuffer();
            b.kind = VolumeSampleKind::VBC3DDirectOriginal;
            b.blockSize = 4; b.blockStrideBytes = 32;
            break;

        case CompressionMode::M5_VBC3D_DirectOpt:
            b.resource = &resources.VBC3DBuffer();
            b.kind = VolumeSampleKind::VBC3DDirectOpt;
            b.blockSize = 4; b.blockStrideBytes = 32;
            break;

        case CompressionMode::M6_VBC3D_2Bit:
            b.resource = &resources.ExtendedBlockBuffer();
            b.kind = VolumeSampleKind::VBC3D2BitDirect;
            b.blockSize = 4; b.blockStrideBytes = 24;
            break;

        case CompressionMode::M7_VBC3D_1Bit:
            b.resource = &resources.ExtendedBlockBuffer();
            b.kind = VolumeSampleKind::VBC3D1BitDirect;
            b.blockSize = 4; b.blockStrideBytes = 16;
            break;

        case CompressionMode::M8_ControlGrid_4_2:
            b.resource = &resources.ExtendedBlockBuffer();
            b.kind = VolumeSampleKind::CG_4_2_Direct;
            b.blockSize = 4; b.blockStrideBytes = 16;
            break;

        case CompressionMode::M9_ControlGrid_8_4:
            b.resource = &resources.ExtendedBlockBuffer();
            b.kind = VolumeSampleKind::CG_8_4_Direct;
            b.blockSize = 8; b.blockStrideBytes = 72;
            break;

        case CompressionMode::M10_ControlGrid_8_3:
            b.resource = &resources.ExtendedBlockBuffer();
            b.kind = VolumeSampleKind::CG_8_3_Direct;
            b.blockSize = 8;
            b.blockStrideBytes = (codecParams.m10Packing == M10PackingMode::Tight35Byte) ? 35u : 36u;
            break;

        case CompressionMode::M11_ControlGrid_8_2:
            b.resource = &resources.ExtendedBlockBuffer();
            b.kind = VolumeSampleKind::CG_8_2_Direct;
            b.blockSize = 8; b.blockStrideBytes = 16;
            break;

        case CompressionMode::M12_AdaptiveVBC3D:
            b.resource = &resources.AdaptivePayload();
            b.secondaryMetadata = &resources.AdaptiveMetadata();
            b.kind = VolumeSampleKind::AdaptiveDirect;
            b.blockSize = 8; b.blockStrideBytes = 0;
            break;

        default:
            b.resource = &resources.SourceVolume();
            b.kind = VolumeSampleKind::Texture3D;
            break;
    }
    return b;
}

SampleBinding CompressionManager::GetCompressedSampleBinding(
    ResourceManager& resources,
    CompressionMode mode) const
{
    CodecParams cp{};
    cp.mode = mode;
    cp.decodeMethod = resources.GetConfig().decodeMethod;
    cp.m10Packing = resources.GetConfig().m10Packing;
    return GetCompressedSampleBinding(resources, cp);
}

} // namespace rvc
