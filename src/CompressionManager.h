#pragma once

#include "Common.h"
#include "DX12Context.h"
#include "ResourceManager.h"
#include "GPUProfiler.h"
#include "BC7Encoder.h"
#include "BC7Decoder.h"
#include "VBC3DEncoder.h"
#include "VBC3DDecoder.h"
#include "VBC3DLowBitCodec.h"
#include "ControlGridCodec.h"
#include "AdaptiveVBC3DCodec.h"

namespace rvc {

enum class VolumeSampleKind : uint32_t {
    Texture3D           = 0,
    Texture2DArray      = 1,
    VBC3DDirectOriginal = 2, // M4 (unchanged)
    VBC3DDirectOpt      = 3, // M5
    VBC3D2BitDirect     = 4, // M6 Direct
    VBC3D1BitDirect     = 5, // M7 Direct
    CG_4_2_Direct       = 6, // M8 Direct
    CG_8_4_Direct       = 7, // M9 Direct
    CG_8_3_Direct       = 8, // M10 Direct
    CG_8_2_Direct       = 9, // M11 Direct
    AdaptiveDirect      = 10,// M12 Direct
    Count
};

struct SampleBinding {
    GpuResource* resource = nullptr;
    GpuResource* secondaryMetadata = nullptr; // Used by M12 AdaptiveDirect (t6)
    VolumeSampleKind kind = VolumeSampleKind::Texture3D;
    float uvScaleX = 1.0f;
    float uvScaleY = 1.0f;
    uint32_t blockSize = 4;
    uint32_t blockStrideBytes = 32;
};

class CompressionManager {
public:
    void Initialize(DX12Context* ctx);
    void Shutdown();

    void Execute(
        ID3D12GraphicsCommandList* cmd,
        ResourceManager& resources,
        const CodecParams& codecParams,
        uint32_t frameSlot = 0,
        GPUProfiler* profiler = nullptr);

    SampleBinding GetCompressedSampleBinding(
        ResourceManager& resources,
        const CodecParams& codecParams) const;

    // Convenience overload preserving backward compatibility for tests
    SampleBinding GetCompressedSampleBinding(
        ResourceManager& resources,
        CompressionMode mode) const;

    BC7Encoder& GetBC7Encoder() { return m_bc7Encoder; }
    BC7Decoder& GetBC7Decoder() { return m_bc7Decoder; }
    VBC3DEncoder& GetVBC3DEncoder() { return m_vbc3dEncoder; }
    VBC3DDecoder& GetVBC3DDecoder() { return m_vbc3dDecoder; }
    VBC3DLowBitCodec& GetLowBitCodec() { return m_lowBitCodec; }
    ControlGridCodec& GetControlGridCodec() { return m_cgCodec; }
    AdaptiveVBC3DCodec& GetAdaptiveCodec() { return m_adaptiveCodec; }

private:
    BC7Encoder m_bc7Encoder;
    BC7Decoder m_bc7Decoder;
    VBC3DEncoder m_vbc3dEncoder;
    VBC3DDecoder m_vbc3dDecoder;
    VBC3DLowBitCodec m_lowBitCodec;
    ControlGridCodec m_cgCodec;
    AdaptiveVBC3DCodec m_adaptiveCodec;
};

} // namespace rvc
