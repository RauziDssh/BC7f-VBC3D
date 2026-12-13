#pragma once

#include "Common.h"
#include "DX12Context.h"
#include "ResourceManager.h"
#include "GPUProfiler.h"

namespace rvc {

// Independent CPU reference BC7 decoder (all 8 modes) for validation tests (Spec 5.3 & 15).
// Decodes a 16-byte BC7 block into 16 RGBA8 pixels (row-major 4x4).
bool DecodeBC7BlockCPU(const uint8_t block[16], uint8_t outRGBA[16][4], uint32_t* outMode = nullptr);

class BC7Decoder {
public:
    void Initialize(DX12Context* ctx);
    void Shutdown();

    void Decode(
        ID3D12GraphicsCommandList* cmd,
        GpuResource& compressedBlocks,
        GpuResource& decodedVolume,
        uint32_t width, uint32_t height, uint32_t depth,
        GPUProfiler* profiler = nullptr);

private:
    ComPtr<ID3D12RootSignature> m_rootSig;
    ComPtr<ID3D12PipelineState> m_pso;
};

} // namespace rvc
