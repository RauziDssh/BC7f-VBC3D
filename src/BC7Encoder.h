#pragma once

#include "Common.h"
#include "DX12Context.h"
#include "ResourceManager.h"
#include "GPUProfiler.h"

namespace rvc {

class BC7Encoder {
public:
    void Initialize(DX12Context* ctx);
    void Shutdown();

    // Encodes SourceVolume (Texture3D RGBA8) slice-by-slice into tight BC7BlockBuffer (RWByteAddressBuffer).
    void Encode(
        ID3D12GraphicsCommandList* cmd,
        GpuResource& sourceVolume,
        GpuResource& outputBlockBuffer,
        uint32_t width, uint32_t height, uint32_t depth,
        bool usePartialRefinement,
        bool testPatterns = false,
        GPUProfiler* profiler = nullptr);

    // Packs (if RowPitch != tight) and copies BC7BlockBuffer -> BC7Volume (Texture3D or Texture2DArray).
    void CopyToHardwareTexture(
        ID3D12GraphicsCommandList* cmd,
        GpuResource& tightBlockBuffer,
        GpuResource& optionalCopyBuffer,
        GpuResource& bc7Texture,
        BC7HardwareBackend backend,
        const BC7CopyFootprintInfo& footprint,
        uint32_t width, uint32_t height, uint32_t depth,
        GPUProfiler* profiler = nullptr);

private:
    ComPtr<ID3D12RootSignature> m_encodeRootSig;
    ComPtr<ID3D12PipelineState> m_encodePso;
    ComPtr<ID3D12PipelineState> m_encodeFastPso;

    ComPtr<ID3D12RootSignature> m_packRootSig;
    ComPtr<ID3D12PipelineState> m_packPso;
};

} // namespace rvc
