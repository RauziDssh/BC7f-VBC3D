#pragma once

#include "Common.h"
#include "DX12Context.h"
#include "ResourceManager.h"
#include "GPUProfiler.h"

namespace rvc {

// Independent codec module for M6 (4^3 / 2-bit, 24B) & M7 (4^3 / 1-bit, 16B)
class VBC3DLowBitCodec {
public:
    void Initialize(DX12Context* ctx);
    void Shutdown();

    void Encode(
        ID3D12GraphicsCommandList* cmd,
        GpuResource& sourceVolume,
        GpuResource& outputBlocks,
        uint32_t width, uint32_t height, uint32_t depth,
        uint32_t indexBits, // 2 or 1
        float alphaWeight,
        GPUProfiler* profiler = nullptr,
        const TileDispatchInfo* tile = nullptr);

    void Decode(
        ID3D12GraphicsCommandList* cmd,
        GpuResource& inputBlocks,
        GpuResource& decodedVolume,
        uint32_t width, uint32_t height, uint32_t depth,
        uint32_t indexBits, // 2 or 1
        GPUProfiler* profiler = nullptr);

private:
    ComPtr<ID3D12RootSignature> m_rootSig;
    ComPtr<ID3D12PipelineState> m_encodePso;
    ComPtr<ID3D12PipelineState> m_decodePso;
};

} // namespace rvc
