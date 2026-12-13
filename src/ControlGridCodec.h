#pragma once

#include "Common.h"
#include "DX12Context.h"
#include "ResourceManager.h"
#include "GPUProfiler.h"

namespace rvc {

// Independent codec module for M8 (4^3/2^3), M9 (8^3/4^3), M10 (8^3/3^3), M11 (8^3/2^3)
class ControlGridCodec {
public:
    void Initialize(DX12Context* ctx);
    void Shutdown();

    void Encode(
        ID3D12GraphicsCommandList* cmd,
        GpuResource& sourceVolume,
        GpuResource& outputBlocks,
        uint32_t width, uint32_t height, uint32_t depth,
        uint32_t blockSize,
        uint32_t gridSize,
        uint32_t blockStrideBytes,
        ControlGridFittingMethod fittingMethod,
        float alphaWeight,
        GPUProfiler* profiler = nullptr,
        const TileDispatchInfo* tile = nullptr);

    void Decode(
        ID3D12GraphicsCommandList* cmd,
        GpuResource& inputBlocks,
        GpuResource& decodedVolume,
        uint32_t width, uint32_t height, uint32_t depth,
        uint32_t blockSize,
        uint32_t gridSize,
        uint32_t blockStrideBytes,
        GPUProfiler* profiler = nullptr);

private:
    ComPtr<ID3D12RootSignature> m_rootSig;
    ComPtr<ID3D12PipelineState> m_encodePso;
    ComPtr<ID3D12PipelineState> m_decodePso;
};

} // namespace rvc
