#pragma once

#include "Common.h"
#include "DX12Context.h"
#include "ResourceManager.h"
#include "GPUProfiler.h"

namespace rvc {

class VBC3DDecoder {
public:
    void Initialize(DX12Context* ctx);
    void Shutdown();

    void Decode(
        ID3D12GraphicsCommandList* cmd,
        GpuResource& inputVbc3dBuffer,
        GpuResource& decodedVolume,
        uint32_t width, uint32_t height, uint32_t depth,
        GPUProfiler* profiler = nullptr);

private:
    ComPtr<ID3D12RootSignature> m_rootSig;
    ComPtr<ID3D12PipelineState> m_pso;
};

} // namespace rvc
