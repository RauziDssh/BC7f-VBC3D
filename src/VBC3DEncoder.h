#pragma once

#include "Common.h"
#include "DX12Context.h"
#include "ResourceManager.h"
#include "GPUProfiler.h"

namespace rvc {

class VBC3DEncoder {
public:
    void Initialize(DX12Context* ctx);
    void Shutdown();

    void Encode(
        ID3D12GraphicsCommandList* cmd,
        GpuResource& sourceVolume,
        GpuResource& outputVbc3dBuffer,
        uint32_t width, uint32_t height, uint32_t depth,
        float alphaWeight,
        bool enableLSRefine,
        GPUProfiler* profiler = nullptr);

private:
    ComPtr<ID3D12RootSignature> m_rootSig;
    ComPtr<ID3D12PipelineState> m_pso;
};

} // namespace rvc
