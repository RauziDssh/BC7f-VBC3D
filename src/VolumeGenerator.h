#pragma once

#include "Common.h"
#include "DX12Context.h"
#include "ResourceManager.h"
#include "GPUProfiler.h"

namespace rvc {

class VolumeGenerator {
public:
    void Initialize(DX12Context* ctx);
    void Shutdown();

    void Generate(
        ID3D12GraphicsCommandList* cmd,
        GpuResource& sourceVolume,
        const VolumeParams& params,
        GPUProfiler* profiler = nullptr,
        const TileDispatchInfo* tile = nullptr);

private:
    ComPtr<ID3D12RootSignature> m_rootSig;
    ComPtr<ID3D12PipelineState> m_pso;
};

} // namespace rvc
