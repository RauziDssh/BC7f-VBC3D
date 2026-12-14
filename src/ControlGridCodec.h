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

    // E0: Original analytical encoder (preserved completely untouched)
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

    // E1-E6, E8 (Temporal), E10 (Fused Generate+Encode) optimized encoders
    void EncodeOpt(
        ID3D12GraphicsCommandList* cmd,
        GpuResource& sourceVolume,
        GpuResource& outputBlocks,
        GpuResource* prevOutputBlocks,
        GpuResource* optStatsOrDiag,
        uint32_t width, uint32_t height, uint32_t depth,
        uint32_t blockSize,
        uint32_t gridSize,
        uint32_t blockStrideBytes,
        float alphaWeight,
        const EncoderOptConfig& optCfg,
        const VolumeParams* genParams = nullptr,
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
    ID3D12PipelineState* SelectOptPso(
        uint32_t blockSize,
        uint32_t gridSize,
        const EncoderOptConfig& optCfg,
        uint32_t& outFlags,
        bool& outIs1Tpb) const;

    ComPtr<ID3D12RootSignature> m_rootSig;
    ComPtr<ID3D12PipelineState> m_encodePso;
    ComPtr<ID3D12PipelineState> m_decodePso;

    // Optimized encoder root signature & specialized PSOs
    ComPtr<ID3D12RootSignature> m_optRootSig;

    // General A/B PSOs (OPT_FAST_ONLY=0)
    ComPtr<ID3D12PipelineState> m_optGen_4_2_64;
    ComPtr<ID3D12PipelineState> m_optGen_8_2_64;
    ComPtr<ID3D12PipelineState> m_optGen_8_3_64;
    ComPtr<ID3D12PipelineState> m_optGen_8_4_64;

    // Fast Wave-only specialized PSOs (OPT_FAST_ONLY=1)
    ComPtr<ID3D12PipelineState> m_optFast_4_2_1tpb;
    ComPtr<ID3D12PipelineState> m_optFast_4_2_1tpb_fp16;
    ComPtr<ID3D12PipelineState> m_optFast_4_2_32;
    ComPtr<ID3D12PipelineState> m_optFast_4_2_64;

    ComPtr<ID3D12PipelineState> m_optFast_8_2_1tpb;
    ComPtr<ID3D12PipelineState> m_optFast_8_2_32;
    ComPtr<ID3D12PipelineState> m_optFast_8_2_64;
    ComPtr<ID3D12PipelineState> m_optFast_8_2_128;
    ComPtr<ID3D12PipelineState> m_optFast_8_2_256;
    ComPtr<ID3D12PipelineState> m_optFast_8_2_32_fp16;

    ComPtr<ID3D12PipelineState> m_optFast_8_3_32;
    ComPtr<ID3D12PipelineState> m_optFast_8_3_64;
    ComPtr<ID3D12PipelineState> m_optFast_8_3_128;
    ComPtr<ID3D12PipelineState> m_optFast_8_3_256;
    ComPtr<ID3D12PipelineState> m_optFast_8_3_32_fp16;

    ComPtr<ID3D12PipelineState> m_optFast_8_4_64;
    ComPtr<ID3D12PipelineState> m_optFast_8_4_128;
    ComPtr<ID3D12PipelineState> m_optFast_8_4_256;
    ComPtr<ID3D12PipelineState> m_optFast_8_4_64_fp16;

    // E10 Fused Generate + Encode PSOs
    ComPtr<ID3D12PipelineState> m_optFused_4_2_1tpb;
    ComPtr<ID3D12PipelineState> m_optFused_8_2_32;
    ComPtr<ID3D12PipelineState> m_optFused_8_3_32;
    ComPtr<ID3D12PipelineState> m_optFused_8_4_64;
};

} // namespace rvc
