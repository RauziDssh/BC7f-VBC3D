#pragma once

#include "Common.h"
#include <filesystem>

namespace rvc {

struct DescriptorHandle {
    uint32_t index = UINT32_MAX;
    D3D12_CPU_DESCRIPTOR_HANDLE cpu{};
    D3D12_GPU_DESCRIPTOR_HANDLE gpu{};

    bool IsValid() const { return index != UINT32_MAX; }
};

class DX12Context {
public:
    static constexpr uint32_t kSrvUavHeapSize = 2048;
    static constexpr uint32_t kRtvHeapSize = 32;

    bool Initialize(HWND hwnd, uint32_t width, uint32_t height, bool enableDebugLayer = true);
    void Shutdown();

    void ResizeSwapChain(uint32_t width, uint32_t height);

    // Frame lifecycle
    void BeginFrame();
    uint64_t EndFrameAndPresent(bool vsync);

    // Headless command recording / execution (for tests, benchmarks, one-shot tasks)
    ID3D12GraphicsCommandList* BeginSingleTimeCommands();
    uint64_t EndAndSubmitCommands(ID3D12GraphicsCommandList* cmd);
    void WaitForFenceValue(uint64_t fenceValue);
    void WaitForGpu();
    uint64_t GetCompletedFenceValue() const;

    // Descriptor allocation
    DescriptorHandle AllocateSrvUav();
    void FreeSrvUav(DescriptorHandle& handle);
    D3D12_CPU_DESCRIPTOR_HANDLE GetRtvHandle(uint32_t index) const;

    // Shader loading & compute PSO helper
    std::vector<uint8_t> LoadShaderBytecode(const std::string& csoFilename) const;
    ComPtr<ID3D12PipelineState> CreateComputePSO(
        ID3D12RootSignature* rootSig,
        const std::string& csoFilename) const;
    ComPtr<ID3D12RootSignature> CreateRootSignature(const D3D12_ROOT_SIGNATURE_DESC& desc) const;

    // Debug layer error check (for tests and diagnostics)
    uint64_t GetDebugErrorCount() const;
    std::vector<std::string> PopDebugMessages();

    // Accessors
    ID3D12Device* GetDevice() const { return m_device.Get(); }
    IDXGIAdapter3* GetAdapter() const { return m_adapter.Get(); }
    ID3D12CommandQueue* GetCommandQueue() const { return m_commandQueue.Get(); }
    ID3D12GraphicsCommandList* GetCommandList() const { return m_commandList.Get(); }
    ID3D12DescriptorHeap* GetSrvUavHeap() const { return m_srvUavHeap.Get(); }
    uint32_t GetSrvUavDescriptorSize() const { return m_srvUavDescriptorSize; }

    ID3D12Resource* GetCurrentBackBuffer() const;
    D3D12_CPU_DESCRIPTOR_HANDLE GetCurrentBackBufferRtv() const;
    uint32_t GetCurrentBackBufferIndex() const { return m_backBufferIndex; }
    uint32_t GetSwapChainWidth() const { return m_swapChainWidth; }
    uint32_t GetSwapChainHeight() const { return m_swapChainHeight; }
    bool IsHeadless() const { return m_headless; }

    const EnvironmentInfo& GetEnvironmentInfo() const { return m_envInfo; }
    void SetShaderSearchDir(const std::filesystem::path& dir) { m_shaderDir = dir; }

private:
    void ProbeBC7HardwareSupport();
    void CreateSwapChainRenderTargets();
    void ReleaseSwapChainRenderTargets();

    bool m_headless = false;
    bool m_debugLayerEnabled = false;
    HWND m_hwnd = nullptr;
    uint32_t m_swapChainWidth = 0;
    uint32_t m_swapChainHeight = 0;
    uint32_t m_backBufferIndex = 0;

    ComPtr<IDXGIFactory6> m_factory;
    ComPtr<IDXGIAdapter3> m_adapter;
    ComPtr<ID3D12Device> m_device;
    ComPtr<ID3D12InfoQueue> m_infoQueue;
    ComPtr<ID3D12CommandQueue> m_commandQueue;
    ComPtr<IDXGISwapChain3> m_swapChain;

    ComPtr<ID3D12CommandAllocator> m_commandAllocators[kFrameCount];
    ComPtr<ID3D12CommandAllocator> m_singleTimeAllocator;
    ComPtr<ID3D12GraphicsCommandList> m_commandList;

    ComPtr<ID3D12Resource> m_backBuffers[kFrameCount];
    ComPtr<ID3D12DescriptorHeap> m_rtvHeap;
    ComPtr<ID3D12DescriptorHeap> m_srvUavHeap;
    uint32_t m_rtvDescriptorSize = 0;
    uint32_t m_srvUavDescriptorSize = 0;
    std::vector<uint32_t> m_freeSrvUavIndices;

    ComPtr<ID3D12Fence> m_fence;
    HANDLE m_fenceEvent = nullptr;
    uint64_t m_nextFenceValue = 1;
    uint64_t m_frameFenceValues[kFrameCount]{};

    EnvironmentInfo m_envInfo;
    std::filesystem::path m_shaderDir;
};

} // namespace rvc
