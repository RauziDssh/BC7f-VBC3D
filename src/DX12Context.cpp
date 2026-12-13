#include "DX12Context.h"
#include <fstream>
#include <sstream>

namespace rvc {

namespace {

std::string WideToUtf8(const std::wstring& w) {
    if (w.empty()) return {};
    int len = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    std::string out(static_cast<size_t>(len), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()), out.data(), len, nullptr, nullptr);
    return out;
}

std::filesystem::path GetExecutableDir() {
    wchar_t buf[MAX_PATH]{};
    DWORD n = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    if (n == 0) return std::filesystem::current_path();
    return std::filesystem::path(buf).parent_path();
}

} // namespace

bool DX12Context::Initialize(HWND hwnd, uint32_t width, uint32_t height, bool enableDebugLayer) {
    m_hwnd = hwnd;
    m_headless = (hwnd == nullptr);
    m_swapChainWidth = std::max(width, 1u);
    m_swapChainHeight = std::max(height, 1u);

    UINT dxgiFlags = 0;
    if (enableDebugLayer) {
        ComPtr<ID3D12Debug> debugController;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debugController)))) {
            debugController->EnableDebugLayer();
            m_debugLayerEnabled = true;
            dxgiFlags |= DXGI_CREATE_FACTORY_DEBUG;
        }
    }

    ThrowIfFailed(CreateDXGIFactory2(dxgiFlags, IID_PPV_ARGS(&m_factory)), "CreateDXGIFactory2");

    // Pick high-performance hardware adapter first, fallback to WARP if needed
    ComPtr<IDXGIAdapter1> chosenAdapter;
    for (UINT i = 0; ; ++i) {
        ComPtr<IDXGIAdapter1> cand;
        if (FAILED(m_factory->EnumAdapterByGpuPreference(
                i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&cand)))) {
            break;
        }
        DXGI_ADAPTER_DESC1 desc{};
        cand->GetDesc1(&desc);
        if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
        if (SUCCEEDED(D3D12CreateDevice(cand.Get(), D3D_FEATURE_LEVEL_12_0, __uuidof(ID3D12Device), nullptr))) {
            chosenAdapter = cand;
            break;
        }
    }

    if (!chosenAdapter) {
        ThrowIfFailed(m_factory->EnumWarpAdapter(IID_PPV_ARGS(&chosenAdapter)), "EnumWarpAdapter");
    }

    ThrowIfFailed(chosenAdapter.As(&m_adapter), "IDXGIAdapter3");
    ThrowIfFailed(
        D3D12CreateDevice(chosenAdapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&m_device)),
        "D3D12CreateDevice");

    // Configure InfoQueue if debug layer is enabled
    if (m_debugLayerEnabled && SUCCEEDED(m_device.As(&m_infoQueue))) {
        m_infoQueue->SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_CORRUPTION, FALSE);
        m_infoQueue->SetBreakOnSeverity(D3D12_MESSAGE_SEVERITY_ERROR, FALSE);
        D3D12_MESSAGE_ID denyIds[] = {
            D3D12_MESSAGE_ID_CLEARRENDERTARGETVIEW_MISMATCHINGCLEARVALUE
        };
        D3D12_INFO_QUEUE_FILTER filter{};
        filter.DenyList.NumIDs = _countof(denyIds);
        filter.DenyList.pIDList = denyIds;
        m_infoQueue->AddStorageFilterEntries(&filter);
    }

    // Collect environment info
    DXGI_ADAPTER_DESC1 adesc{};
    m_adapter->GetDesc1(&adesc);
    m_envInfo.gpuName = WideToUtf8(adesc.Description);
    m_envInfo.dedicatedVideoMemoryBytes = adesc.DedicatedVideoMemory;
    m_envInfo.debugLayerEnabled = m_debugLayerEnabled;

    LARGE_INTEGER umdVer{};
    if (SUCCEEDED(m_adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &umdVer))) {
        std::ostringstream oss;
        oss << HIWORD(umdVer.HighPart) << "."
            << LOWORD(umdVer.HighPart) << "."
            << HIWORD(umdVer.LowPart) << "."
            << LOWORD(umdVer.LowPart);
        m_envInfo.driverVersion = oss.str();
    } else {
        m_envInfo.driverVersion = "Unknown";
    }

    // Direct Command Queue (single queue per spec)
    D3D12_COMMAND_QUEUE_DESC qDesc{};
    qDesc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    qDesc.Flags = D3D12_COMMAND_QUEUE_FLAG_NONE;
    ThrowIfFailed(m_device->CreateCommandQueue(&qDesc, IID_PPV_ARGS(&m_commandQueue)), "CreateCommandQueue");

    // Descriptor heaps
    D3D12_DESCRIPTOR_HEAP_DESC rtvDesc{};
    rtvDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
    rtvDesc.NumDescriptors = kRtvHeapSize;
    ThrowIfFailed(m_device->CreateDescriptorHeap(&rtvDesc, IID_PPV_ARGS(&m_rtvHeap)), "Create RTV Heap");
    m_rtvDescriptorSize = m_device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);

    D3D12_DESCRIPTOR_HEAP_DESC srvDesc{};
    srvDesc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    srvDesc.NumDescriptors = kSrvUavHeapSize;
    srvDesc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    ThrowIfFailed(m_device->CreateDescriptorHeap(&srvDesc, IID_PPV_ARGS(&m_srvUavHeap)), "Create SRV/UAV Heap");
    m_srvUavDescriptorSize = m_device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    m_freeSrvUavIndices.clear();
    m_freeSrvUavIndices.reserve(kSrvUavHeapSize);
    for (int i = static_cast<int>(kSrvUavHeapSize) - 1; i >= 0; --i) {
        m_freeSrvUavIndices.push_back(static_cast<uint32_t>(i));
    }

    // Command allocators + command list
    for (uint32_t i = 0; i < kFrameCount; ++i) {
        ThrowIfFailed(
            m_device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&m_commandAllocators[i])),
            "CreateCommandAllocator");
    }
    ThrowIfFailed(
        m_device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&m_singleTimeAllocator)),
        "CreateSingleTimeAllocator");
    ThrowIfFailed(
        m_device->CreateCommandList(
            0, D3D12_COMMAND_LIST_TYPE_DIRECT, m_commandAllocators[0].Get(), nullptr, IID_PPV_ARGS(&m_commandList)),
        "CreateCommandList");
    ThrowIfFailed(m_commandList->Close(), "Close initial CommandList");

    // Fence
    ThrowIfFailed(m_device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&m_fence)), "CreateFence");
    m_fenceEvent = CreateEvent(nullptr, FALSE, FALSE, nullptr);
    if (!m_fenceEvent) {
        throw std::runtime_error("Failed to create fence event");
    }

    // SwapChain (if windowed)
    if (!m_headless) {
        DXGI_SWAP_CHAIN_DESC1 scDesc{};
        scDesc.Width = m_swapChainWidth;
        scDesc.Height = m_swapChainHeight;
        scDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        scDesc.SampleDesc.Count = 1;
        scDesc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        scDesc.BufferCount = kFrameCount;
        scDesc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
        scDesc.Flags = DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING;

        ComPtr<IDXGISwapChain1> sc1;
        HRESULT hr = m_factory->CreateSwapChainForHwnd(
            m_commandQueue.Get(), m_hwnd, &scDesc, nullptr, nullptr, &sc1);
        if (FAILED(hr)) {
            // Retry without tearing flag if unsupported
            scDesc.Flags = 0;
            ThrowIfFailed(
                m_factory->CreateSwapChainForHwnd(
                    m_commandQueue.Get(), m_hwnd, &scDesc, nullptr, nullptr, &sc1),
                "CreateSwapChainForHwnd");
        }
        m_factory->MakeWindowAssociation(m_hwnd, DXGI_MWA_NO_ALT_ENTER);
        ThrowIfFailed(sc1.As(&m_swapChain), "IDXGISwapChain3");
        m_backBufferIndex = m_swapChain->GetCurrentBackBufferIndex();
        CreateSwapChainRenderTargets();
    }

    // Default shader search dir: exeDir/shaders
    m_shaderDir = GetExecutableDir() / "shaders";

    // Probe BC7 Texture3D vs Texture2DArray support (Spec 5.2)
    ProbeBC7HardwareSupport();
    return true;
}

void DX12Context::ProbeBC7HardwareSupport() {
    D3D12_FEATURE_DATA_FORMAT_SUPPORT fmtSupport{};
    fmtSupport.Format = DXGI_FORMAT_BC7_UNORM;
    HRESULT hrFmt = m_device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &fmtSupport, sizeof(fmtSupport));

    bool tex3dFlag = SUCCEEDED(hrFmt) && (fmtSupport.Support1 & D3D12_FORMAT_SUPPORT1_TEXTURE3D) != 0 &&
                     (fmtSupport.Support1 & D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE) != 0;
    bool tex2dFlag = SUCCEEDED(hrFmt) && (fmtSupport.Support1 & D3D12_FORMAT_SUPPORT1_TEXTURE2D) != 0 &&
                     (fmtSupport.Support1 & D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE) != 0;

    D3D12_HEAP_PROPERTIES heapProps{};
    heapProps.Type = D3D12_HEAP_TYPE_DEFAULT;

    // 1) Probe actual Texture3D BC7_UNORM creation
    if (tex3dFlag) {
        D3D12_RESOURCE_DESC d3{};
        d3.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        d3.Width = 4;
        d3.Height = 4;
        d3.DepthOrArraySize = 4;
        d3.MipLevels = 1;
        d3.Format = DXGI_FORMAT_BC7_UNORM;
        d3.SampleDesc.Count = 1;
        d3.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;

        ComPtr<ID3D12Resource> probeTex3D;
        if (SUCCEEDED(m_device->CreateCommittedResource(
                &heapProps, D3D12_HEAP_FLAG_NONE, &d3,
                D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&probeTex3D)))) {
            m_envInfo.bc7HwBackend = BC7HardwareBackend::Texture3D;
            m_envInfo.bc7HwReason = "BC7_UNORM Texture3D supported (hardware trilinear filtering)";
            return;
        }
    }

    // 2) Fallback: probe Texture2DArray BC7_UNORM creation
    if (tex2dFlag) {
        D3D12_RESOURCE_DESC d2{};
        d2.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        d2.Width = 4;
        d2.Height = 4;
        d2.DepthOrArraySize = 4;
        d2.MipLevels = 1;
        d2.Format = DXGI_FORMAT_BC7_UNORM;
        d2.SampleDesc.Count = 1;
        d2.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;

        ComPtr<ID3D12Resource> probeTex2DArr;
        if (SUCCEEDED(m_device->CreateCommittedResource(
                &heapProps, D3D12_HEAP_FLAG_NONE, &d2,
                D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&probeTex2DArr)))) {
            m_envInfo.bc7HwBackend = BC7HardwareBackend::Texture2DArray;
            m_envInfo.bc7HwReason = "BC7_UNORM Texture3D unavailable; using Texture2DArray + manual Z lerp";
            return;
        }
    }

    m_envInfo.bc7HwBackend = BC7HardwareBackend::None;
    m_envInfo.bc7HwReason = "BC7_UNORM Texture3D and Texture2DArray both unavailable on this adapter";
}

void DX12Context::Shutdown() {
    WaitForGpu();
    ReleaseSwapChainRenderTargets();
    if (m_fenceEvent) {
        CloseHandle(m_fenceEvent);
        m_fenceEvent = nullptr;
    }
    m_fence.Reset();
    m_commandList.Reset();
    m_singleTimeAllocator.Reset();
    for (auto& a : m_commandAllocators) a.Reset();
    m_srvUavHeap.Reset();
    m_rtvHeap.Reset();
    m_swapChain.Reset();
    m_commandQueue.Reset();
    m_infoQueue.Reset();
    m_device.Reset();
    m_adapter.Reset();
    m_factory.Reset();
}

void DX12Context::CreateSwapChainRenderTargets() {
    for (uint32_t i = 0; i < kFrameCount; ++i) {
        ThrowIfFailed(m_swapChain->GetBuffer(i, IID_PPV_ARGS(&m_backBuffers[i])), "GetBuffer");
        m_device->CreateRenderTargetView(m_backBuffers[i].Get(), nullptr, GetRtvHandle(i));
    }
}

void DX12Context::ReleaseSwapChainRenderTargets() {
    for (uint32_t i = 0; i < kFrameCount; ++i) {
        m_backBuffers[i].Reset();
    }
}

void DX12Context::ResizeSwapChain(uint32_t width, uint32_t height) {
    if (m_headless || !m_swapChain) return;
    if (width == 0 || height == 0) return;
    if (width == m_swapChainWidth && height == m_swapChainHeight) return;

    WaitForGpu();
    ReleaseSwapChainRenderTargets();

    DXGI_SWAP_CHAIN_DESC desc{};
    m_swapChain->GetDesc(&desc);
    ThrowIfFailed(
        m_swapChain->ResizeBuffers(kFrameCount, width, height, desc.BufferDesc.Format, desc.Flags),
        "ResizeBuffers");

    m_swapChainWidth = width;
    m_swapChainHeight = height;
    m_backBufferIndex = m_swapChain->GetCurrentBackBufferIndex();
    CreateSwapChainRenderTargets();
}

void DX12Context::BeginFrame() {
    if (!m_headless && m_swapChain) {
        m_backBufferIndex = m_swapChain->GetCurrentBackBufferIndex();
    } else {
        m_backBufferIndex = (m_backBufferIndex + 1) % kFrameCount;
    }

    // Wait only if this frame slot is still in flight on GPU
    const uint64_t slotFence = m_frameFenceValues[m_backBufferIndex];
    if (slotFence != 0 && m_fence->GetCompletedValue() < slotFence) {
        WaitForFenceValue(slotFence);
    }

    ThrowIfFailed(m_commandAllocators[m_backBufferIndex]->Reset(), "CommandAllocator::Reset");
    ThrowIfFailed(
        m_commandList->Reset(m_commandAllocators[m_backBufferIndex].Get(), nullptr),
        "CommandList::Reset");

    ID3D12DescriptorHeap* heaps[] = { m_srvUavHeap.Get() };
    m_commandList->SetDescriptorHeaps(1, heaps);
}

uint64_t DX12Context::EndFrameAndPresent(bool vsync) {
    ThrowIfFailed(m_commandList->Close(), "CommandList::Close");
    ID3D12CommandList* lists[] = { m_commandList.Get() };
    m_commandQueue->ExecuteCommandLists(1, lists);

    if (!m_headless && m_swapChain) {
        UINT syncInterval = vsync ? 1 : 0;
        UINT flags = 0;
        if (!vsync) {
            DXGI_SWAP_CHAIN_DESC desc{};
            m_swapChain->GetDesc(&desc);
            if (desc.Flags & DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING) {
                flags = DXGI_PRESENT_ALLOW_TEARING;
            }
        }
        ThrowIfFailed(m_swapChain->Present(syncInterval, flags), "SwapChain::Present");
    }

    const uint64_t fenceVal = m_nextFenceValue++;
    ThrowIfFailed(m_commandQueue->Signal(m_fence.Get(), fenceVal), "CommandQueue::Signal");
    m_frameFenceValues[m_backBufferIndex] = fenceVal;
    return fenceVal;
}

ID3D12GraphicsCommandList* DX12Context::BeginSingleTimeCommands() {
    WaitForGpu();
    ThrowIfFailed(m_singleTimeAllocator->Reset(), "SingleTimeAllocator::Reset");
    ThrowIfFailed(m_commandList->Reset(m_singleTimeAllocator.Get(), nullptr), "SingleTime CommandList::Reset");
    ID3D12DescriptorHeap* heaps[] = { m_srvUavHeap.Get() };
    m_commandList->SetDescriptorHeaps(1, heaps);
    return m_commandList.Get();
}

uint64_t DX12Context::EndAndSubmitCommands(ID3D12GraphicsCommandList* cmd) {
    ThrowIfFailed(cmd->Close(), "CommandList::Close");
    ID3D12CommandList* lists[] = { cmd };
    m_commandQueue->ExecuteCommandLists(1, lists);
    const uint64_t fenceVal = m_nextFenceValue++;
    ThrowIfFailed(m_commandQueue->Signal(m_fence.Get(), fenceVal), "Signal");
    return fenceVal;
}

void DX12Context::WaitForFenceValue(uint64_t fenceValue) {
    if (!m_fence || fenceValue == 0) return;
    if (m_fence->GetCompletedValue() < fenceValue) {
        ThrowIfFailed(m_fence->SetEventOnCompletion(fenceValue, m_fenceEvent), "SetEventOnCompletion");
        WaitForSingleObject(m_fenceEvent, INFINITE);
    }
}

void DX12Context::WaitForGpu() {
    if (!m_commandQueue || !m_fence) return;
    const uint64_t fenceVal = m_nextFenceValue++;
    ThrowIfFailed(m_commandQueue->Signal(m_fence.Get(), fenceVal), "WaitForGpu Signal");
    WaitForFenceValue(fenceVal);
}

uint64_t DX12Context::GetCompletedFenceValue() const {
    return m_fence ? m_fence->GetCompletedValue() : 0;
}

DescriptorHandle DX12Context::AllocateSrvUav() {
    if (m_freeSrvUavIndices.empty()) {
        throw std::runtime_error("SRV/UAV descriptor heap exhausted");
    }
    uint32_t idx = m_freeSrvUavIndices.back();
    m_freeSrvUavIndices.pop_back();

    DescriptorHandle h{};
    h.index = idx;
    h.cpu = m_srvUavHeap->GetCPUDescriptorHandleForHeapStart();
    h.cpu.ptr += static_cast<SIZE_T>(idx) * m_srvUavDescriptorSize;
    h.gpu = m_srvUavHeap->GetGPUDescriptorHandleForHeapStart();
    h.gpu.ptr += static_cast<UINT64>(idx) * m_srvUavDescriptorSize;
    return h;
}

void DX12Context::FreeSrvUav(DescriptorHandle& handle) {
    if (!handle.IsValid()) return;
    m_freeSrvUavIndices.push_back(handle.index);
    handle = DescriptorHandle{};
}

D3D12_CPU_DESCRIPTOR_HANDLE DX12Context::GetRtvHandle(uint32_t index) const {
    D3D12_CPU_DESCRIPTOR_HANDLE h = m_rtvHeap->GetCPUDescriptorHandleForHeapStart();
    h.ptr += static_cast<SIZE_T>(index) * m_rtvDescriptorSize;
    return h;
}

ID3D12Resource* DX12Context::GetCurrentBackBuffer() const {
    return m_backBuffers[m_backBufferIndex].Get();
}

D3D12_CPU_DESCRIPTOR_HANDLE DX12Context::GetCurrentBackBufferRtv() const {
    return GetRtvHandle(m_backBufferIndex);
}

std::vector<uint8_t> DX12Context::LoadShaderBytecode(const std::string& csoFilename) const {
    std::vector<std::filesystem::path> candidates = {
        m_shaderDir / csoFilename,
        GetExecutableDir() / "shaders" / csoFilename,
        std::filesystem::current_path() / "shaders" / csoFilename
    };
#ifdef RVC_SHADER_DIR
    candidates.push_back(std::filesystem::path(RVC_SHADER_DIR) / csoFilename);
#endif

    for (const auto& p : candidates) {
        std::ifstream ifs(p, std::ios::binary | std::ios::ate);
        if (ifs.is_open()) {
            std::streamsize size = ifs.tellg();
            ifs.seekg(0, std::ios::beg);
            std::vector<uint8_t> bytes(static_cast<size_t>(size));
            if (ifs.read(reinterpret_cast<char*>(bytes.data()), size)) {
                return bytes;
            }
        }
    }

    throw std::runtime_error("Failed to load compiled shader: " + csoFilename);
}

ComPtr<ID3D12PipelineState> DX12Context::CreateComputePSO(
    ID3D12RootSignature* rootSig,
    const std::string& csoFilename) const
{
    auto bytecode = LoadShaderBytecode(csoFilename);
    D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
    desc.pRootSignature = rootSig;
    desc.CS.pShaderBytecode = bytecode.data();
    desc.CS.BytecodeLength = bytecode.size();
    ComPtr<ID3D12PipelineState> pso;
    ThrowIfFailed(m_device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pso)),
        ("CreateComputePSO: " + csoFilename).c_str());
    return pso;
}

ComPtr<ID3D12RootSignature> DX12Context::CreateRootSignature(const D3D12_ROOT_SIGNATURE_DESC& desc) const {
    ComPtr<ID3DBlob> sigBlob, errBlob;
    HRESULT hr = D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &sigBlob, &errBlob);
    if (FAILED(hr)) {
        std::string errMsg = errBlob ? std::string(static_cast<const char*>(errBlob->GetBufferPointer()), errBlob->GetBufferSize()) : "";
        throw std::runtime_error("D3D12SerializeRootSignature failed: " + errMsg);
    }
    ComPtr<ID3D12RootSignature> rootSig;
    ThrowIfFailed(
        m_device->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(), IID_PPV_ARGS(&rootSig)),
        "CreateRootSignature");
    return rootSig;
}

uint64_t DX12Context::GetDebugErrorCount() const {
    if (!m_infoQueue) return 0;
    uint64_t count = m_infoQueue->GetNumStoredMessages();
    uint64_t errs = 0;
    for (uint64_t i = 0; i < count; ++i) {
        SIZE_T len = 0;
        m_infoQueue->GetMessage(i, nullptr, &len);
        std::vector<uint8_t> buf(len);
        auto* msg = reinterpret_cast<D3D12_MESSAGE*>(buf.data());
        if (SUCCEEDED(m_infoQueue->GetMessage(i, msg, &len))) {
            if (msg->Severity == D3D12_MESSAGE_SEVERITY_ERROR ||
                msg->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION) {
                ++errs;
            }
        }
    }
    return errs;
}

std::vector<std::string> DX12Context::PopDebugMessages() {
    std::vector<std::string> out;
    if (!m_infoQueue) return out;
    uint64_t count = m_infoQueue->GetNumStoredMessages();
    for (uint64_t i = 0; i < count; ++i) {
        SIZE_T len = 0;
        m_infoQueue->GetMessage(i, nullptr, &len);
        std::vector<uint8_t> buf(len);
        auto* msg = reinterpret_cast<D3D12_MESSAGE*>(buf.data());
        if (SUCCEEDED(m_infoQueue->GetMessage(i, msg, &len))) {
            if (msg->Severity == D3D12_MESSAGE_SEVERITY_ERROR ||
                msg->Severity == D3D12_MESSAGE_SEVERITY_CORRUPTION ||
                msg->Severity == D3D12_MESSAGE_SEVERITY_WARNING) {
                out.emplace_back(msg->pDescription ? msg->pDescription : "");
            }
        }
    }
    m_infoQueue->ClearStoredMessages();
    return out;
}

} // namespace rvc
