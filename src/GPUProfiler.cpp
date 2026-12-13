#include "GPUProfiler.h"

namespace rvc {

void GPUProfiler::Initialize(ID3D12Device* device, ID3D12CommandQueue* queue, MemoryTracker* memTracker) {
    ThrowIfFailed(queue->GetTimestampFrequency(&m_timestampFrequency), "GetTimestampFrequency");
    if (m_timestampFrequency == 0) m_timestampFrequency = 1;

    D3D12_QUERY_HEAP_DESC qhDesc{};
    qhDesc.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    qhDesc.Count = kRingSlots * kQueriesPerSlot;
    qhDesc.NodeMask = 0;
    ThrowIfFailed(device->CreateQueryHeap(&qhDesc, IID_PPV_ARGS(&m_queryHeap)), "CreateQueryHeap Timestamp");

    const uint64_t bufferBytes = static_cast<uint64_t>(qhDesc.Count) * sizeof(uint64_t);
    D3D12_HEAP_PROPERTIES heapProps{};
    heapProps.Type = D3D12_HEAP_TYPE_READBACK;

    D3D12_RESOURCE_DESC bufDesc{};
    bufDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    bufDesc.Width = bufferBytes;
    bufDesc.Height = 1;
    bufDesc.DepthOrArraySize = 1;
    bufDesc.MipLevels = 1;
    bufDesc.Format = DXGI_FORMAT_UNKNOWN;
    bufDesc.SampleDesc.Count = 1;
    bufDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

    ThrowIfFailed(
        device->CreateCommittedResource(
            &heapProps,
            D3D12_HEAP_FLAG_NONE,
            &bufDesc,
            D3D12_RESOURCE_STATE_COPY_DEST,
            nullptr,
            IID_PPV_ARGS(&m_readbackBuffer)),
        "CreateCommittedResource TimestampReadback");

    if (memTracker) {
        memTracker->TrackResource("TimestampReadbackBuffer", ResourceCategory::ProfilerAndOther, device, bufDesc);
    }

    ResetHistory();
}

void GPUProfiler::Shutdown(MemoryTracker* memTracker) {
    if (memTracker) {
        memTracker->UntrackResource("TimestampReadbackBuffer");
    }
    m_readbackBuffer.Reset();
    m_queryHeap.Reset();
    for (auto& s : m_slots) {
        s = FrameSlot{};
    }
}

uint32_t GPUProfiler::BeginFrame(ID3D12GraphicsCommandList* cmd, uint64_t frameNumber, CompressionMode mode, DecodeMethod decodeMethod) {
    m_activeSlot = m_nextSlot;
    m_nextSlot = (m_nextSlot + 1) % kRingSlots;

    FrameSlot& slot = m_slots[m_activeSlot];
    slot.frameNumber = frameNumber;
    slot.fenceValue = 0;
    slot.mode = mode;
    slot.decodeMethod = decodeMethod;
    slot.inFlight = false;
    slot.recorded.fill(false);

    BeginScope(cmd, ProfileScope::GPUFrame);
    return m_activeSlot;
}

void GPUProfiler::BeginScope(ID3D12GraphicsCommandList* cmd, ProfileScope scope) {
    const uint32_t s = static_cast<uint32_t>(scope);
    const uint32_t queryIndex = m_activeSlot * kQueriesPerSlot + s * 2;
    cmd->EndQuery(m_queryHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, queryIndex);
}

void GPUProfiler::EndScope(ID3D12GraphicsCommandList* cmd, ProfileScope scope) {
    const uint32_t s = static_cast<uint32_t>(scope);
    const uint32_t queryIndex = m_activeSlot * kQueriesPerSlot + s * 2 + 1;
    cmd->EndQuery(m_queryHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, queryIndex);
    m_slots[m_activeSlot].recorded[s] = true;
}

void GPUProfiler::EndFrame(ID3D12GraphicsCommandList* cmd) {
    EndScope(cmd, ProfileScope::GPUFrame);

    const FrameSlot& slot = m_slots[m_activeSlot];
    const uint32_t baseQuery = m_activeSlot * kQueriesPerSlot;
    for (uint32_t s = 0; s < kScopeCount; ++s) {
        if (!slot.recorded[s]) continue;
        const uint32_t startQuery = baseQuery + s * 2;
        const uint64_t destOffset = static_cast<uint64_t>(startQuery) * sizeof(uint64_t);
        cmd->ResolveQueryData(
            m_queryHeap.Get(),
            D3D12_QUERY_TYPE_TIMESTAMP,
            startQuery,
            2,
            m_readbackBuffer.Get(),
            destOffset);
    }
}

void GPUProfiler::MarkSubmitted(uint32_t slot, uint64_t fenceValue) {
    m_slots[slot].fenceValue = fenceValue;
    m_slots[slot].inFlight = true;
}

void GPUProfiler::CollectCompleted(uint64_t completedFenceValue) {
    if (!m_readbackBuffer) return;

    // Collect slots in chronological order of frameNumber
    std::vector<uint32_t> readySlots;
    for (uint32_t i = 0; i < kRingSlots; ++i) {
        if (m_slots[i].inFlight && m_slots[i].fenceValue <= completedFenceValue) {
            readySlots.push_back(i);
        }
    }
    if (readySlots.empty()) return;

    std::sort(readySlots.begin(), readySlots.end(), [&](uint32_t a, uint32_t b) {
        return m_slots[a].frameNumber < m_slots[b].frameNumber;
    });

    const uint64_t* mapped = nullptr;
    D3D12_RANGE readRange{ 0, static_cast<SIZE_T>(kRingSlots * kQueriesPerSlot * sizeof(uint64_t)) };
    if (FAILED(m_readbackBuffer->Map(0, &readRange, reinterpret_cast<void**>(const_cast<uint64_t**>(&mapped))))) {
        return;
    }

    const double invFreqMs = 1000.0 / static_cast<double>(m_timestampFrequency);

    for (uint32_t slotIdx : readySlots) {
        FrameSlot& slot = m_slots[slotIdx];
        ResolvedFrameTimings resolved{};
        resolved.frameNumber = slot.frameNumber;
        resolved.mode = slot.mode;

        const uint64_t* slotTimestamps = mapped + slotIdx * kQueriesPerSlot;

        for (uint32_t s = 0; s < kScopeCount; ++s) {
            if (!slot.recorded[s]) continue;
            // Enforce spec 9.1: Integrated Direct/HW Decode Time must be N/A (Integrated), never 0 ms
            if (static_cast<ProfileScope>(s) == ProfileScope::Decode && IsDecodeIntegrated(slot.mode, slot.decodeMethod)) {
                continue;
            }
            const uint64_t t0 = slotTimestamps[s * 2];
            const uint64_t t1 = slotTimestamps[s * 2 + 1];
            if (t1 >= t0) {
                const double ms = static_cast<double>(t1 - t0) * invFreqMs;
                resolved.scopeMs[s] = ms;
                auto& hist = m_history[s];
                hist.push_back(ms);
                while (hist.size() > kHistorySize) {
                    hist.pop_front();
                }
            }
        }

        double codecTotal = 0.0;
        auto addIfPresent = [&](ProfileScope ps) {
            auto v = resolved.scopeMs[static_cast<size_t>(ps)];
            if (v.has_value()) codecTotal += *v;
        };
        addIfPresent(ProfileScope::Encode);
        addIfPresent(ProfileScope::Packing);
        addIfPresent(ProfileScope::Copy);
        addIfPresent(ProfileScope::Decode);
        resolved.codecTotalMs = codecTotal;

        m_latestFrame = resolved;
        m_hasLatestFrame = true;
        slot.inFlight = false;
    }

    D3D12_RANGE writeRange{ 0, 0 };
    m_readbackBuffer->Unmap(0, &writeRange);
}

void GPUProfiler::ResetHistory() {
    for (auto& h : m_history) {
        h.clear();
    }
    m_latestFrame = ResolvedFrameTimings{};
    m_hasLatestFrame = false;
}

ScopeStats GPUProfiler::GetStats(ProfileScope scope) const {
    ScopeStats st{};
    const auto& hist = m_history[static_cast<size_t>(scope)];
    if (hist.empty()) return st;

    st.hasData = true;
    st.sampleCount = static_cast<uint32_t>(hist.size());
    st.currentMs = hist.back();

    double sum = 0.0;
    double mn = hist.front();
    double mx = hist.front();
    std::vector<double> sorted;
    sorted.reserve(hist.size());
    st.history.reserve(hist.size());

    for (double v : hist) {
        sum += v;
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        sorted.push_back(v);
        st.history.push_back(static_cast<float>(v));
    }
    std::sort(sorted.begin(), sorted.end());
    const size_t p95Idx = std::min(sorted.size() - 1, static_cast<size_t>(std::ceil(0.95 * sorted.size()) - 1));

    st.avgMs = sum / static_cast<double>(hist.size());
    st.minMs = mn;
    st.maxMs = mx;
    st.p95Ms = sorted[p95Idx];
    return st;
}

} // namespace rvc
