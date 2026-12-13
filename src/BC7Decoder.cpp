#include "BC7Decoder.h"
#include <bit>

namespace rvc {

namespace {

// DirectXTex BC7 tables (MIT License, Copyright Microsoft Corporation)
static constexpr uint32_t kPartition2[64] = {
    0xCCCC, 0x8888, 0xEEEE, 0xECC8, 0xC880, 0xFEEC, 0xFEC8, 0xEC80,
    0xC800, 0xFFEC, 0xFE80, 0xE800, 0xFFE8, 0xFF00, 0xFFF0, 0xF000,
    0xF710, 0x008E, 0x7100, 0x08CE, 0x008C, 0x7310, 0x3100, 0x8CCE,
    0x088C, 0x3110, 0x6666, 0x366C, 0x17E8, 0x0FF0, 0x718E, 0x399C,
    0xaaaa, 0xf0f0, 0x5a5a, 0x33cc, 0x3c3c, 0x55aa, 0x9696, 0xa55a,
    0x73ce, 0x13c8, 0x324c, 0x3bdc, 0x6996, 0xc33c, 0x9966, 0x0660,
    0x0272, 0x04e4, 0x4e40, 0x2720, 0xc936, 0x936c, 0x39c6, 0x639c,
    0x9336, 0x9cc6, 0x817e, 0xe718, 0xccf0, 0x0fcc, 0x7744, 0xee22,
};

static constexpr uint32_t kPartition3[64] = {
    0xaa685050, 0x6a5a5040, 0x5a5a4200, 0x5450a0a8, 0xa5a50000, 0xa0a05050, 0x5555a0a0, 0x5a5a5050,
    0xaa550000, 0xaa555500, 0xaaaa5500, 0x90909090, 0x94949494, 0xa4a4a4a4, 0xa9a59450, 0x2a0a4250,
    0xa5945040, 0x0a425054, 0xa5a5a500, 0x55a0a0a0, 0xa8a85454, 0x6a6a4040, 0xa4a45000, 0x1a1a0500,
    0x0050a4a4, 0xaaa59090, 0x14696914, 0x69691400, 0xa08585a0, 0xaa821414, 0x50a4a450, 0x6a5a0200,
    0xa9a58000, 0x5090a0a8, 0xa8a09050, 0x24242424, 0x00aa5500, 0x24924924, 0x24499224, 0x50a50a50,
    0x500aa550, 0xaaaa4444, 0x66660000, 0xa5a0a5a0, 0x50a050a0, 0x69286928, 0x44aaaa44, 0x66666600,
    0xaa444444, 0x54a854a8, 0x95809580, 0x96969600, 0xa85454a8, 0x80959580, 0xaa141414, 0x96960000,
    0xaaaa1414, 0xa05050a0, 0xa0a5a5a0, 0x96000000, 0x40804080, 0xa9a8a9a8, 0xaaaaaa44, 0x2a4a5254,
};

static constexpr uint32_t kAnchor[128][2] = {
    {15,0},{15,0},{15,0},{15,0},{15,0},{15,0},{15,0},{15,0},
    {15,0},{15,0},{15,0},{15,0},{15,0},{15,0},{15,0},{15,0},
    {15,0},{ 2,0},{ 8,0},{ 2,0},{ 2,0},{ 8,0},{ 8,0},{15,0},
    { 2,0},{ 8,0},{ 2,0},{ 2,0},{ 8,0},{ 8,0},{ 2,0},{ 2,0},
    {15,0},{15,0},{ 6,0},{ 8,0},{ 2,0},{ 8,0},{15,0},{15,0},
    { 2,0},{ 8,0},{ 2,0},{ 2,0},{ 2,0},{15,0},{15,0},{ 6,0},
    { 6,0},{ 2,0},{ 6,0},{ 8,0},{15,0},{15,0},{ 2,0},{ 2,0},
    {15,0},{15,0},{15,0},{15,0},{15,0},{ 2,0},{ 2,0},{15,0},

    { 3,15},{ 3, 8},{15, 8},{15, 3},{ 8,15},{ 3,15},{15, 3},{15, 8},
    { 8,15},{ 8,15},{ 6,15},{ 6,15},{ 6,15},{ 5,15},{ 3,15},{ 3, 8},
    { 3,15},{ 3, 8},{ 8,15},{15, 3},{ 3,15},{ 3, 8},{ 6,15},{10, 8},
    { 5, 3},{ 8,15},{ 8, 6},{ 6,10},{ 8,15},{ 5,15},{15,10},{15, 8},
    { 8,15},{15, 3},{ 3,15},{ 5,10},{ 6,10},{10, 8},{ 8, 9},{15,10},
    {15, 6},{ 3,15},{15, 8},{ 5,15},{15, 3},{15, 6},{15, 6},{15, 8},
    { 3,15},{15, 3},{ 5,15},{ 5,15},{ 5,15},{ 8,15},{ 5,15},{10,15},
    { 5,15},{10,15},{ 8,15},{13,15},{15, 3},{12,15},{ 3,15},{ 3, 8},
};

static constexpr uint32_t kNSub[8]    = { 3, 2, 3, 2, 1, 1, 1, 2 };
static constexpr uint32_t kPWidth[8]  = { 4, 6, 6, 6, 0, 0, 0, 6 };
static constexpr uint32_t kRgbBits[8] = { 4, 6, 5, 7, 5, 7, 7, 5 };
static constexpr uint32_t kABits[8]   = { 0, 0, 0, 0, 6, 8, 7, 5 };
static constexpr uint32_t kIBits[8]   = { 3, 3, 2, 2, 2, 2, 4, 2 };
static constexpr uint32_t kHasP[8]    = { 1, 1, 0, 1, 0, 0, 1, 1 };
static constexpr uint32_t kWeights[28] = {
    0, 21, 43, 64,
    0, 9, 18, 27, 37, 46, 55, 64,
    0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64
};

uint32_t SubsetAtCPU(uint32_t n, uint32_t p, uint32_t i) {
    if (n == 1) return 0;
    if (n == 2) return (kPartition2[p] >> i) & 1u;
    return (kPartition3[p] >> (2u * i)) & 3u;
}

uint32_t AnchorCPU(uint32_t n, uint32_t p, uint32_t s) {
    if (s == 0) return 0;
    return kAnchor[p + (n == 3 ? 64u : 0u)][s - 1];
}

uint32_t MixCPU(uint32_t a, uint32_t b, uint32_t v, uint32_t bits) {
    uint32_t w = kWeights[(1u << bits) - 4u + v];
    return ((64u - w) * a + w * b + 32u) >> 6;
}

struct BC7DecodeConstants {
    uint32_t volumeRes[3];
    uint32_t blocksX;
    uint32_t blocksY;
    uint32_t pad0[3];
};
static_assert(sizeof(BC7DecodeConstants) == 32);

} // namespace

bool DecodeBC7BlockCPU(const uint8_t block[16], uint8_t outRGBA[16][4], uint32_t* outMode) {
    uint32_t modeByte = block[0];
    if (modeByte == 0) {
        if (outMode) *outMode = 8;
        for (int i = 0; i < 16; ++i) {
            outRGBA[i][0] = outRGBA[i][1] = outRGBA[i][2] = outRGBA[i][3] = 0;
        }
        return false;
    }

    const uint32_t mode = static_cast<uint32_t>(std::countr_zero(modeByte));
    if (mode > 7) return false;
    if (outMode) *outMode = mode;

    uint32_t cursor = mode + 1u;
    auto get = [&](uint32_t n) -> uint32_t {
        uint32_t v = 0;
        for (uint32_t j = 0; j < n; ++j, ++cursor) {
            v |= ((static_cast<uint32_t>(block[cursor / 8u]) >> (cursor % 8u)) & 1u) << j;
        }
        return v;
    };

    const uint32_t sets = kNSub[mode];
    const uint32_t part = get(kPWidth[mode]);
    const bool dp = (mode == 4u || mode == 5u);
    const uint32_t rot = dp ? get(2) : 0u;
    const uint32_t sel = (mode == 4u) ? get(1) : 0u;

    uint32_t ep[6][4]{};
    for (uint32_t k = 0; k < 4; ++k) {
        uint32_t bits = (k == 3u) ? kABits[mode] : kRgbBits[mode];
        for (uint32_t j = 0; j < sets * 2u; ++j) {
            ep[j][k] = get(bits);
        }
    }

    uint32_t par = 0;
    for (uint32_t j = 0; j < sets * 2u; ++j) {
        if (kHasP[mode] && (mode != 1u || (j & 1u) == 0u)) {
            par = get(1);
        }
        for (uint32_t k = 0; k < 4; ++k) {
            uint32_t bits = (k == 3u) ? kABits[mode] : kRgbBits[mode];
            if (bits == 0u) {
                ep[j][k] = 255u;
            } else {
                uint32_t x = (ep[j][k] << kHasP[mode]) | par;
                bits += kHasP[mode];
                x <<= (8u - bits);
                ep[j][k] = x | (x >> bits);
            }
        }
    }

    uint32_t sub[16]{};
    uint32_t ix[16]{};
    uint32_t aux[16]{};
    for (uint32_t i = 0; i < 16; ++i) {
        sub[i] = SubsetAtCPU(sets, part, i);
        ix[i] = get(kIBits[mode] - (AnchorCPU(sets, part, sub[i]) == i ? 1u : 0u));
    }
    if (dp) {
        for (uint32_t i = 0; i < 16; ++i) {
            aux[i] = get((mode == 4u ? 3u : 2u) - (i == 0u ? 1u : 0u));
        }
    }
    if (cursor != 128u) return false;

    for (uint32_t i = 0; i < 16; ++i) {
        uint32_t c[4]{};
        const uint32_t s = sub[i] * 2u;
        for (uint32_t k = 0; k < 4; ++k) {
            const bool second = dp && ((k == 3u) != (sel != 0u));
            c[k] = MixCPU(ep[s][k], ep[s + 1u][k], second ? aux[i] : ix[i],
                          second ? (mode == 4u ? 3u : 2u) : kIBits[mode]);
        }
        if (rot != 0u) {
            std::swap(c[rot - 1u], c[3]);
        }
        for (uint32_t k = 0; k < 4; ++k) {
            outRGBA[i][k] = static_cast<uint8_t>(c[k]);
        }
    }
    return true;
}

void BC7Decoder::Initialize(DX12Context* ctx) {
    D3D12_DESCRIPTOR_RANGE srvRange{};
    srvRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    srvRange.NumDescriptors = 1;
    srvRange.BaseShaderRegister = 0;

    D3D12_DESCRIPTOR_RANGE uavRange{};
    uavRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    uavRange.NumDescriptors = 1;
    uavRange.BaseShaderRegister = 0;

    D3D12_ROOT_PARAMETER params[3]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants.ShaderRegister = 0;
    params[0].Constants.Num32BitValues = sizeof(BC7DecodeConstants) / 4;
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[1].DescriptorTable.NumDescriptorRanges = 1;
    params[1].DescriptorTable.pDescriptorRanges = &srvRange;
    params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[2].DescriptorTable.NumDescriptorRanges = 1;
    params[2].DescriptorTable.pDescriptorRanges = &uavRange;
    params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

    D3D12_ROOT_SIGNATURE_DESC rsDesc{};
    rsDesc.NumParameters = _countof(params);
    rsDesc.pParameters = params;

    m_rootSig = ctx->CreateRootSignature(rsDesc);
    m_pso = ctx->CreateComputePSO(m_rootSig.Get(), "BC7Decode_CS.cso");
}

void BC7Decoder::Shutdown() {
    m_pso.Reset();
    m_rootSig.Reset();
}

void BC7Decoder::Decode(
    ID3D12GraphicsCommandList* cmd,
    GpuResource& compressedBlocks,
    GpuResource& decodedVolume,
    uint32_t width, uint32_t height, uint32_t depth,
    GPUProfiler* profiler)
{
    compressedBlocks.Transition(cmd, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    decodedVolume.Transition(cmd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    const uint32_t blocksX = static_cast<uint32_t>(CeilDiv(width, 4));
    const uint32_t blocksY = static_cast<uint32_t>(CeilDiv(height, 4));

    BC7DecodeConstants cb{};
    cb.volumeRes[0] = width;
    cb.volumeRes[1] = height;
    cb.volumeRes[2] = depth;
    cb.blocksX = blocksX;
    cb.blocksY = blocksY;

    cmd->SetComputeRootSignature(m_rootSig.Get());
    cmd->SetPipelineState(m_pso.Get());
    cmd->SetComputeRoot32BitConstants(0, sizeof(BC7DecodeConstants) / 4, &cb, 0);
    cmd->SetComputeRootDescriptorTable(1, compressedBlocks.srv.gpu);
    cmd->SetComputeRootDescriptorTable(2, decodedVolume.uav.gpu);

    const uint32_t gx = static_cast<uint32_t>(CeilDiv(blocksX, 8));
    const uint32_t gy = static_cast<uint32_t>(CeilDiv(blocksY, 8));

    if (profiler) profiler->BeginScope(cmd, ProfileScope::Decode);
    cmd->Dispatch(gx, gy, depth);
    if (profiler) profiler->EndScope(cmd, ProfileScope::Decode);

    decodedVolume.UavBarrier(cmd);
}

} // namespace rvc
