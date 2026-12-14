#pragma once

#include <cstdint>
#include <string>
#include <array>
#include <vector>
#include <optional>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <sstream>
#include <iomanip>

#include <windows.h>
#include <wrl/client.h>
#include <d3d12.h>
#include <dxgi1_6.h>

namespace rvc {

using Microsoft::WRL::ComPtr;

inline constexpr const char* kAppVersion = "2.0.0";
inline constexpr uint32_t kFrameCount = 3; // >= 3 frames ring buffer per spec
inline constexpr uint32_t kDefaultRenderWidth = 1280;
inline constexpr uint32_t kDefaultRenderHeight = 720;

inline void ThrowIfFailed(HRESULT hr, const char* context = "") {
    if (FAILED(hr)) {
        std::ostringstream oss;
        oss << "Direct3D 12 error 0x" << std::hex << std::uppercase << static_cast<uint32_t>(hr);
        if (context && context[0] != '\0') {
            oss << " (" << context << ")";
        }
        throw std::runtime_error(oss.str());
    }
}

inline uint64_t CeilDiv(uint64_t a, uint64_t b) {
    return (a + b - 1) / b;
}

inline uint64_t AlignUp(uint64_t v, uint64_t alignment) {
    return (v + alignment - 1) & ~(alignment - 1);
}

enum class CompressionMode : uint32_t {
    M0_Baseline         = 0,
    M1_BC7_HW           = 1,
    M2_BC7_SW           = 2,
    M3_VBC3D_SW         = 3,
    M4_VBC3D_Direct     = 4,  // Original Direct Decode (preserved unmodified)
    M5_VBC3D_DirectOpt  = 5,  // Optimized Direct Decode (Scalar Index Interp + Fast/Slow + Cache)
    M6_VBC3D_2Bit       = 6,  // 4^3 / 2-bit index (24B, 10.67:1)
    M7_VBC3D_1Bit       = 7,  // 4^3 / 1-bit index (16B, 16:1)
    M8_ControlGrid_4_2  = 8,  // Control Grid 4^3 / 2^3 (16B, 16:1)
    M9_ControlGrid_8_4  = 9,  // Control Grid 8^3 / 4^3 (72B, 28.44:1)
    M10_ControlGrid_8_3 = 10, // Control Grid 8^3 / 3^3 (35B tight / 36B aligned, 58.51:1)
    M11_ControlGrid_8_2 = 11, // Control Grid 8^3 / 2^3 (16B, 128:1)
    M12_AdaptiveVBC3D   = 12, // 8^3 Adaptive & Sparse variable-length GPU codec
    Count
};

inline const char* CompressionModeName(CompressionMode m) {
    switch (m) {
        case CompressionMode::M0_Baseline:         return "M0: Baseline (RGBA8)";
        case CompressionMode::M1_BC7_HW:           return "M1: Analytical BC7 HW";
        case CompressionMode::M2_BC7_SW:           return "M2: Analytical BC7 SW";
        case CompressionMode::M3_VBC3D_SW:         return "M3: VBC3D 4^3 3bit SW";
        case CompressionMode::M4_VBC3D_Direct:     return "M4: VBC3D Direct Original";
        case CompressionMode::M5_VBC3D_DirectOpt:  return "M5: VBC3D Direct Optimized";
        case CompressionMode::M6_VBC3D_2Bit:       return "M6: VBC3D 4^3 / 2bit";
        case CompressionMode::M7_VBC3D_1Bit:       return "M7: VBC3D 4^3 / 1bit";
        case CompressionMode::M8_ControlGrid_4_2:  return "M8: Control Grid 4^3 / 2^3";
        case CompressionMode::M9_ControlGrid_8_4:  return "M9: Control Grid 8^3 / 4^3";
        case CompressionMode::M10_ControlGrid_8_3: return "M10: Control Grid 8^3 / 3^3";
        case CompressionMode::M11_ControlGrid_8_2: return "M11: Control Grid 8^3 / 2^3";
        case CompressionMode::M12_AdaptiveVBC3D:   return "M12: Adaptive Sparse VBC3D";
        default:                                   return "Unknown";
    }
}

inline const char* CompressionModeShortName(CompressionMode m) {
    switch (m) {
        case CompressionMode::M0_Baseline:         return "M0_Baseline";
        case CompressionMode::M1_BC7_HW:           return "M1_BC7_HW";
        case CompressionMode::M2_BC7_SW:           return "M2_BC7_SW";
        case CompressionMode::M3_VBC3D_SW:         return "M3_VBC3D_SW";
        case CompressionMode::M4_VBC3D_Direct:     return "M4_VBC3D_Direct";
        case CompressionMode::M5_VBC3D_DirectOpt:  return "M5_VBC3D_DirectOpt";
        case CompressionMode::M6_VBC3D_2Bit:       return "M6_VBC3D_2Bit";
        case CompressionMode::M7_VBC3D_1Bit:       return "M7_VBC3D_1Bit";
        case CompressionMode::M8_ControlGrid_4_2:  return "M8_CG_4_2";
        case CompressionMode::M9_ControlGrid_8_4:  return "M9_CG_8_4";
        case CompressionMode::M10_ControlGrid_8_3: return "M10_CG_8_3";
        case CompressionMode::M11_ControlGrid_8_2: return "M11_CG_8_2";
        case CompressionMode::M12_AdaptiveVBC3D:   return "M12_Adaptive";
        default:                                   return "Unknown";
    }
}

enum class DecodeMethod : uint32_t {
    Software = 0, // Compute Shader -> Decoded Texture3D
    Direct   = 1  // Direct Decode in Raymarching Shader
};

inline const char* DecodeMethodName(DecodeMethod dm) {
    return dm == DecodeMethod::Direct ? "Direct" : "Software";
}

inline bool ModeSupportsDecodeMethodToggle(CompressionMode m) {
    return static_cast<uint32_t>(m) >= static_cast<uint32_t>(CompressionMode::M6_VBC3D_2Bit);
}

inline bool IsModeDirectDecode(CompressionMode m, DecodeMethod dm) {
    if (m == CompressionMode::M1_BC7_HW ||
        m == CompressionMode::M4_VBC3D_Direct ||
        m == CompressionMode::M5_VBC3D_DirectOpt) {
        return true;
    }
    if (ModeSupportsDecodeMethodToggle(m)) {
        return dm == DecodeMethod::Direct;
    }
    return false;
}

enum class ControlGridFittingMethod : uint32_t {
    DirectSampling          = 0,
    LeastSquares            = 1,
    LeastSquaresQuantRefine = 2
};

inline const char* ControlGridFittingName(ControlGridFittingMethod fm) {
    switch (fm) {
        case ControlGridFittingMethod::DirectSampling:          return "Direct Sampling";
        case ControlGridFittingMethod::LeastSquares:            return "Least Squares";
        case ControlGridFittingMethod::LeastSquaresQuantRefine: return "LS + Quant Refine";
        default:                                                return "Unknown";
    }
}

enum class M10PackingMode : uint32_t {
    Tight35Byte   = 0, // ByteAddressBuffer 35 bytes/block (logical exact)
    Aligned36Byte = 1  // 4-byte aligned 36 bytes/block
};

inline const char* M10PackingModeName(M10PackingMode pm) {
    return pm == M10PackingMode::Tight35Byte ? "Tight 35B (BAB)" : "Aligned 36B";
}

enum class AdaptiveBlockMode : uint32_t {
    Empty             = 0, // 0 B payload
    ConstantRGBA8     = 1, // 4 B payload (512:1)
    ControlGrid2x2x2  = 2, // 16 B payload (128:1)
    ControlGrid3x3x3  = 3, // 36 B aligned / 35 B logical (58.51:1)
    ControlGrid4x4x4  = 4, // 72 B payload (28.44:1)
    SubdividedVBC3D4  = 5, // 256 B payload (8:1)
    RawRGBA8          = 6, // 2048 B payload (1:1)
    Count
};

inline const char* AdaptiveBlockModeName(AdaptiveBlockMode m) {
    switch (m) {
        case AdaptiveBlockMode::Empty:            return "Empty (0B)";
        case AdaptiveBlockMode::ConstantRGBA8:    return "Constant (4B)";
        case AdaptiveBlockMode::ControlGrid2x2x2: return "CG 2^3 (16B)";
        case AdaptiveBlockMode::ControlGrid3x3x3: return "CG 3^3 (35B)";
        case AdaptiveBlockMode::ControlGrid4x4x4: return "CG 4^3 (72B)";
        case AdaptiveBlockMode::SubdividedVBC3D4: return "SubVBC 4^3 (256B)";
        case AdaptiveBlockMode::RawRGBA8:         return "Raw RGBA8 (2048B)";
        default:                                  return "Unknown";
    }
}

enum class VolumePattern : uint32_t {
    AnimatedSmoke = 0,
    MovingSpheres = 1,
    Metaballs = 2,
    Vortex = 3,
    GradientX = 4,
    GradientY = 5,
    GradientZ = 6,
    Checkerboard = 7,
    RandomNoise = 8,
    ConstantEmpty = 9,
    Count
};

inline const char* VolumePatternName(VolumePattern p) {
    switch (p) {
        case VolumePattern::AnimatedSmoke: return "Animated Smoke";
        case VolumePattern::MovingSpheres: return "Moving Spheres";
        case VolumePattern::Metaballs:     return "Metaballs";
        case VolumePattern::Vortex:        return "Vortex";
        case VolumePattern::GradientX:     return "Gradient X";
        case VolumePattern::GradientY:     return "Gradient Y";
        case VolumePattern::GradientZ:     return "Gradient Z";
        case VolumePattern::Checkerboard:  return "Checkerboard";
        case VolumePattern::RandomNoise:   return "Random Noise";
        case VolumePattern::ConstantEmpty: return "Constant / Empty";
        default:                           return "Unknown";
    }
}

enum class ViewMode : uint32_t {
    BaselineOnly = 0,
    CompressedOnly = 1,
    SideBySide = 2,
    SplitView = 3,
    Difference = 4,
    DifferenceHeatmap = 5,
    VolumeSlice = 6,
    Count
};

inline const char* ViewModeName(ViewMode v) {
    switch (v) {
        case ViewMode::BaselineOnly:      return "Baseline Only";
        case ViewMode::CompressedOnly:    return "Compressed Only";
        case ViewMode::SideBySide:        return "Side by Side";
        case ViewMode::SplitView:         return "Split View";
        case ViewMode::Difference:        return "Difference";
        case ViewMode::DifferenceHeatmap: return "Difference Heatmap";
        case ViewMode::VolumeSlice:       return "Volume Slice";
        default:                          return "Unknown";
    }
}

enum class SliceAxis : uint32_t {
    XY = 0,
    YZ = 1,
    ZX = 2
};

enum class SliceChannel : uint32_t {
    RGB = 0,
    R = 1,
    G = 2,
    B = 3,
    AlphaDensity = 4,
    Error = 5
};

enum class BC7HardwareBackend : uint32_t {
    None = 0,
    Texture3D = 1,
    Texture2DArray = 2
};

struct TileDispatchInfo {
    uint32_t offset[3] = { 0, 0, 0 };   // Voxel offset (Generate/Eval) or Block offset (Encode/Adaptive)
    uint32_t fullDim[3] = { 0, 0, 0 };  // Full volume res (Generate/Eval) or Full blocks dim (Encode/Adaptive)
    uint32_t payloadBaseOffset = 0;     // Running byte offset in global payload buffer (M12)
};

struct VolumeParams {
    uint32_t width = 256;
    uint32_t height = 256;
    uint32_t depth = 256;
    VolumePattern pattern = VolumePattern::AnimatedSmoke;
    float density = 1.0f;
    float noiseScale = 3.5f;
    uint32_t octaves = 4;
    float speed = 0.6f;
    uint32_t seed = 1337;
    float time = 0.0f;
    bool playing = true;
    bool recompressWhenPaused = true;
    float constantValue[4] = { 0.45f, 0.55f, 0.65f, 0.25f };
    bool emptyConstant = false;
};

struct DirectOptFlags {
    bool enableFastPathScalarInterp = true;
    bool enableBlockCache = true;
    bool enableBulkBlockLoad = true;
    bool enableWaveShare = true;       // Wave-uniform Fast/Slow dispatch avoids SIMT dual-path serialization
    bool enableDebugCounters = false;  // Disabled in pure benchmarks (Spec 10.1)

    uint32_t PackBitmask() const {
        uint32_t mask = 0;
        if (enableFastPathScalarInterp) mask |= (1u << 0);
        if (enableBlockCache)           mask |= (1u << 1);
        if (enableBulkBlockLoad)        mask |= (1u << 2);
        if (enableWaveShare)            mask |= (1u << 3);
        if (enableDebugCounters)        mask |= (1u << 4);
        return mask;
    }
};

// Encoder optimization variants (BC7f-VBC3D_Encoder_Optimization.md Section 15)
enum class EncoderVariant : uint32_t {
    E0_Current          = 0,  // Original analytical encoder (preserved untouched)
    E1_AnalyticalErr    = 1,  // E0 + P1 analytical error (no fusion, tree reduction)
    E2_UnweightedPCA    = 2,  // P2 unweighted control-point PCA (isolated, no fusion)
    E2_ProjWeightedPCA  = 3,  // P2 projected weighted PCA (isolated, no fusion)
    E3_FittingFusion    = 4,  // E2 + P3 fitting fusion + P1 analytical error (tree reduction)
    E4_DensityGuided    = 5,  // P4 density-guided regression endpoints (w/ PCA fallback)
    E4_MinMax           = 6,  // P4 bounding-box min/max endpoints
    E5_SelectiveRefine  = 7,  // E3 + P5 selective analytical endpoint refit
    E6_WaveOpt          = 8,  // E5 + P6 wave reduction & specialized thread layout
    E6_FP16             = 9,  // E6 + P7 native FP16 math w/ FP32 accumulation
    E7_AdaptiveShared   = 10, // E6 + P8 M12 shared evaluation & FitCache
    E8_TemporalReuse    = 11, // E6 + P9 temporal reuse via P1 analytical error
    E10_FusedGenEncode  = 12, // P11 procedural generate + E6 encode fusion
    Count
};

inline const char* EncoderVariantId(EncoderVariant v) {
    switch (v) {
        case EncoderVariant::E0_Current:         return "E0";
        case EncoderVariant::E1_AnalyticalErr:   return "E1";
        case EncoderVariant::E2_UnweightedPCA:   return "E2_Unweighted";
        case EncoderVariant::E2_ProjWeightedPCA: return "E2_Weighted";
        case EncoderVariant::E3_FittingFusion:   return "E3";
        case EncoderVariant::E4_DensityGuided:   return "E4_Density";
        case EncoderVariant::E4_MinMax:          return "E4_MinMax";
        case EncoderVariant::E5_SelectiveRefine: return "E5";
        case EncoderVariant::E6_WaveOpt:         return "E6_Wave";
        case EncoderVariant::E6_FP16:            return "E6_FP16";
        case EncoderVariant::E7_AdaptiveShared:  return "E7";
        case EncoderVariant::E8_TemporalReuse:   return "E8_Temporal";
        case EncoderVariant::E10_FusedGenEncode: return "E10_FusedGen";
        default:                                 return "Unknown";
    }
}

struct EncoderOptConfig {
    EncoderVariant variant = EncoderVariant::E0_Current;
    uint32_t threadsPerGroup = 0;       // 0 = auto (32 for M8, 64 for M9/M10/M11)
    bool useFp16 = false;
    bool useWave = true;
    bool selectiveRefine = true;
    bool alwaysRefine = false;
    bool densityStrictFallback = true;
    bool writeDiagnosticSse = false;    // For P1 analytical vs exact SSE verification ONLY
    bool trackOptStats = false;         // Atomic reuse/skip counters (OFF in pure timing!)
    float refineThresholdRmse = 0.008f; // P5 threshold (RMSE per channel)
    float temporalThresholdRmse = 0.004f; // P9 temporal reuse threshold (~48 dB)
    bool hasValidPrevBlocks = false;    // Set true after frame 0 in E8 Temporal mode
};

struct CodecParams {
    CompressionMode mode = CompressionMode::M1_BC7_HW;
    DecodeMethod decodeMethod = DecodeMethod::Direct; // Used for M6..M12
    bool bc7PartialRefinement = false;
    float vbc3dAlphaWeight = 1.0f;
    bool vbc3dLeastSquaresRefine = true;

    // M5 Direct Optimized flags
    DirectOptFlags directOpt{};

    // M8..M11 Control Grid settings
    ControlGridFittingMethod cgFitting = ControlGridFittingMethod::LeastSquaresQuantRefine;
    M10PackingMode m10Packing = M10PackingMode::Tight35Byte;

    // M12 Adaptive & Sparse settings
    float adaptiveErrorThresholdRmse = 0.008f; // Target RMSE threshold (~42 dB)
    bool adaptiveLossyEmpty = false;           // Off = exact background/zero match (Spec 8.3)
    float adaptiveEmptyDensityThreshold = 0.005f;

    // Encoder optimization switch (default E0 = original encoder untouched)
    EncoderOptConfig encoderOpt{};
};

struct RenderParams {
    uint32_t renderWidth = kDefaultRenderWidth;
    uint32_t renderHeight = kDefaultRenderHeight;
    uint32_t maxSteps = 512;
    float stepLengthScale = 1.0f;
    float densityScale = 4.0f;
    float earlyTermination = 0.001f;
    float backgroundColor[3] = { 0.04f, 0.05f, 0.07f };
    bool vsync = false;
    ViewMode viewMode = ViewMode::SideBySide;
    float splitPosition = 0.5f;
    float errorGain = 10.0f;
    SliceAxis sliceAxis = SliceAxis::XY;
    float slicePosition = 0.5f;
    SliceChannel sliceChannel = SliceChannel::RGB;
};

struct CameraState {
    float yaw = 0.6f;
    float pitch = 0.35f;
    float distance = 2.1f;
    float target[3] = { 0.0f, 0.0f, 0.0f };
    float fovYDeg = 45.0f;

    void GetBasis(float outPos[3], float outRight[3], float outUp[3], float outForward[3]) const {
        float cp = std::cos(pitch);
        float sp = std::sin(pitch);
        float cy = std::cos(yaw);
        float sy = std::sin(yaw);

        outPos[0] = target[0] + distance * cp * sy;
        outPos[1] = target[1] + distance * sp;
        outPos[2] = target[2] + distance * cp * cy;

        float fx = target[0] - outPos[0];
        float fy = target[1] - outPos[1];
        float fz = target[2] - outPos[2];
        float flen = std::sqrt(fx * fx + fy * fy + fz * fz);
        if (flen < 1e-6f) flen = 1.0f;
        outForward[0] = fx / flen;
        outForward[1] = fy / flen;
        outForward[2] = fz / flen;

        float rx = outForward[2];
        float ry = 0.0f;
        float rz = -outForward[0];
        float rlen = std::sqrt(rx * rx + ry * ry + rz * rz);
        if (rlen < 1e-6f) {
            outRight[0] = 1.0f; outRight[1] = 0.0f; outRight[2] = 0.0f;
        } else {
            outRight[0] = rx / rlen; outRight[1] = ry / rlen; outRight[2] = rz / rlen;
        }

        outUp[0] = outRight[1] * outForward[2] - outRight[2] * outForward[1];
        outUp[1] = outRight[2] * outForward[0] - outRight[0] * outForward[2];
        outUp[2] = outRight[0] * outForward[1] - outRight[1] * outForward[0];
    }
};

struct QualityMetrics {
    bool valid = false;
    double mae = 0.0;
    double mse = 0.0;
    double rmse = 0.0;
    double psnr = 0.0;           // INFINITY if mse == 0
    double maxError = 0.0;
    double alphaRmse = 0.0;
    double densityPsnr = 0.0;    // 10 * log10(1 / alphaMse) (Spec 9 & 10.2)
    double nonEmptyRmse = 0.0;   // RMSE over non-empty voxels (alpha > 0.001)
    double nonEmptyPsnr = 0.0;   // PSNR over non-empty voxels (Spec 9 & 10.2)
    uint64_t nonEmptyVoxelCount = 0;

    bool temporalValid = false;
    double temporalMae = 0.0;
    double temporalMax = 0.0;

    bool imageValid = false;
    double imageMae = 0.0;
    double imageRmse = 0.0;
    double imagePsnr = 0.0;
    double imageMaxError = 0.0;
};

struct DirectDecodeStats {
    bool valid = false;
    uint64_t fastPathHits = 0;
    uint64_t slowPathHits = 0;
    uint64_t blockCacheHits = 0;
    uint64_t totalLookups = 0;

    double FastPathHitRatePct() const {
        const uint64_t tot = fastPathHits + slowPathHits;
        return tot > 0 ? (100.0 * static_cast<double>(fastPathHits) / static_cast<double>(tot)) : 0.0;
    }
    double SlowPathHitRatePct() const {
        const uint64_t tot = fastPathHits + slowPathHits;
        return tot > 0 ? (100.0 * static_cast<double>(slowPathHits) / static_cast<double>(tot)) : 0.0;
    }
    double BlockCacheHitRatePct() const {
        return totalLookups > 0 ? (100.0 * static_cast<double>(blockCacheHits) / static_cast<double>(totalLookups)) : 0.0;
    }
};

struct AdaptiveStats {
    bool valid = false;
    uint64_t totalBlocks = 0;
    uint64_t actualPayloadBytes = 0;  // GPU-computed variable-length packed bytes
    uint64_t logicalPayloadBytes = 0; // Unaligned logical bytes (35B for CG3^3)
    uint64_t metadataBytes = 0;       // Block offset + mode table bytes
    std::array<uint32_t, static_cast<size_t>(AdaptiveBlockMode::Count)> modeCounts{};

    double EmptyBlockRatioPct() const {
        return totalBlocks > 0
            ? (100.0 * static_cast<double>(modeCounts[0]) / static_cast<double>(totalBlocks))
            : 0.0;
    }
};

struct SamplingBenchmarkResult {
    bool valid = false;
    uint32_t sampleCount = 0;
    double uncompressedMs = 0.0;
    double bc7HwMs = -1.0;
    double vbc3dDirectMs = -1.0;
    double activeDirectMs = -1.0;
    std::string activeModeLabel;
    uint32_t checksumUncompressed = 0;
    uint32_t checksumBc7Hw = 0;
    uint32_t checksumVbc3dDirect = 0;
    uint32_t checksumActiveDirect = 0;
};

struct EnvironmentInfo {
    std::string gpuName;
    std::string driverVersion;
    uint64_t dedicatedVideoMemoryBytes = 0;
    BC7HardwareBackend bc7HwBackend = BC7HardwareBackend::None;
    std::string bc7HwReason;
    std::string appVersion = kAppVersion;
    bool debugLayerEnabled = false;
};

inline std::string FormatBytes(uint64_t bytes) {
    std::ostringstream oss;
    constexpr double kKiB = 1024.0;
    constexpr double kMiB = 1024.0 * 1024.0;
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    oss << std::fixed << std::setprecision(2);
    if (bytes >= static_cast<uint64_t>(kGiB)) {
        oss << (static_cast<double>(bytes) / kGiB) << " GiB";
    } else if (bytes >= static_cast<uint64_t>(kMiB)) {
        oss << (static_cast<double>(bytes) / kMiB) << " MiB";
    } else if (bytes >= static_cast<uint64_t>(kKiB)) {
        oss << (static_cast<double>(bytes) / kKiB) << " KiB";
    } else {
        oss << bytes << " B";
    }
    return oss.str();
}

inline std::string FormatBytesWithCommas(uint64_t bytes) {
    std::string s = std::to_string(bytes);
    int n = static_cast<int>(s.length()) - 3;
    while (n > 0) {
        s.insert(n, ",");
        n -= 3;
    }
    return s + " bytes";
}

} // namespace rvc
