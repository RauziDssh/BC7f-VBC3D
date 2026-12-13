#include "MemoryTracker.h"
#include "GPUProfiler.h"
#include <iostream>
#include <cmath>
#include <cstdlib>

using namespace rvc;

namespace {

int g_failures = 0;

void ExpectTrue(bool cond, const char* msg) {
    if (!cond) { std::cerr << "[FAIL] " << msg << "\n"; ++g_failures; }
}

void ExpectEqU64(uint64_t actual, uint64_t expected, const char* msg) {
    if (actual != expected) {
        std::cerr << "[FAIL] " << msg << ": actual=" << actual << ", expected=" << expected << "\n";
        ++g_failures;
    }
}

void ExpectNear(double actual, double expected, double eps, const char* msg) {
    if (std::abs(actual - expected) > eps) {
        std::cerr << "[FAIL] " << msg << ": actual=" << actual << ", expected=" << expected << "\n";
        ++g_failures;
    }
}

} // namespace

int main() {
    constexpr uint64_t kKiB = 1024ULL;
    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    constexpr uint64_t kGiB = 1024ULL * kMiB;

    // 1. M0..M4 256^3 verification (original spec)
    {
        auto m0 = MemoryTracker::CalculateLogicalMetrics(256, 256, 256, CompressionMode::M0_Baseline);
        ExpectEqU64(m0.originalBytes, 64ULL * kMiB, "256^3 M0 OriginalBytes == 64 MiB");
        ExpectEqU64(m0.actualCompressedBufferBytes, 0ULL, "256^3 M0 ActualCompressedBufferBytes == 0");
        ExpectNear(m0.compressionRatio, 1.0, 1e-6, "256^3 M0 Ratio == 1:1");

        auto m1 = MemoryTracker::CalculateLogicalMetrics(256, 256, 256, CompressionMode::M1_BC7_HW, 16ULL * kMiB);
        ExpectEqU64(m1.compressedBytes, 16ULL * kMiB, "256^3 M1 BC7 == 16 MiB");
        ExpectEqU64(m1.decodedBytes, 0ULL, "256^3 M1 DecodedBytes == 0");
        ExpectNear(m1.compressionRatio, 4.0, 1e-6, "256^3 M1 Ratio == 4:1");

        auto m2 = MemoryTracker::CalculateLogicalMetrics(256, 256, 256, CompressionMode::M2_BC7_SW);
        ExpectEqU64(m2.decodedBytes, 64ULL * kMiB, "256^3 M2 DecodedBytes == 64 MiB");

        auto m3 = MemoryTracker::CalculateLogicalMetrics(256, 256, 256, CompressionMode::M3_VBC3D_SW);
        ExpectEqU64(m3.compressedBytes, 8ULL * kMiB, "256^3 M3 VBC3D == 8 MiB");
        ExpectNear(m3.compressionRatio, 8.0, 1e-6, "256^3 M3 Ratio == 8:1");

        auto m4 = MemoryTracker::CalculateLogicalMetrics(256, 256, 256, CompressionMode::M4_VBC3D_Direct);
        ExpectEqU64(m4.compressedBytes, 8ULL * kMiB, "256^3 M4 == 8 MiB");
        ExpectEqU64(m4.decodedBytes, 0ULL, "256^3 M4 DecodedBytes == 0");
    }

    // 2. M5..M12 256^3 verification (Additional Spec Sections 5, 6, 7, 8)
    {
        auto m5 = MemoryTracker::CalculateLogicalMetrics(256, 256, 256, CompressionMode::M5_VBC3D_DirectOpt);
        ExpectEqU64(m5.compressedBytes, 8ULL * kMiB, "256^3 M5 == 8 MiB");
        ExpectNear(m5.compressionRatio, 8.0, 1e-6, "256^3 M5 Ratio == 8:1");

        auto m6 = MemoryTracker::CalculateLogicalMetrics(256, 256, 256, CompressionMode::M6_VBC3D_2Bit, 0, DecodeMethod::Direct);
        ExpectEqU64(m6.compressedBytes, 6ULL * kMiB, "256^3 M6 2bit == 6 MiB");
        ExpectNear(m6.compressionRatio, 64.0 / 6.0, 1e-4, "256^3 M6 Ratio == 10.6667:1");

        auto m7 = MemoryTracker::CalculateLogicalMetrics(256, 256, 256, CompressionMode::M7_VBC3D_1Bit, 0, DecodeMethod::Direct);
        ExpectEqU64(m7.compressedBytes, 4ULL * kMiB, "256^3 M7 1bit == 4 MiB");
        ExpectNear(m7.compressionRatio, 16.0, 1e-6, "256^3 M7 Ratio == 16:1");

        auto m8 = MemoryTracker::CalculateLogicalMetrics(256, 256, 256, CompressionMode::M8_ControlGrid_4_2, 0, DecodeMethod::Direct);
        ExpectEqU64(m8.compressedBytes, 4ULL * kMiB, "256^3 M8 CG 4/2 == 4 MiB");
        ExpectNear(m8.compressionRatio, 16.0, 1e-6, "256^3 M8 Ratio == 16:1");

        auto m9 = MemoryTracker::CalculateLogicalMetrics(256, 256, 256, CompressionMode::M9_ControlGrid_8_4, 0, DecodeMethod::Direct);
        ExpectEqU64(m9.compressedBytes, 32768ULL * 72ULL, "256^3 M9 CG 8/4 == 2.25 MiB (2,359,296 bytes)");
        ExpectNear(m9.compressionRatio, 2048.0 / 72.0, 1e-4, "256^3 M9 Ratio == 28.4444:1");

        // M10 Tight 35B vs Aligned 36B
        auto m10Tight = MemoryTracker::CalculateLogicalMetrics(256, 256, 256, CompressionMode::M10_ControlGrid_8_3, 0, DecodeMethod::Direct, M10PackingMode::Tight35Byte);
        ExpectEqU64(m10Tight.compressedBytes, 32768ULL * 35ULL, "256^3 M10 Tight == 1.09375 MiB (1,146,880 bytes)");
        ExpectEqU64(m10Tight.actualCompressedBufferBytes, 32768ULL * 35ULL, "256^3 M10 Tight actual == 1,146,880 bytes");
        ExpectNear(m10Tight.compressionRatio, 2048.0 / 35.0, 1e-4, "256^3 M10 Logical Ratio == 58.5143:1");
        ExpectNear(m10Tight.effectiveCompressionRatio, 2048.0 / 35.0, 1e-4, "256^3 M10 Tight Effective Ratio == 58.5143:1");

        auto m10Aligned = MemoryTracker::CalculateLogicalMetrics(256, 256, 256, CompressionMode::M10_ControlGrid_8_3, 0, DecodeMethod::Direct, M10PackingMode::Aligned36Byte);
        ExpectEqU64(m10Aligned.compressedBytes, 32768ULL * 35ULL, "256^3 M10 Aligned Logical == 35B*32768");
        ExpectEqU64(m10Aligned.actualCompressedBufferBytes, 32768ULL * 36ULL, "256^3 M10 Aligned Actual == 36B*32768");
        ExpectNear(m10Aligned.effectiveCompressionRatio, 2048.0 / 36.0, 1e-4, "256^3 M10 Aligned Effective Ratio == 56.8889:1");

        auto m11 = MemoryTracker::CalculateLogicalMetrics(256, 256, 256, CompressionMode::M11_ControlGrid_8_2, 0, DecodeMethod::Direct);
        ExpectEqU64(m11.compressedBytes, 512ULL * kKiB, "256^3 M11 CG 8/2 == 0.5 MiB");
        ExpectNear(m11.compressionRatio, 128.0, 1e-6, "256^3 M11 Ratio == 128:1");

        // M12 Adaptive with metadata
        AdaptiveStats as{};
        as.valid = true;
        as.totalBlocks = 32768;
        as.logicalPayloadBytes = 1024ULL * kKiB; // 1 MiB logical payload
        as.actualPayloadBytes = 1024ULL * kKiB;
        as.metadataBytes = 32768ULL * 8ULL;      // 256 KiB metadata
        auto m12 = MemoryTracker::CalculateLogicalMetrics(256, 256, 256, CompressionMode::M12_AdaptiveVBC3D, 0, DecodeMethod::Direct, M10PackingMode::Tight35Byte, &as);
        ExpectEqU64(m12.metadataBytes, 256ULL * kKiB, "256^3 M12 Metadata == 256 KiB");
        ExpectEqU64(m12.totalCompressedRepBytes, 1280ULL * kKiB, "256^3 M12 Total == 1.25 MiB");
        ExpectNear(m12.compressionRatio, 64.0, 1e-4, "256^3 M12 Logical Ratio == 64:1");
        ExpectNear(m12.effectiveCompressionRatio, 64.0 / 1.25, 1e-4, "256^3 M12 Effective Ratio == 51.2:1");
    }

    // 3. 1024^3 64-bit check & non-mul4 check
    {
        auto b = MemoryTracker::CalculateLogicalMetrics(1024, 1024, 1024, CompressionMode::M1_BC7_HW);
        ExpectEqU64(b.originalBytes, 4ULL * kGiB, "1024^3 OriginalBytes == 4 GiB");
        ExpectEqU64(b.compressedBytes, 1ULL * kGiB, "1024^3 BC7Bytes == 1 GiB");
        auto cg128 = MemoryTracker::CalculateLogicalMetrics(1024, 1024, 1024, CompressionMode::M11_ControlGrid_8_2);
        ExpectEqU64(cg128.compressedBytes, 32ULL * kMiB, "1024^3 M11 CG 8/2 == 32 MiB (128:1)");
    }

    // 4. Placed resource non-double-counting & integrated decode checks
    {
        MemoryTracker tracker;
        tracker.TrackExplicitAllocation("SourceVolume", ResourceCategory::SourceVolume, 64 * kMiB, 64 * kMiB, false);
        tracker.TrackExplicitAllocation("SharedHeap", ResourceCategory::CompressedBlockBuffer, 32 * kMiB, 32 * kMiB, false);
        tracker.TrackExplicitAllocation("PlacedBlockBuf", ResourceCategory::CompressedBlockBuffer, 16 * kMiB, 16 * kMiB, true);
        ExpectEqU64(tracker.GetCurrentAllocatedBytes(), 96 * kMiB, "Placed resource not double-counted");
        ExpectEqU64(tracker.GetCurrentRequiredBytes(), 112 * kMiB, "Required includes placed resource");
    }

    ExpectTrue(GPUProfiler::IsDecodeIntegrated(CompressionMode::M5_VBC3D_DirectOpt), "M5 decode IS integrated");
    ExpectTrue(GPUProfiler::IsDecodeIntegrated(CompressionMode::M8_ControlGrid_4_2, DecodeMethod::Direct), "M8 Direct IS integrated");
    ExpectTrue(!GPUProfiler::IsDecodeIntegrated(CompressionMode::M8_ControlGrid_4_2, DecodeMethod::Software), "M8 SW is NOT integrated");

    if (g_failures == 0) {
        std::cout << "[PASS] MemoryAccountingTests: all M0-M12 checks passed.\n";
        return 0;
    }
    std::cerr << "[FAIL] MemoryAccountingTests: " << g_failures << " failure(s).\n";
    return 1;
}
