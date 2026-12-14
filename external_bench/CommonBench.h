#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <cmath>
#include <limits>

namespace extbench {

struct BenchConfig {
    uint32_t width = 256;
    uint32_t height = 256;
    uint32_t depth = 256;
    uint32_t renderWidth = 1280;
    uint32_t renderHeight = 720;
    uint32_t maxSteps = 512;
    float densityScale = 4.0f;
    float earlyTermination = 0.001f;
    float bgColor[3] = { 0.04f, 0.05f, 0.07f };

    // Match src/Common.h VolumeParams defaults exactly
    uint32_t pattern = 0; // 0 = Animated Smoke, 1 = Moving Spheres
    float density = 1.0f;
    float noiseScale = 3.5f;
    uint32_t octaves = 4;
    float speed = 0.6f;
    uint32_t seed = 1337;
    float time = 0.0f;

    // Match src/Common.h CameraState defaults exactly
    float camYaw = 0.6f;
    float camPitch = 0.35f;
    float camDistance = 2.1f;
    float camFovYDeg = 45.0f;

    uint32_t warmupIters = 10;
    uint32_t measureIters = 30;
    std::string dumpDir;
    std::string rawVolumePath;
    std::string datasetName;
};

struct QualityStats {
    double psnr = std::numeric_limits<double>::infinity();
    double densityPsnr = std::numeric_limits<double>::infinity();
    double nonEmptyPsnr = std::numeric_limits<double>::infinity();
    double renderImagePsnr = std::numeric_limits<double>::infinity();
    double rmse = 0.0;
    double densityRmse = 0.0;
};

struct BenchmarkRow {
    std::string category;      // "Baseline", "ZFP_CUDA", "NanoVDB", "ASTC_3D"
    std::string mode;          // e.g. "ZFP_CUDA_RGBA_4bpp", "NanoVDB_Fp8_Density", "ASTC3D_4x4x4_Fastest"
    std::string channels;      // "RGBA (4ch)" or "Density (1ch)"
    std::string decodeMethod;  // "HW Tex3D", "SW -> HW Tex3D", "Direct GPU", "CPU SW"
    std::string notes;

    uint32_t width = 256;
    uint32_t height = 256;
    uint32_t depth = 256;

    double genMs = 0.0;
    double encodeMs = -1.0;    // < 0 means N/A
    double decodeMs = -1.0;    // < 0 means N/A (Integrated)
    double renderMs = -1.0;    // < 0 means N/A
    double codecTotalMs = 0.0;
    double gpuFrameMs = -1.0;

    uint64_t originalBytes = 0;
    uint64_t compressedBytes = 0;
    double compressionRatio = 1.0;
    double bitsPerVoxel = 32.0;
    double activeVoxelRatio = 1.0;

    QualityStats quality{};
};

// Device-resident reference volume + rendered baseline image
struct ReferenceData {
    uint32_t W = 0, H = 0, D = 0;
    uint32_t RW = 0, RH = 0;
    uint8_t* d_rgba8 = nullptr;       // W*H*D*4 uint8 (UNORM)
    float*   d_rgbaF32 = nullptr;     // 4 planes: R, G, B, A each W*H*D floats in [0,1]
    float*   d_refRender = nullptr;   // RW*RH*4 float RGBA baseline raymarch image
    std::vector<uint8_t> h_rgba8;     // Host copy for ASTC / validation
    double   genMs = 0.0;
    double   baselineRenderMs = 0.0;
    double   activeVoxelRatio = 0.0;  // fraction of voxels with alpha > 0
};

// VolumeGenAndRender.cu API
void InitReferenceData(const BenchConfig& cfg, ReferenceData& ref);
void FreeReferenceData(ReferenceData& ref);

// Raymarch an RGBA8 volume (on GPU) via CUDA Hardware 3D Texture (cudaTextureObject_t, linear filter)
// Returns average render time in ms over measureIters and writes output to d_outImage (RW*RH*4 float).
double RenderRgba8VolumeTex3D(
    const BenchConfig& cfg,
    const uint8_t* d_rgba8,
    float* d_outImage,
    uint32_t warmupIters,
    uint32_t measureIters);

// Raymarch a 1-channel Density float volume (on GPU) combined with reference RGB (for fair Density-only Render Image PSNR)
double RenderDensityVolumeTex3D(
    const BenchConfig& cfg,
    const float* d_density,
    const uint8_t* d_refRgba8,
    float* d_outImage,
    uint32_t warmupIters,
    uint32_t measureIters);

// Evaluate exact QualityStats (Full PSNR, Density PSNR, Non-Empty PSNR, Render Image PSNR) on GPU
QualityStats EvaluateRgba8Quality(
    const ReferenceData& ref,
    const uint8_t* d_testRgba8,
    const float* d_testRenderImage);

QualityStats EvaluateFloatPlanesQuality(
    const ReferenceData& ref,
    const float* d_testPlanes4, // 4*N floats (R,G,B,A)
    const float* d_testRenderImage);

QualityStats EvaluateDensityQuality(
    const ReferenceData& ref,
    const float* d_testDensity, // N floats
    const float* d_testRenderImage);

// Helper to pack 4 float planes [0,1] into RGBA8 on GPU
void PackFloatPlanesToRgba8(const float* d_planes4, uint8_t* d_rgba8, uint64_t voxelCount);

// External codec benchmark runners
std::vector<BenchmarkRow> RunZfpBenchmarks(const BenchConfig& cfg, const ReferenceData& ref);
std::vector<BenchmarkRow> RunNanoVdbBenchmarks(const BenchConfig& cfg, const ReferenceData& ref);
std::vector<BenchmarkRow> RunAstcBenchmarks(const BenchConfig& cfg, const ReferenceData& ref);

} // namespace extbench
