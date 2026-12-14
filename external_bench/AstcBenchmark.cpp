#include "CommonBench.h"

#include <astcenc.h>
#include <cuda_runtime.h>
#include <fstream>

#include <chrono>
#include <thread>
#include <vector>
#include <sstream>
#include <iomanip>
#include <stdexcept>
#include <algorithm>

namespace extbench {

namespace {

struct AstcTestCase {
    unsigned int bx, by, bz;
    float preset;
    const char* presetName;
};

} // anonymous namespace

std::vector<BenchmarkRow> RunAstcBenchmarks(const BenchConfig& cfg, const ReferenceData& ref) {
    std::vector<BenchmarkRow> rows;
    const uint32_t W = cfg.width, H = cfg.height, D = cfg.depth;
    const uint64_t N = static_cast<uint64_t>(W) * H * D;
    const uint64_t sliceBytes = static_cast<uint64_t>(W) * H * 4;
    const uint64_t imgFloats = static_cast<uint64_t>(cfg.renderWidth) * cfg.renderHeight * 4;

    const unsigned int numThreads = std::max(1u, std::thread::hardware_concurrency());

    // Build slice pointer arrays for astcenc_image (3D volume)
    std::vector<void*> srcSlices(D);
    for (uint32_t z = 0; z < D; ++z) {
        srcSlices[z] = const_cast<uint8_t*>(ref.h_rgba8.data() + z * sliceBytes);
    }

    std::vector<uint8_t> h_decRgba8(N * 4);
    std::vector<void*> dstSlices(D);
    for (uint32_t z = 0; z < D; ++z) {
        dstSlices[z] = h_decRgba8.data() + z * sliceBytes;
    }

    uint8_t* d_decRgba8 = nullptr;
    float* d_renderImg = nullptr;
    if (cudaMalloc(&d_decRgba8, N * 4) != cudaSuccess ||
        cudaMalloc(&d_renderImg, imgFloats * sizeof(float)) != cudaSuccess) {
        throw std::runtime_error("CUDA malloc failed in AstcBenchmark");
    }

    const AstcTestCase cases[] = {
        { 3, 3, 3, ASTCENC_PRE_FASTEST, "Fastest" },
        { 4, 4, 4, ASTCENC_PRE_FASTEST, "Fastest" },
        { 5, 5, 5, ASTCENC_PRE_FASTEST, "Fastest" },
        { 6, 6, 6, ASTCENC_PRE_FASTEST, "Fastest" },
        { 4, 4, 4, ASTCENC_PRE_MEDIUM,  "Medium"  },
        { 5, 5, 5, ASTCENC_PRE_MEDIUM,  "Medium"  },
        { 6, 6, 6, ASTCENC_PRE_MEDIUM,  "Medium"  },
    };

    const astcenc_swizzle swz = { ASTCENC_SWZ_R, ASTCENC_SWZ_G, ASTCENC_SWZ_B, ASTCENC_SWZ_A };

    for (const auto& tc : cases) {
        astcenc_config config{};
        astcenc_error err = astcenc_config_init(ASTCENC_PRF_LDR, tc.bx, tc.by, tc.bz, tc.preset, 0, &config);
        if (err != ASTCENC_SUCCESS) {
            throw std::runtime_error(std::string("astcenc_config_init failed: ") + astcenc_get_error_string(err));
        }

        astcenc_context* ctx = nullptr;
        err = astcenc_context_alloc(&config, numThreads, &ctx, nullptr);
        if (err != ASTCENC_SUCCESS) {
            throw std::runtime_error(std::string("astcenc_context_alloc failed: ") + astcenc_get_error_string(err));
        }

        const uint64_t blocksX = (W + tc.bx - 1) / tc.bx;
        const uint64_t blocksY = (H + tc.by - 1) / tc.by;
        const uint64_t blocksZ = (D + tc.bz - 1) / tc.bz;
        const uint64_t compBytes = blocksX * blocksY * blocksZ * 16ULL;
        std::vector<uint8_t> compBuf(compBytes);

        astcenc_image imgIn{};
        imgIn.dim_x = W; imgIn.dim_y = H; imgIn.dim_z = D;
        imgIn.data_type = ASTCENC_TYPE_U8;
        imgIn.data = srcSlices.data();

        astcenc_image imgOut{};
        imgOut.dim_x = W; imgOut.dim_y = H; imgOut.dim_z = D;
        imgOut.data_type = ASTCENC_TYPE_U8;
        imgOut.data = dstSlices.data();

        // Time multi-threaded CPU encode
        auto t0 = std::chrono::steady_clock::now();
        {
            std::vector<std::thread> workers;
            workers.reserve(numThreads);
            for (unsigned int tid = 0; tid < numThreads; ++tid) {
                workers.emplace_back([&, tid]() {
                    astcenc_compress_image(ctx, &imgIn, &swz, compBuf.data(), compBuf.size(), tid);
                });
            }
            for (auto& w : workers) w.join();
            astcenc_compress_reset(ctx);
        }
        auto t1 = std::chrono::steady_clock::now();
        double encMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

        // Time multi-threaded CPU decode
        auto t2 = std::chrono::steady_clock::now();
        {
            std::vector<std::thread> workers;
            workers.reserve(numThreads);
            for (unsigned int tid = 0; tid < numThreads; ++tid) {
                workers.emplace_back([&, tid]() {
                    astcenc_decompress_image(ctx, compBuf.data(), compBuf.size(), &imgOut, &swz, tid);
                });
            }
            for (auto& w : workers) w.join();
            astcenc_decompress_reset(ctx);
        }
        auto t3 = std::chrono::steady_clock::now();
        double decMs = std::chrono::duration<double, std::milli>(t3 - t2).count();

        astcenc_context_free(ctx);

        // Upload decoded volume to GPU for identical quality & render image PSNR evaluation
        cudaMemcpy(d_decRgba8, h_decRgba8.data(), N * 4, cudaMemcpyHostToDevice);
        double renderMs = RenderRgba8VolumeTex3D(cfg, d_decRgba8, d_renderImg, cfg.warmupIters, cfg.measureIters);
        QualityStats qs = EvaluateRgba8Quality(ref, d_decRgba8, d_renderImg);

        if (!cfg.dumpDir.empty() && tc.bx == 6 && std::string(tc.presetName) == "Fastest") {
            uint64_t imgFloats = static_cast<uint64_t>(cfg.renderWidth) * cfg.renderHeight * 4;
            std::vector<float> h_img(imgFloats);
            cudaMemcpy(h_img.data(), d_renderImg, imgFloats * sizeof(float), cudaMemcpyDeviceToHost);
            std::string prefix = cfg.datasetName.empty() ? "" : (cfg.datasetName + "_");
            std::ofstream ofs(cfg.dumpDir + "/" + prefix + "astc_6x6x6_render.f32", std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(h_img.data()), h_img.size() * sizeof(float));
        }

        std::ostringstream modeName;
        modeName << "ASTC3D_" << tc.bx << "x" << tc.by << "x" << tc.bz << "_" << tc.presetName;

        std::ostringstream note;
        note << "CPU AVX2 (" << numThreads << "T); Desktop NVIDIA/D3D12 has no HW ASTC decode";

        BenchmarkRow row{};
        row.category = "ASTC_3D";
        row.mode = modeName.str();
        row.channels = "RGBA (4ch)";
        row.decodeMethod = "CPU SW (No Desktop HW)";
        row.notes = note.str();
        row.width = W; row.height = H; row.depth = D;
        row.genMs = ref.genMs;
        row.encodeMs = encMs;
        row.decodeMs = decMs;
        row.renderMs = renderMs;
        row.codecTotalMs = encMs + decMs;
        row.gpuFrameMs = -1.0; // CPU encode/decode, not GPU realtime pipeline
        row.originalBytes = N * 4;
        row.compressedBytes = compBytes;
        row.compressionRatio = static_cast<double>(row.originalBytes) / static_cast<double>(compBytes);
        row.bitsPerVoxel = static_cast<double>(compBytes) * 8.0 / static_cast<double>(N);
        row.activeVoxelRatio = ref.activeVoxelRatio;
        row.quality = qs;
        rows.push_back(row);
    }

    cudaFree(d_decRgba8);
    cudaFree(d_renderImg);
    return rows;
}

} // namespace extbench
