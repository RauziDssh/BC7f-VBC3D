#include "CommonBench.h"

#include <cuda_runtime.h>
#include <zfp.h>

#include <cstdio>
#include <fstream>
#include <cmath>
#include <sstream>
#include <iomanip>
#include <stdexcept>
#include <set>

namespace extbench {

#define ZFP_CUDA_CHECK(call) do { \
    cudaError_t _err = (call); \
    if (_err != cudaSuccess) { \
        std::ostringstream oss; \
        oss << "CUDA error " << cudaGetErrorString(_err) << " at " << __FILE__ << ":" << __LINE__; \
        throw std::runtime_error(oss.str()); \
    } \
} while (0)

std::vector<BenchmarkRow> RunZfpBenchmarks(const BenchConfig& cfg, const ReferenceData& ref) {
    std::vector<BenchmarkRow> rows;
    const uint64_t N = static_cast<uint64_t>(cfg.width) * cfg.height * cfg.depth;
    const uint64_t imgFloats = static_cast<uint64_t>(cfg.renderWidth) * cfg.renderHeight * 4;

    float* d_decPlanes = nullptr;
    uint8_t* d_decRgba8 = nullptr;
    float* d_renderImg = nullptr;
    ZFP_CUDA_CHECK(cudaMalloc(&d_decPlanes, N * 4 * sizeof(float)));
    ZFP_CUDA_CHECK(cudaMalloc(&d_decRgba8, N * 4));
    ZFP_CUDA_CHECK(cudaMalloc(&d_renderImg, imgFloats * sizeof(float)));

    cudaEvent_t evStart, evStop;
    ZFP_CUDA_CHECK(cudaEventCreate(&evStart));
    ZFP_CUDA_CHECK(cudaEventCreate(&evStop));

    // -----------------------------------------------------------------------
    // 1. ZFP CUDA 4-Channel RGBA (4 independent 3D float planes)
    //    Target rates per channel: 4.0, 2.0, 1.0, 0.5, 0.25 bpp/ch
    //    (With 64-bit bitstream word, ZFP 3D min rate is 1.0 bpp/ch = 4.0 bpp RGBA)
    // -----------------------------------------------------------------------
    const double rgbaPerChTargets[] = { 2.0, 1.0, 0.5, 0.25 };
    std::set<int> seenRatesMilli;

    for (double targetRate : rgbaPerChTargets) {
        zfp_stream* zfp = zfp_stream_open(nullptr);
        double actualPerCh = zfp_stream_set_rate(zfp, targetRate, zfp_type_float, 3, zfp_false);
        if (!zfp_stream_set_execution(zfp, zfp_exec_cuda)) {
            zfp_stream_close(zfp);
            throw std::runtime_error("zfp_stream_set_execution(zfp_exec_cuda) failed");
        }

        int rateKey = static_cast<int>(std::round(actualPerCh * 1000.0));
        if (seenRatesMilli.count(rateKey)) {
            zfp_stream_close(zfp);
            continue;
        }
        seenRatesMilli.insert(rateKey);

        zfp_field* probeField = zfp_field_3d(ref.d_rgbaF32, zfp_type_float, cfg.width, cfg.height, cfg.depth);
        size_t maxBufBytes = zfp_stream_maximum_size(zfp, probeField);
        zfp_field_free(probeField);

        void* d_compBuf[4] = { nullptr, nullptr, nullptr, nullptr };
        bitstream* streams[4] = { nullptr, nullptr, nullptr, nullptr };
        zfp_field* srcFields[4] = { nullptr, nullptr, nullptr, nullptr };
        zfp_field* dstFields[4] = { nullptr, nullptr, nullptr, nullptr };

        for (int c = 0; c < 4; ++c) {
            ZFP_CUDA_CHECK(cudaMalloc(&d_compBuf[c], maxBufBytes));
            streams[c] = stream_open(d_compBuf[c], maxBufBytes);
            srcFields[c] = zfp_field_3d(ref.d_rgbaF32 + c * N, zfp_type_float, cfg.width, cfg.height, cfg.depth);
            dstFields[c] = zfp_field_3d(d_decPlanes + c * N, zfp_type_float, cfg.width, cfg.height, cfg.depth);
        }

        // Warmup encode
        size_t compBytesTotal = 0;
        for (uint32_t it = 0; it < cfg.warmupIters; ++it) {
            compBytesTotal = 0;
            for (int c = 0; c < 4; ++c) {
                zfp_stream_set_bit_stream(zfp, streams[c]);
                zfp_stream_rewind(zfp);
                compBytesTotal += zfp_compress(zfp, srcFields[c]);
            }
        }
        ZFP_CUDA_CHECK(cudaDeviceSynchronize());

        // Measure encode
        ZFP_CUDA_CHECK(cudaEventRecord(evStart));
        for (uint32_t it = 0; it < cfg.measureIters; ++it) {
            for (int c = 0; c < 4; ++c) {
                zfp_stream_set_bit_stream(zfp, streams[c]);
                zfp_stream_rewind(zfp);
                zfp_compress(zfp, srcFields[c]);
            }
        }
        ZFP_CUDA_CHECK(cudaEventRecord(evStop));
        ZFP_CUDA_CHECK(cudaEventSynchronize(evStop));
        float encMsTotal = 0.0f;
        ZFP_CUDA_CHECK(cudaEventElapsedTime(&encMsTotal, evStart, evStop));
        double encMs = encMsTotal / static_cast<double>(cfg.measureIters);

        // Warmup decode
        for (uint32_t it = 0; it < cfg.warmupIters; ++it) {
            for (int c = 0; c < 4; ++c) {
                zfp_stream_set_bit_stream(zfp, streams[c]);
                zfp_stream_rewind(zfp);
                zfp_decompress(zfp, dstFields[c]);
            }
        }
        ZFP_CUDA_CHECK(cudaDeviceSynchronize());

        // Measure decode (including packing 4 planes -> RGBA8 for HW Texture3D render)
        ZFP_CUDA_CHECK(cudaEventRecord(evStart));
        for (uint32_t it = 0; it < cfg.measureIters; ++it) {
            for (int c = 0; c < 4; ++c) {
                zfp_stream_set_bit_stream(zfp, streams[c]);
                zfp_stream_rewind(zfp);
                zfp_decompress(zfp, dstFields[c]);
            }
            PackFloatPlanesToRgba8(d_decPlanes, d_decRgba8, N);
        }
        ZFP_CUDA_CHECK(cudaEventRecord(evStop));
        ZFP_CUDA_CHECK(cudaEventSynchronize(evStop));
        float decMsTotal = 0.0f;
        ZFP_CUDA_CHECK(cudaEventElapsedTime(&decMsTotal, evStart, evStop));
        double decMs = decMsTotal / static_cast<double>(cfg.measureIters);

        double renderMs = RenderRgba8VolumeTex3D(cfg, d_decRgba8, d_renderImg, cfg.warmupIters, cfg.measureIters);
        QualityStats qs = EvaluateFloatPlanesQuality(ref, d_decPlanes, d_renderImg);

        if (!cfg.dumpDir.empty() && (std::abs(actualPerCh * 4.0 - 1.0) < 0.05 || std::abs(actualPerCh * 4.0 - 2.0) < 0.05)) {
            std::vector<float> h_img(imgFloats);
            ZFP_CUDA_CHECK(cudaMemcpy(h_img.data(), d_renderImg, imgFloats * sizeof(float), cudaMemcpyDeviceToHost));
            std::string prefix = cfg.datasetName.empty() ? "" : (cfg.datasetName + "_");
            std::string tag = (std::abs(actualPerCh * 4.0 - 1.0) < 0.05) ? "zfp_1bpp_render.f32" : "zfp_2bpp_render.f32";
            std::ofstream ofs(cfg.dumpDir + "/" + prefix + tag, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(h_img.data()), h_img.size() * sizeof(float));
        }

        double totalBpp = actualPerCh * 4.0;
        std::ostringstream modeName;
        modeName << "ZFP_CUDA_RGBA_" << std::fixed << std::setprecision(1) << totalBpp << "bpp";

        BenchmarkRow row{};
        row.category = "ZFP_CUDA";
        row.mode = modeName.str();
        row.channels = "RGBA (4ch)";
        row.decodeMethod = "SW -> HW Tex3D";
        std::ostringstream note;
        note << std::fixed << std::setprecision(2) << actualPerCh << " bpp/ch x4 planes (4^3 fixed-rate)";
        row.notes = note.str();
        row.width = cfg.width; row.height = cfg.height; row.depth = cfg.depth;
        row.genMs = ref.genMs;
        row.encodeMs = encMs;
        row.decodeMs = decMs;
        row.renderMs = renderMs;
        row.codecTotalMs = encMs + decMs;
        row.gpuFrameMs = ref.genMs + encMs + decMs + renderMs;
        row.originalBytes = N * 4; // RGBA8 baseline (64 MiB)
        row.compressedBytes = static_cast<uint64_t>(compBytesTotal);
        row.compressionRatio = static_cast<double>(row.originalBytes) / static_cast<double>(row.compressedBytes);
        row.bitsPerVoxel = static_cast<double>(row.compressedBytes) * 8.0 / static_cast<double>(N);
        row.activeVoxelRatio = ref.activeVoxelRatio;
        row.quality = qs;
        rows.push_back(row);

        for (int c = 0; c < 4; ++c) {
            zfp_field_free(srcFields[c]);
            zfp_field_free(dstFields[c]);
            stream_close(streams[c]);
            ZFP_CUDA_CHECK(cudaFree(d_compBuf[c]));
        }
        zfp_stream_close(zfp);
    }

    // -----------------------------------------------------------------------
    // 2. ZFP CUDA 1-Channel Density only (alpha plane)
    // -----------------------------------------------------------------------
    const double densityTargets[] = { 4.0, 2.0, 1.0 };
    std::set<int> seenDensRates;

    for (double targetRate : densityTargets) {
        zfp_stream* zfp = zfp_stream_open(nullptr);
        double actualRate = zfp_stream_set_rate(zfp, targetRate, zfp_type_float, 3, zfp_false);
        zfp_stream_set_execution(zfp, zfp_exec_cuda);

        int rateKey = static_cast<int>(std::round(actualRate * 1000.0));
        if (seenDensRates.count(rateKey)) {
            zfp_stream_close(zfp);
            continue;
        }
        seenDensRates.insert(rateKey);

        zfp_field* srcField = zfp_field_3d(ref.d_rgbaF32 + 3 * N, zfp_type_float, cfg.width, cfg.height, cfg.depth);
        zfp_field* dstField = zfp_field_3d(d_decPlanes + 3 * N, zfp_type_float, cfg.width, cfg.height, cfg.depth);
        size_t maxBufBytes = zfp_stream_maximum_size(zfp, srcField);

        void* d_compBuf = nullptr;
        ZFP_CUDA_CHECK(cudaMalloc(&d_compBuf, maxBufBytes));
        bitstream* stream = stream_open(d_compBuf, maxBufBytes);
        zfp_stream_set_bit_stream(zfp, stream);

        size_t compBytes = 0;
        for (uint32_t it = 0; it < cfg.warmupIters; ++it) {
            zfp_stream_rewind(zfp);
            compBytes = zfp_compress(zfp, srcField);
        }
        ZFP_CUDA_CHECK(cudaDeviceSynchronize());

        ZFP_CUDA_CHECK(cudaEventRecord(evStart));
        for (uint32_t it = 0; it < cfg.measureIters; ++it) {
            zfp_stream_rewind(zfp);
            zfp_compress(zfp, srcField);
        }
        ZFP_CUDA_CHECK(cudaEventRecord(evStop));
        ZFP_CUDA_CHECK(cudaEventSynchronize(evStop));
        float encMsTotal = 0.0f;
        ZFP_CUDA_CHECK(cudaEventElapsedTime(&encMsTotal, evStart, evStop));
        double encMs = encMsTotal / static_cast<double>(cfg.measureIters);

        for (uint32_t it = 0; it < cfg.warmupIters; ++it) {
            zfp_stream_rewind(zfp);
            zfp_decompress(zfp, dstField);
        }
        ZFP_CUDA_CHECK(cudaDeviceSynchronize());

        ZFP_CUDA_CHECK(cudaEventRecord(evStart));
        for (uint32_t it = 0; it < cfg.measureIters; ++it) {
            zfp_stream_rewind(zfp);
            zfp_decompress(zfp, dstField);
        }
        ZFP_CUDA_CHECK(cudaEventRecord(evStop));
        ZFP_CUDA_CHECK(cudaEventSynchronize(evStop));
        float decMsTotal = 0.0f;
        ZFP_CUDA_CHECK(cudaEventElapsedTime(&decMsTotal, evStart, evStop));
        double decMs = decMsTotal / static_cast<double>(cfg.measureIters);

        double renderMs = RenderDensityVolumeTex3D(cfg, d_decPlanes + 3 * N, ref.d_rgba8, d_renderImg, cfg.warmupIters, cfg.measureIters);
        QualityStats qs = EvaluateDensityQuality(ref, d_decPlanes + 3 * N, d_renderImg);

        std::ostringstream modeName;
        modeName << "ZFP_CUDA_Density_" << std::fixed << std::setprecision(1) << actualRate << "bpp";

        BenchmarkRow row{};
        row.category = "ZFP_CUDA";
        row.mode = modeName.str();
        row.channels = "Density (1ch)";
        row.decodeMethod = "SW -> HW Tex3D";
        std::ostringstream note;
        note << "1ch float32 (ratio vs 8-bit density; " << std::fixed << std::setprecision(1)
             << (32.0 / actualRate) << ":1 vs FP32)";
        row.notes = note.str();
        row.width = cfg.width; row.height = cfg.height; row.depth = cfg.depth;
        row.genMs = ref.genMs;
        row.encodeMs = encMs;
        row.decodeMs = decMs;
        row.renderMs = renderMs;
        row.codecTotalMs = encMs + decMs;
        row.gpuFrameMs = ref.genMs + encMs + decMs + renderMs;
        row.originalBytes = N * 1; // 8-bit UNORM density baseline (16 MiB)
        row.compressedBytes = static_cast<uint64_t>(compBytes);
        row.compressionRatio = static_cast<double>(row.originalBytes) / static_cast<double>(row.compressedBytes);
        row.bitsPerVoxel = static_cast<double>(row.compressedBytes) * 8.0 / static_cast<double>(N);
        row.activeVoxelRatio = ref.activeVoxelRatio;
        row.quality = qs;
        rows.push_back(row);

        zfp_field_free(srcField);
        zfp_field_free(dstField);
        stream_close(stream);
        ZFP_CUDA_CHECK(cudaFree(d_compBuf));
        zfp_stream_close(zfp);
    }

    ZFP_CUDA_CHECK(cudaEventDestroy(evStart));
    ZFP_CUDA_CHECK(cudaEventDestroy(evStop));
    ZFP_CUDA_CHECK(cudaFree(d_decPlanes));
    ZFP_CUDA_CHECK(cudaFree(d_decRgba8));
    ZFP_CUDA_CHECK(cudaFree(d_renderImg));
    return rows;
}

} // namespace extbench
