#include "CommonBench.h"

#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <chrono>
#include <ctime>
#include <cstring>
#include <filesystem>

namespace {

std::string MakeTimestamp() {
    auto now = std::chrono::system_clock::now();
    std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tmVal{};
    localtime_s(&tmVal, &tt);
    std::ostringstream oss;
    oss << std::put_time(&tmVal, "%Y%m%d_%H%M%S");
    return oss.str();
}

std::string FmtOpt(double v, int prec = 4) {
    if (v < 0.0 || std::isnan(v)) return "";
    if (std::isinf(v)) return "Infinity";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

void PrintRow(const extbench::BenchmarkRow& r) {
    std::cout << std::left << std::setw(28) << r.mode
              << std::setw(14) << r.channels
              << std::setw(18) << r.decodeMethod
              << std::right
              << std::setw(9) << std::fixed << std::setprecision(2) << r.compressionRatio << ":1"
              << std::setw(8) << std::fixed << std::setprecision(2) << r.bitsPerVoxel << "b"
              << std::setw(10) << (r.encodeMs >= 0 ? FmtOpt(r.encodeMs, 3) : "N/A")
              << std::setw(10) << (r.decodeMs >= 0 ? FmtOpt(r.decodeMs, 3) : "N/A")
              << std::setw(10) << (r.renderMs >= 0 ? FmtOpt(r.renderMs, 3) : "N/A")
              << std::setw(10) << (std::isinf(r.quality.psnr) ? "Inf" : FmtOpt(r.quality.psnr, 2))
              << std::setw(10) << (std::isinf(r.quality.densityPsnr) ? "Inf" : FmtOpt(r.quality.densityPsnr, 2))
              << std::setw(10) << (std::isinf(r.quality.renderImagePsnr) ? "Inf" : FmtOpt(r.quality.renderImagePsnr, 2))
              << "\n";
}

void WriteCsv(const std::string& path, const std::string& patternName, const std::vector<extbench::BenchmarkRow>& rows) {
    std::ofstream ofs(path);
    ofs << "Pattern,Category,Mode,Channels,DecodeMethod,Width,Height,Depth,"
        << "Gen_ms,Encode_ms,Decode_ms,Render_ms,CodecTotal_ms,GPUFrame_ms,"
        << "OriginalBytes,CompressedBytes,CompressionRatio,BitsPerVoxel,ActiveVoxelRatio,"
        << "PSNR,DensityPSNR,NonEmptyPSNR,RenderImagePSNR,RMSE,DensityRMSE,Notes\n";
    for (const auto& r : rows) {
        ofs << patternName << ","
            << r.category << ","
            << r.mode << ","
            << r.channels << ","
            << r.decodeMethod << ","
            << r.width << "," << r.height << "," << r.depth << ","
            << FmtOpt(r.genMs) << ","
            << FmtOpt(r.encodeMs) << ","
            << FmtOpt(r.decodeMs) << ","
            << FmtOpt(r.renderMs) << ","
            << FmtOpt(r.codecTotalMs) << ","
            << FmtOpt(r.gpuFrameMs) << ","
            << r.originalBytes << ","
            << r.compressedBytes << ","
            << std::fixed << std::setprecision(4) << r.compressionRatio << ","
            << std::fixed << std::setprecision(4) << r.bitsPerVoxel << ","
            << std::fixed << std::setprecision(4) << r.activeVoxelRatio << ","
            << FmtOpt(r.quality.psnr) << ","
            << FmtOpt(r.quality.densityPsnr) << ","
            << FmtOpt(r.quality.nonEmptyPsnr) << ","
            << FmtOpt(r.quality.renderImagePsnr) << ","
            << FmtOpt(r.quality.rmse, 6) << ","
            << FmtOpt(r.quality.densityRmse, 6) << ","
            << "\"" << r.notes << "\"\n";
    }
}

} // anonymous namespace

int main(int argc, char** argv) {
    try {
        extbench::BenchConfig cfg{};
        std::string outDir = "benchmark_results";
        bool skipAstc = false;
        bool skipZfp = false;
        bool skipNvdb = false;

        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--res") == 0 && i + 1 < argc) {
                uint32_t r = static_cast<uint32_t>(std::atoi(argv[++i]));
                cfg.width = cfg.height = cfg.depth = r;
            } else if (std::strcmp(argv[i], "--pattern") == 0 && i + 1 < argc) {
                cfg.pattern = static_cast<uint32_t>(std::atoi(argv[++i]));
            } else if (std::strcmp(argv[i], "--output") == 0 && i + 1 < argc) {
                outDir = argv[++i];
            } else if (std::strcmp(argv[i], "--skip-astc") == 0) {
                skipAstc = true;
            } else if (std::strcmp(argv[i], "--skip-zfp") == 0) {
                skipZfp = true;
            } else if (std::strcmp(argv[i], "--skip-nanovdb") == 0) {
                skipNvdb = true;
            } else if (std::strcmp(argv[i], "--raw-volume") == 0 && i + 1 < argc) {
                cfg.rawVolumePath = argv[++i];
            } else if (std::strcmp(argv[i], "--name") == 0 && i + 1 < argc) {
                cfg.datasetName = argv[++i];
            } else if (std::strcmp(argv[i], "--dump-renders") == 0 && i + 1 < argc) {
                cfg.dumpDir = argv[++i];
                cfg.camYaw = 0.45f;
                cfg.camPitch = 0.22f;
                cfg.camDistance = 1.65f;
                cfg.densityScale = 6.5f;
                cfg.bgColor[0] = 0.03f;
                cfg.bgColor[1] = 0.04f;
                cfg.bgColor[2] = 0.06f;
            } else if (std::strcmp(argv[i], "--dump-twitter") == 0 && i + 1 < argc) {
                cfg.dumpDir = argv[++i];
                cfg.camYaw = 0.55f;
                cfg.camPitch = 0.30f;
                cfg.camDistance = 1.75f;
                cfg.densityScale = 4.5f;
                cfg.bgColor[0] = 0.025f;
                cfg.bgColor[1] = 0.032f;
                cfg.bgColor[2] = 0.048f;
                skipAstc = true;
                skipNvdb = true;
            }
        }

        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, 0);
        int runtimeVer = 0;
        cudaRuntimeGetVersion(&runtimeVer);
        const std::string patName = !cfg.datasetName.empty()
            ? cfg.datasetName
            : ((cfg.pattern == 0) ? "Animated Smoke" : "Moving Spheres");

        std::cout << "=== External Volume Compression Benchmark ===\n";
        std::cout << "GPU: " << prop.name << " (SM " << prop.major << "." << prop.minor
                  << ", CUDA Runtime " << (runtimeVer / 1000) << "." << ((runtimeVer % 1000) / 10) << ")\n";
        std::cout << "Volume: " << cfg.width << "x" << cfg.height << "x" << cfg.depth
                  << " | Pattern: " << patName << " | Render: " << cfg.renderWidth << "x" << cfg.renderHeight << "\n\n";

        extbench::ReferenceData ref{};
        extbench::InitReferenceData(cfg, ref);
        if (!cfg.dumpDir.empty()) {
            std::filesystem::create_directories(cfg.dumpDir);
            uint64_t imgFloats = static_cast<uint64_t>(cfg.renderWidth) * cfg.renderHeight * 4;
            std::vector<float> h_ref(imgFloats);
            cudaMemcpy(h_ref.data(), ref.d_refRender, imgFloats * sizeof(float), cudaMemcpyDeviceToHost);
            std::string prefix = cfg.datasetName.empty() ? "" : (cfg.datasetName + "_");
            std::ofstream ofs(cfg.dumpDir + "/" + prefix + "cuda_orig_render.f32", std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(h_ref.data()), h_ref.size() * sizeof(float));
        }
        std::cout << "Reference generated in " << std::fixed << std::setprecision(3) << ref.genMs
                  << " ms | Active voxels (alpha>0): " << std::setprecision(2) << (ref.activeVoxelRatio * 100.0)
                  << "% | CUDA HW Tex3D Baseline Render: " << std::setprecision(3) << ref.baselineRenderMs << " ms\n\n";

        std::vector<extbench::BenchmarkRow> allRows;

        // CUDA Baseline row
        {
            uint64_t N = static_cast<uint64_t>(cfg.width) * cfg.height * cfg.depth;
            extbench::BenchmarkRow base{};
            base.category = "Baseline";
            base.mode = "CUDA_Baseline_Tex3D";
            base.channels = "RGBA (4ch)";
            base.decodeMethod = "HW Tex3D";
            base.notes = "Calibrated CUDA HW Texture3D baseline (same volume & raymarcher as D3D12 M0)";
            base.width = cfg.width; base.height = cfg.height; base.depth = cfg.depth;
            base.genMs = ref.genMs;
            base.encodeMs = -1.0;
            base.decodeMs = -1.0;
            base.renderMs = ref.baselineRenderMs;
            base.codecTotalMs = 0.0;
            base.gpuFrameMs = ref.genMs + ref.baselineRenderMs;
            base.originalBytes = N * 4;
            base.compressedBytes = N * 4;
            base.compressionRatio = 1.0;
            base.bitsPerVoxel = 32.0;
            base.activeVoxelRatio = ref.activeVoxelRatio;
            allRows.push_back(base);
        }

        if (!skipZfp) {
            std::cout << "[1/3] Running ZFP CUDA 3D benchmarks...\n";
            auto zfpRows = extbench::RunZfpBenchmarks(cfg, ref);
            allRows.insert(allRows.end(), zfpRows.begin(), zfpRows.end());
        }
        if (!skipNvdb) {
            std::cout << "[2/3] Running NanoVDB CUDA benchmarks...\n";
            auto nvdbRows = extbench::RunNanoVdbBenchmarks(cfg, ref);
            allRows.insert(allRows.end(), nvdbRows.begin(), nvdbRows.end());
        }
        if (!skipAstc) {
            std::cout << "[3/3] Running ASTC 3D AVX2 benchmarks...\n";
            auto astcRows = extbench::RunAstcBenchmarks(cfg, ref);
            allRows.insert(allRows.end(), astcRows.begin(), astcRows.end());
        }

        std::cout << "\n";
        std::cout << std::left << std::setw(28) << "Mode"
                  << std::setw(14) << "Channels"
                  << std::setw(18) << "Decode"
                  << std::right
                  << std::setw(11) << "Ratio"
                  << std::setw(9) << "BPP"
                  << std::setw(10) << "Enc(ms)"
                  << std::setw(10) << "Dec(ms)"
                  << std::setw(10) << "Rnd(ms)"
                  << std::setw(10) << "PSNR"
                  << std::setw(10) << "DensPSNR"
                  << std::setw(10) << "ImgPSNR"
                  << "\n";
        std::cout << std::string(140, '-') << "\n";
        for (const auto& r : allRows) {
            PrintRow(r);
        }

        std::filesystem::create_directories(outDir);
        std::string fileTag = !cfg.datasetName.empty()
            ? ("opendatas_" + cfg.datasetName)
            : (cfg.pattern == 0 ? "smoke_" + MakeTimestamp() : "spheres_" + MakeTimestamp());
        std::string csvPath = outDir + "/external_comparison_" + fileTag + ".csv";
        WriteCsv(csvPath, patName, allRows);
        std::cout << "\nSaved CSV: " << csvPath << "\n";

        extbench::FreeReferenceData(ref);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
