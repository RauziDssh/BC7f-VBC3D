#include "Application.h"
#include <iostream>
#include <cstring>

int main(int argc, char** argv) {
    rvc::LaunchOptions opts{};

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--headless-smoke") == 0) {
            opts.headlessSmoke = true;
        } else if (std::strcmp(argv[i], "--headless-benchmark") == 0) {
            opts.headlessBenchmark = true;
        } else if (std::strcmp(argv[i], "--no-debug-layer") == 0) {
            opts.enableDebugLayer = false;
        } else if (std::strcmp(argv[i], "--both-sw-direct") == 0) {
            opts.benchBothSwAndDirect = true;
        } else if (std::strcmp(argv[i], "--res") == 0 && i + 1 < argc) {
            opts.initialResolution = static_cast<uint32_t>(std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc) {
            opts.smokeFrames = static_cast<uint32_t>(std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            opts.benchWarmup = static_cast<uint32_t>(std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--measure") == 0 && i + 1 < argc) {
            opts.benchMeasure = static_cast<uint32_t>(std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--only-m12") == 0) {
            opts.onlyM12 = true;
        } else if (std::strcmp(argv[i], "--adaptive-rmse") == 0 && i + 1 < argc) {
            opts.adaptiveRmseOverride = static_cast<float>(std::atof(argv[++i]));
        } else if (std::strcmp(argv[i], "--capture-showcase") == 0 && i + 1 < argc) {
            opts.captureShowcaseDir = argv[++i];
        } else if (std::strcmp(argv[i], "--benchmark-2048") == 0) {
            opts.benchmark2048 = true;
        } else if (std::strcmp(argv[i], "--benchmark-opt") == 0) {
            opts.benchmarkOpt = true;
        } else if (std::strcmp(argv[i], "--benchmark-raw") == 0 && i + 3 < argc) {
            opts.rawVolumePath = argv[++i];
            opts.rawDatasetName = argv[++i];
            opts.rawDumpDir = argv[++i];
        }
    }

    try {
        rvc::Application app;
        return app.Run(GetModuleHandleW(nullptr), opts);
    } catch (const std::exception& e) {
        std::cerr << "Fatal exception: " << e.what() << "\n";
        if (!opts.headlessSmoke && !opts.headlessBenchmark && !opts.benchmarkOpt && !opts.benchmark2048) {
            MessageBoxA(nullptr, e.what(), "RealtimeVolumeCompression Error", MB_OK | MB_ICONERROR);
        }
        return 1;
    }
}
