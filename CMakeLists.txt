cmake_minimum_required(VERSION 3.22)
project(RealtimeVolumeCompression LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT WIN32)
    message(FATAL_ERROR "RealtimeVolumeCompression requires Windows with Direct3D 12.")
endif()

find_program(DXC_EXECUTABLE
    NAMES dxc dxc.exe
    HINTS
        "C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64"
        "C:/Program Files (x86)/Windows Kits/10/bin/10.0.22621.0/x64"
        "C:/Program Files (x86)/Windows Kits/10/bin/10.0.19041.0/x64"
        "$ENV{WindowsSdkDir}bin/$ENV{WindowsSDKVersion}/x64"
)
if(NOT DXC_EXECUTABLE)
    message(FATAL_ERROR "Could not find dxc.exe. Please install Windows 10/11 SDK.")
endif()
message(STATUS "Using DXC: ${DXC_EXECUTABLE}")

# Dear ImGui static library
set(IMGUI_DIR "${CMAKE_SOURCE_DIR}/external/imgui")
add_library(imgui STATIC
    "${IMGUI_DIR}/imgui.cpp"
    "${IMGUI_DIR}/imgui_draw.cpp"
    "${IMGUI_DIR}/imgui_tables.cpp"
    "${IMGUI_DIR}/imgui_widgets.cpp"
    "${IMGUI_DIR}/backends/imgui_impl_win32.cpp"
    "${IMGUI_DIR}/backends/imgui_impl_dx12.cpp"
)
target_include_directories(imgui PUBLIC "${IMGUI_DIR}" "${IMGUI_DIR}/backends")
target_compile_definitions(imgui PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_link_libraries(imgui PUBLIC d3d12 dxgi)

# Core engine library
add_library(rvc_core STATIC
    src/DX12Context.cpp
    src/MemoryTracker.cpp
    src/GPUProfiler.cpp
    src/ResourceManager.cpp
    src/VolumeGenerator.cpp
    src/BC7Encoder.cpp
    src/BC7Decoder.cpp
    src/VBC3DEncoder.cpp
    src/VBC3DDecoder.cpp
    src/VBC3DLowBitCodec.cpp
    src/ControlGridCodec.cpp
    src/AdaptiveVBC3DCodec.cpp
    src/CompressionManager.cpp
    src/VolumeRenderer.cpp
    src/QualityEvaluator.cpp
    src/BenchmarkRunner.cpp
)
target_include_directories(rvc_core PUBLIC "${CMAKE_SOURCE_DIR}/src")
target_compile_definitions(rvc_core PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE)
if(MSVC)
    target_compile_options(rvc_core PRIVATE /W4 /permissive- /Zc:__cplusplus /utf-8)
endif()
target_link_libraries(rvc_core PUBLIC d3d12 dxgi dxguid)

# Shader compilation via DXC (SM 6.6)
set(SHADER_SRC_DIR "${CMAKE_SOURCE_DIR}/shaders")
set(SHADER_OUT_DIR "${CMAKE_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY "${SHADER_OUT_DIR}")

set(COMPILED_SHADERS "")

function(add_hlsl_shader SOURCE_FILE ENTRY_POINT TARGET_PROFILE OUTPUT_NAME)
    set(EXTRA_DEFINES ${ARGN})
    set(SRC_PATH "${SHADER_SRC_DIR}/${SOURCE_FILE}")
    set(OUT_PATH "${SHADER_OUT_DIR}/${OUTPUT_NAME}.cso")
    set(DEFINE_ARGS "")
    foreach(DEF ${EXTRA_DEFINES})
        if("${DEF}" STREQUAL "-enable-16bit-types")
            list(APPEND DEFINE_ARGS "-enable-16bit-types")
        else()
            list(APPEND DEFINE_ARGS "-D" "${DEF}")
        endif()
    endforeach()

    add_custom_command(
        OUTPUT "${OUT_PATH}"
        COMMAND "${DXC_EXECUTABLE}"
            -T ${TARGET_PROFILE}
            -E ${ENTRY_POINT}
            -HV 2021
            -O3
            -I "${SHADER_SRC_DIR}"
            ${DEFINE_ARGS}
            -Fo "${OUT_PATH}"
            "${SRC_PATH}"
        DEPENDS
            "${SRC_PATH}"
            "${SHADER_SRC_DIR}/BC7Tables.hlsli"
            "${SHADER_SRC_DIR}/VBC3DCommon.hlsli"
            "${SHADER_SRC_DIR}/VBC3DExtCommon.hlsli"
            "${SHADER_SRC_DIR}/VBC3DOptCommon.hlsli"
            "${SHADER_SRC_DIR}/VolumeGenerateCommon.hlsli"
            "${SHADER_SRC_DIR}/VolumeSampling.hlsli"
        COMMENT "Compiling HLSL ${SOURCE_FILE} (${ENTRY_POINT} -> ${OUTPUT_NAME}.cso)"
        VERBATIM
    )
    list(APPEND COMPILED_SHADERS "${OUT_PATH}")
    set(COMPILED_SHADERS "${COMPILED_SHADERS}" PARENT_SCOPE)
endfunction()

# Volume generation
add_hlsl_shader(VolumeGenerate.hlsl GenerateVolumeCS cs_6_6 VolumeGenerate_CS)

# BC7 analytical encoder, footprint packer, software decoder
add_hlsl_shader(BC7AnalyticalEncode.hlsl EncodeVolumeSliceCS cs_6_6 BC7AnalyticalEncode_CS)
add_hlsl_shader(BC7AnalyticalEncode.hlsl EncodeVolumeSliceCS cs_6_6 BC7AnalyticalEncodeFast_CS "OPT=1")
add_hlsl_shader(BC7PackFootprint.hlsl PackFootprintCS cs_6_6 BC7PackFootprint_CS)
add_hlsl_shader(BC7Decode.hlsl DecodeBC7VolumeCS cs_6_6 BC7Decode_CS)

# VBC3D 3-bit encoder & decoder (M3/M4/M5)
add_hlsl_shader(VBC3DEncode.hlsl EncodeVBC3DCS cs_6_6 VBC3DEncode_CS)
add_hlsl_shader(VBC3DDecode.hlsl DecodeVBC3DCS cs_6_6 VBC3DDecode_CS)

# VBC3D 2-bit / 1-bit encoder & decoder (M6/M7)
add_hlsl_shader(VBC3DLowBitEncode.hlsl EncodeLowBitVBC3DCS cs_6_6 VBC3DLowBitEncode_CS)
add_hlsl_shader(VBC3DLowBitDecode.hlsl DecodeLowBitVBC3DCS cs_6_6 VBC3DLowBitDecode_CS)

# Control Grid encoder & decoder (M8/M9/M10/M11) — E0 preserved untouched
add_hlsl_shader(ControlGridEncode.hlsl EncodeControlGridCS cs_6_6 ControlGridEncode_CS)
add_hlsl_shader(ControlGridDecode.hlsl DecodeControlGridCS cs_6_6 ControlGridDecode_CS)

# Control Grid Optimized Encoders (E1-E6, E8 Temporal, E10 Fused Generate+Encode)
# General A/B variants (tree/wave/P1-diag/E2-isolation)
add_hlsl_shader(ControlGridEncodeOpt.hlsl EncodeControlGridOptCS cs_6_6 CGOpt_4_2_64_CS  "OPT_B=4" "OPT_G=2" "OPT_THREADS=64" "OPT_FP16=0" "OPT_FAST_ONLY=0")
add_hlsl_shader(ControlGridEncodeOpt.hlsl EncodeControlGridOptCS cs_6_6 CGOpt_8_2_64_CS  "OPT_B=8" "OPT_G=2" "OPT_THREADS=64" "OPT_FP16=0" "OPT_FAST_ONLY=0")
add_hlsl_shader(ControlGridEncodeOpt.hlsl EncodeControlGridOptCS cs_6_6 CGOpt_8_3_64_CS  "OPT_B=8" "OPT_G=3" "OPT_THREADS=64" "OPT_FP16=0" "OPT_FAST_ONLY=0")
add_hlsl_shader(ControlGridEncodeOpt.hlsl EncodeControlGridOptCS cs_6_6 CGOpt_8_4_64_CS  "OPT_B=8" "OPT_G=4" "OPT_THREADS=64" "OPT_FP16=0" "OPT_FAST_ONLY=0")

# Fast Wave-only specialized permutations (thread count sweep 1TPB/32/64/128/256 + native FP16)
add_hlsl_shader(ControlGridEncodeOpt.hlsl EncodeControlGridOptCS cs_6_6 CGOptFast_4_2_1TPB_CS       "OPT_B=4" "OPT_G=2" "OPT_M8_1TPB=1" "OPT_FP16=0" "OPT_FAST_ONLY=1")
add_hlsl_shader(ControlGridEncodeOpt.hlsl EncodeControlGridOptCS cs_6_6 CGOptFast_4_2_1TPB_FP16_CS  "OPT_B=4" "OPT_G=2" "OPT_M8_1TPB=1" "OPT_FP16=1" "OPT_FAST_ONLY=1" "-enable-16bit-types")
add_hlsl_shader(ControlGridEncodeOpt.hlsl EncodeControlGridOptCS cs_6_6 CGOptFast_4_2_32_CS         "OPT_B=4" "OPT_G=2" "OPT_THREADS=32"  "OPT_FP16=0" "OPT_FAST_ONLY=1")
add_hlsl_shader(ControlGridEncodeOpt.hlsl EncodeControlGridOptCS cs_6_6 CGOptFast_4_2_64_CS         "OPT_B=4" "OPT_G=2" "OPT_THREADS=64"  "OPT_FP16=0" "OPT_FAST_ONLY=1")

add_hlsl_shader(ControlGridEncodeOpt.hlsl EncodeControlGridOptCS cs_6_6 CGOptFast_8_2_1TPB_CS       "OPT_B=8" "OPT_G=2" "OPT_M8_1TPB=1"   "OPT_FP16=0" "OPT_FAST_ONLY=1")
add_hlsl_shader(ControlGridEncodeOpt.hlsl EncodeControlGridOptCS cs_6_6 CGOptFast_8_2_32_CS         "OPT_B=8" "OPT_G=2" "OPT_THREADS=32"  "OPT_FP16=0" "OPT_FAST_ONLY=1")
add_hlsl_shader(ControlGridEncodeOpt.hlsl EncodeControlGridOptCS cs_6_6 CGOptFast_8_2_64_CS         "OPT_B=8" "OPT_G=2" "OPT_THREADS=64"  "OPT_FP16=0" "OPT_FAST_ONLY=1")
add_hlsl_shader(ControlGridEncodeOpt.hlsl EncodeControlGridOptCS cs_6_6 CGOptFast_8_2_128_CS        "OPT_B=8" "OPT_G=2" "OPT_THREADS=128" "OPT_FP16=0" "OPT_FAST_ONLY=1")
add_hlsl_shader(ControlGridEncodeOpt.hlsl EncodeControlGridOptCS cs_6_6 CGOptFast_8_2_256_CS        "OPT_B=8" "OPT_G=2" "OPT_THREADS=256" "OPT_FP16=0" "OPT_FAST_ONLY=1")
add_hlsl_shader(ControlGridEncodeOpt.hlsl EncodeControlGridOptCS cs_6_6 CGOptFast_8_2_32_FP16_CS    "OPT_B=8" "OPT_G=2" "OPT_THREADS=32"  "OPT_FP16=1" "OPT_FAST_ONLY=1" "-enable-16bit-types")

add_hlsl_shader(ControlGridEncodeOpt.hlsl EncodeControlGridOptCS cs_6_6 CGOptFast_8_3_32_CS         "OPT_B=8" "OPT_G=3" "OPT_THREADS=32"  "OPT_FP16=0" "OPT_FAST_ONLY=1")
add_hlsl_shader(ControlGridEncodeOpt.hlsl EncodeControlGridOptCS cs_6_6 CGOptFast_8_3_64_CS         "OPT_B=8" "OPT_G=3" "OPT_THREADS=64"  "OPT_FP16=0" "OPT_FAST_ONLY=1")
add_hlsl_shader(ControlGridEncodeOpt.hlsl EncodeControlGridOptCS cs_6_6 CGOptFast_8_3_128_CS        "OPT_B=8" "OPT_G=3" "OPT_THREADS=128" "OPT_FP16=0" "OPT_FAST_ONLY=1")
add_hlsl_shader(ControlGridEncodeOpt.hlsl EncodeControlGridOptCS cs_6_6 CGOptFast_8_3_256_CS        "OPT_B=8" "OPT_G=3" "OPT_THREADS=256" "OPT_FP16=0" "OPT_FAST_ONLY=1")
add_hlsl_shader(ControlGridEncodeOpt.hlsl EncodeControlGridOptCS cs_6_6 CGOptFast_8_3_32_FP16_CS    "OPT_B=8" "OPT_G=3" "OPT_THREADS=32"  "OPT_FP16=1" "OPT_FAST_ONLY=1" "-enable-16bit-types")

add_hlsl_shader(ControlGridEncodeOpt.hlsl EncodeControlGridOptCS cs_6_6 CGOptFast_8_4_64_CS         "OPT_B=8" "OPT_G=4" "OPT_THREADS=64"  "OPT_FP16=0" "OPT_FAST_ONLY=1")
add_hlsl_shader(ControlGridEncodeOpt.hlsl EncodeControlGridOptCS cs_6_6 CGOptFast_8_4_128_CS        "OPT_B=8" "OPT_G=4" "OPT_THREADS=128" "OPT_FP16=0" "OPT_FAST_ONLY=1")
add_hlsl_shader(ControlGridEncodeOpt.hlsl EncodeControlGridOptCS cs_6_6 CGOptFast_8_4_256_CS        "OPT_B=8" "OPT_G=4" "OPT_THREADS=256" "OPT_FP16=0" "OPT_FAST_ONLY=1")
add_hlsl_shader(ControlGridEncodeOpt.hlsl EncodeControlGridOptCS cs_6_6 CGOptFast_8_4_64_FP16_CS    "OPT_B=8" "OPT_G=4" "OPT_THREADS=64"  "OPT_FP16=1" "OPT_FAST_ONLY=1" "-enable-16bit-types")

# E10: Fused Procedural Generate + Encode
add_hlsl_shader(ControlGridEncodeOpt.hlsl EncodeControlGridOptCS cs_6_6 CGOptFused_4_2_1TPB_CS      "OPT_B=4" "OPT_G=2" "OPT_M8_1TPB=1"   "OPT_FP16=0" "OPT_FAST_ONLY=1" "OPT_FUSED_GEN=1")
add_hlsl_shader(ControlGridEncodeOpt.hlsl EncodeControlGridOptCS cs_6_6 CGOptFused_8_2_32_CS        "OPT_B=8" "OPT_G=2" "OPT_THREADS=32"  "OPT_FP16=0" "OPT_FAST_ONLY=1" "OPT_FUSED_GEN=1")
add_hlsl_shader(ControlGridEncodeOpt.hlsl EncodeControlGridOptCS cs_6_6 CGOptFused_8_3_32_CS        "OPT_B=8" "OPT_G=3" "OPT_THREADS=32"  "OPT_FP16=0" "OPT_FAST_ONLY=1" "OPT_FUSED_GEN=1")
add_hlsl_shader(ControlGridEncodeOpt.hlsl EncodeControlGridOptCS cs_6_6 CGOptFused_8_4_64_CS        "OPT_B=8" "OPT_G=4" "OPT_THREADS=64"  "OPT_FP16=0" "OPT_FAST_ONLY=1" "OPT_FUSED_GEN=1")

# Adaptive & Sparse VBC3D GPU pipeline (M12) — E0 untouched + E7 optimized passes
add_hlsl_shader(AdaptiveVBC3D.hlsl AdaptiveClearStatsCS      cs_6_6 AdaptiveClearStats_CS)
add_hlsl_shader(AdaptiveVBC3D.hlsl AdaptiveClassifyCS        cs_6_6 AdaptiveClassify_CS)
add_hlsl_shader(AdaptiveVBC3D.hlsl AdaptiveScanGroupsCS      cs_6_6 AdaptiveScanGroups_CS)
add_hlsl_shader(AdaptiveVBC3D.hlsl AdaptiveScanGroupSumsCS   cs_6_6 AdaptiveScanGroupSums_CS)
add_hlsl_shader(AdaptiveVBC3D.hlsl AdaptiveAddGroupOffsetsCS cs_6_6 AdaptiveAddGroupOffsets_CS)
add_hlsl_shader(AdaptiveVBC3D.hlsl AdaptivePackCS            cs_6_6 AdaptivePack_CS)
add_hlsl_shader(AdaptiveVBC3D.hlsl AdaptiveDecodeCS          cs_6_6 AdaptiveDecode_CS)
add_hlsl_shader(AdaptiveVBC3DOpt.hlsl AdaptiveClassifyOptCS  cs_6_6 AdaptiveClassifyOpt_CS)
add_hlsl_shader(AdaptiveVBC3DOpt.hlsl AdaptivePackOptCS      cs_6_6 AdaptivePackOpt_CS)

# Clear debug counters helper
add_hlsl_shader(VolumeRaymarch.hlsl ClearDirectCountersCS cs_6_6 ClearDirectCounters_CS "SAMPLE_MODE=0")

# All 11 VolumeSampleKind permutations for Raymarch, Slice, VolumeError, and SamplingBenchmark
set(SAMPLE_SUFFIXES
    "Tex3D"
    "Tex2DArray"
    "VBC3DDirect"
    "VBC3DDirectOpt"
    "VBC3D2BitDirect"
    "VBC3D1BitDirect"
    "CG42Direct"
    "CG84Direct"
    "CG83Direct"
    "CG82Direct"
    "AdaptiveDirect"
)

set(SM_IDX 0)
foreach(SUFFIX ${SAMPLE_SUFFIXES})
    add_hlsl_shader(VolumeRaymarch.hlsl    RaymarchCS          cs_6_6 "VolumeRaymarch_${SUFFIX}_CS"    "SAMPLE_MODE=${SM_IDX}")
    add_hlsl_shader(VolumeSlice.hlsl       RenderSliceCS       cs_6_6 "VolumeSlice_${SUFFIX}_CS"       "SAMPLE_MODE=${SM_IDX}")
    add_hlsl_shader(ErrorEvaluation.hlsl   EvalVolumeErrorCS   cs_6_6 "EvalVolumeError_${SUFFIX}_CS"   "SAMPLE_MODE=${SM_IDX}")
    add_hlsl_shader(SamplingBenchmark.hlsl SamplingBenchmarkCS cs_6_6 "SamplingBenchmark_${SUFFIX}_CS" "SAMPLE_MODE=${SM_IDX}")
    math(EXPR SM_IDX "${SM_IDX} + 1")
endforeach()

# Image diff & final reduction
add_hlsl_shader(ErrorEvaluation.hlsl EvalImageDiffCS cs_6_6 EvalImageDiff_CS)
add_hlsl_shader(ErrorReduction.hlsl  ReduceErrorCS   cs_6_6 ErrorReduction_CS)

add_custom_target(compile_shaders ALL DEPENDS ${COMPILED_SHADERS})

# Main GUI + CLI application
add_executable(RealtimeVolumeCompression
    src/main.cpp
    src/Application.cpp
    src/UI.cpp
)
add_dependencies(RealtimeVolumeCompression compile_shaders)
target_link_libraries(RealtimeVolumeCompression PRIVATE rvc_core imgui)
if(MSVC)
    target_compile_options(RealtimeVolumeCompression PRIVATE /W4 /permissive- /Zc:__cplusplus /utf-8)
endif()
target_compile_definitions(RealtimeVolumeCompression PRIVATE
    RVC_SHADER_DIR="${SHADER_OUT_DIR}"
    RVC_BENCHMARK_DIR="${CMAKE_SOURCE_DIR}/benchmark_results"
)
add_custom_command(TARGET RealtimeVolumeCompression POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${SHADER_OUT_DIR}" "$<TARGET_FILE_DIR:RealtimeVolumeCompression>/shaders"
)

# Tests
enable_testing()

add_executable(MemoryAccountingTests tests/MemoryAccountingTests.cpp)
target_link_libraries(MemoryAccountingTests PRIVATE rvc_core)
if(MSVC)
    target_compile_options(MemoryAccountingTests PRIVATE /W4 /permissive- /Zc:__cplusplus /utf-8)
endif()
add_test(NAME MemoryAccountingTests COMMAND MemoryAccountingTests)

add_executable(DecoderValidation tests/DecoderValidation.cpp)
add_dependencies(DecoderValidation compile_shaders)
target_link_libraries(DecoderValidation PRIVATE rvc_core)
target_compile_definitions(DecoderValidation PRIVATE RVC_SHADER_DIR="${SHADER_OUT_DIR}")
if(MSVC)
    target_compile_options(DecoderValidation PRIVATE /W4 /permissive- /Zc:__cplusplus /utf-8)
endif()
add_custom_command(TARGET DecoderValidation POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${SHADER_OUT_DIR}" "$<TARGET_FILE_DIR:DecoderValidation>/shaders"
)
add_test(NAME DecoderValidation COMMAND DecoderValidation)

add_executable(CompressionTests tests/CompressionTests.cpp)
add_dependencies(CompressionTests compile_shaders)
target_link_libraries(CompressionTests PRIVATE rvc_core)
target_compile_definitions(CompressionTests PRIVATE RVC_SHADER_DIR="${SHADER_OUT_DIR}")
if(MSVC)
    target_compile_options(CompressionTests PRIVATE /W4 /permissive- /Zc:__cplusplus /utf-8)
endif()
add_custom_command(TARGET CompressionTests POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${SHADER_OUT_DIR}" "$<TARGET_FILE_DIR:CompressionTests>/shaders"
)
add_test(NAME CompressionTests COMMAND CompressionTests)
