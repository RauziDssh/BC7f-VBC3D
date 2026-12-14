cmake_minimum_required(VERSION 3.24)

cmake_policy(SET CMP0141 NEW)

project(ExternalVolumeBenchmark LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 99)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

# ---------------------------------------------------------------------------
# 1. ZFP with CUDA backend (built directly as modern CMake CUDA static lib)
# ---------------------------------------------------------------------------
set(ZFP_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../external/zfp")
set(ZFP_C_SOURCES
    "${ZFP_ROOT}/src/zfp.c"
    "${ZFP_ROOT}/src/bitstream.c"
    "${ZFP_ROOT}/src/encode1f.c" "${ZFP_ROOT}/src/encode1d.c" "${ZFP_ROOT}/src/encode1i.c" "${ZFP_ROOT}/src/encode1l.c"
    "${ZFP_ROOT}/src/decode1f.c" "${ZFP_ROOT}/src/decode1d.c" "${ZFP_ROOT}/src/decode1i.c" "${ZFP_ROOT}/src/decode1l.c"
    "${ZFP_ROOT}/src/encode2f.c" "${ZFP_ROOT}/src/encode2d.c" "${ZFP_ROOT}/src/encode2i.c" "${ZFP_ROOT}/src/encode2l.c"
    "${ZFP_ROOT}/src/decode2f.c" "${ZFP_ROOT}/src/decode2d.c" "${ZFP_ROOT}/src/decode2i.c" "${ZFP_ROOT}/src/decode2l.c"
    "${ZFP_ROOT}/src/encode3f.c" "${ZFP_ROOT}/src/encode3d.c" "${ZFP_ROOT}/src/encode3i.c" "${ZFP_ROOT}/src/encode3l.c"
    "${ZFP_ROOT}/src/decode3f.c" "${ZFP_ROOT}/src/decode3d.c" "${ZFP_ROOT}/src/decode3i.c" "${ZFP_ROOT}/src/decode3l.c"
    "${ZFP_ROOT}/src/encode4f.c" "${ZFP_ROOT}/src/encode4d.c" "${ZFP_ROOT}/src/encode4i.c" "${ZFP_ROOT}/src/encode4l.c"
    "${ZFP_ROOT}/src/decode4f.c" "${ZFP_ROOT}/src/decode4d.c" "${ZFP_ROOT}/src/decode4i.c" "${ZFP_ROOT}/src/decode4l.c"
)

add_library(zfp_cuda STATIC
    ${ZFP_C_SOURCES}
    "${ZFP_ROOT}/src/cuda_zfp/cuZFP.cu"
)
target_include_directories(zfp_cuda PUBLIC
    "${ZFP_ROOT}/include"
    "${ZFP_ROOT}/src"
)
target_compile_definitions(zfp_cuda PUBLIC
    ZFP_WITH_CUDA
    _CRT_SECURE_NO_WARNINGS
    NOMINMAX
)
set_target_properties(zfp_cuda PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
)
if(MSVC)
    target_compile_options(zfp_cuda PRIVATE
        $<$<COMPILE_LANGUAGE:C>:/wd4146 /wd4305 /wd4244 /wd4267>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/wd4146 -Xcompiler=/wd4305 -Xcompiler=/wd4244 -Xcompiler=/wd4267>
    )
endif()

# ---------------------------------------------------------------------------
# 2. ASTC Encoder (AVX2 static library)
# ---------------------------------------------------------------------------
set(ASTC_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../external/astc-encoder")
set(ASTCENC_ISA_AVX2 ON CACHE BOOL "" FORCE)
set(ASTCENC_CLI OFF CACHE BOOL "" FORCE)
set(ASTCENC_WERROR OFF CACHE BOOL "" FORCE)
set(ASTCENC_UNITTEST OFF CACHE BOOL "" FORCE)
add_subdirectory("${ASTC_ROOT}" "${CMAKE_CURRENT_BINARY_DIR}/astc-encoder" EXCLUDE_FROM_ALL)

# ---------------------------------------------------------------------------
# 3. NanoVDB (header-only)
# ---------------------------------------------------------------------------
set(NANOVDB_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../external/openvdb/nanovdb")

find_package(CUDAToolkit REQUIRED)

# ---------------------------------------------------------------------------
# 4. ExternalBenchmark executable
# ---------------------------------------------------------------------------
add_executable(ExternalBenchmark
    main.cpp
    VolumeGenAndRender.cu
    ZfpBenchmark.cu
    NanoVdbBenchmark.cu
    AstcBenchmark.cpp
)
target_include_directories(ExternalBenchmark PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${NANOVDB_ROOT}"
    "${ASTC_ROOT}/Source"
)
target_compile_definitions(ExternalBenchmark PRIVATE
    NOMINMAX
    _CRT_SECURE_NO_WARNINGS
    NANOVDB_USE_INTRINSICS
)
target_link_libraries(ExternalBenchmark PRIVATE
    zfp_cuda
    astcenc-avx2-static
    CUDA::cudart
)
if(MSVC)
    target_compile_options(ExternalBenchmark PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/O2 /EHsc /wd4324 /wd4244 /wd4267 /wd4819>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr --extended-lambda -Xcompiler=/EHsc -Xcompiler=/wd4324 -Xcompiler=/wd4244 -Xcompiler=/wd4267 -Xcompiler=/wd4819>
    )
endif()

# ---------------------------------------------------------------------------
# 5. E9 (P10) CUDA Tensor Core (WMMA) Projection Experiment
# ---------------------------------------------------------------------------
add_executable(TensorCoreBench TensorCoreBench.cu)
target_link_libraries(TensorCoreBench PRIVATE CUDA::cudart)
if(MSVC)
    target_compile_options(TensorCoreBench PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Xcompiler=/EHsc>
    )
endif()
