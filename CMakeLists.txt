# Strata Engine - top-level build (P1.S1).
#
# Targets (phase-1 Ă‚Â§P1.S1): `strata_artifact` (no CUDA dependency), `tests`.  `strata_plan` and the C++
# `strata-pack` are added when their sources exist - a target with no sources would make the build graph
# claim something the tree does not have, which is worse than an absent target.
#
# CUDA targets arrive in Phase 2.  The kernels need sm_80 or newer (tf32 mma, bf16 math) and the guard
# below refuses anything older: silently building for a pre-Ampere arch would produce a binary that runs
# and is wrong about its own performance, which is the worst of both outcomes.
cmake_minimum_required(VERSION 3.24)
project(strata VERSION 0.1.27 LANGUAGES CXX)
add_compile_definitions(STRATA_VERSION="${PROJECT_VERSION}")
# issue #31: release builds keep a PDB beside the exe (not shipped in it), so a minidump from a stalled engine can
# be read back to the exact source line
if(MSVC AND CMAKE_BUILD_TYPE STREQUAL "Release")
  # (/Z7 under a compiler cache - the prebuilt CI build's sccache cannot cache /Zi, whose compiles share one PDB;
  # the debug records then sit in each .obj and the linker still writes the PDB)
  if(CMAKE_CXX_COMPILER_LAUNCHER)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/Z7>)
  else()
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/Zi>)
  endif()
  add_link_options(/DEBUG /OPT:REF /OPT:ICF)
endif()

# The prebuilt release (setup.py downloads it, so users need no compiler): ggml's CPU backend for any AVX2 CPU
# instead of this machine's (Strata's own AVX-512 kernels are per-file and chosen at run time either way), and
# the MSVC runtime linked in, so no Visual C++ redistributable is needed.
option(STRATA_PORTABLE "build for other PCs: AVX2 baseline, static MSVC runtime" OFF)
# x86-64 (and x86): the CPU expert kernels are AVX-512 / AVX2 code, and ggml's portable baseline is AVX2.  Any other
# CPU (aarch64: NVIDIA DGX Spark's Grace) builds src/kernels/cpu/expert_portable.cpp in place of those kernels, and
# ggml picks its own flags for it (include/strata/arch.hpp: STRATA_X86, the same answer from the compiler).
set(_strata_proc "${CMAKE_SYSTEM_PROCESSOR}")
if(CMAKE_GENERATOR_PLATFORM)
  set(_strata_proc "${CMAKE_GENERATOR_PLATFORM}")   # (Visual Studio: -A x64 / -A ARM64)
endif()
string(TOLOWER "${_strata_proc}" _strata_proc)
if(_strata_proc MATCHES "^(x86_64|amd64|x64|i[3-6]86|x86|win32)$")
  set(STRATA_X86 ON)
else()
  set(STRATA_X86 OFF)
  message(STATUS "Strata: ${CMAKE_SYSTEM_PROCESSOR} is not x86 - the CPU expert kernels (AVX) are left out "
                 "(src/kernels/cpu/expert_portable.cpp)")
  # GCC / Clang on aarch64 fuse a*b+c into one FMA by default (x86 cannot without -mfma), so the host's float steps
  # differ from the GPU's and from an x86 build: the activation quantizer's ties came out one step off on a DGX Spark
  # (quantize_act_parity, 1e-7 magnitudes). No contraction keeps every host computation the x86 one.
  if(NOT MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:-ffp-contract=off>
                        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-ffp-contract=off>)
  endif()
endif()
if(STRATA_PORTABLE AND MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(STRATA_ENABLE_CUDA "Build the CUDA targets (Phase 2+)" OFF)
option(STRATA_ENABLE_HIP "Build the HIP targets for gfx1100 wave32 hardware" OFF)
option(STRATA_PREFILL_MMQ "Build the GGML MMQ prompt path for HIP (a HIP build needs it)" OFF)
if(STRATA_PREFILL_MMQ AND NOT STRATA_ENABLE_HIP)
  message(FATAL_ERROR "STRATA_PREFILL_MMQ requires STRATA_ENABLE_HIP=ON")
endif()
# the GLM prompt path (src/core/glm_prefill.cu, always in strata_engine) multiplies its experts with MMQ, so a HIP
# build without it does not link (found by @boxwrench in #17)
if(STRATA_ENABLE_HIP AND NOT STRATA_PREFILL_MMQ)
  message(FATAL_ERROR "A HIP build needs -DSTRATA_PREFILL_MMQ=ON: the GLM prompt path multiplies its experts with "
                      "MMQ (./abyss.sh --backend hip sets it)")
endif()
if(STRATA_ENABLE_CUDA AND STRATA_ENABLE_HIP)
  message(FATAL_ERROR "STRATA_ENABLE_CUDA and STRATA_ENABLE_HIP are separate backends; enable only one")
endif()
# An oracle suite that was asked for but cannot be built is an error, not a test run without it.
if(STRATA_ORACLE_SOURCE_DIR OR STRATA_ORACLE_BUILD_DIR)
  if(NOT STRATA_ENABLE_CUDA OR NOT STRATA_ORACLE_SOURCE_DIR OR NOT STRATA_ORACLE_BUILD_DIR)
    message(FATAL_ERROR "The llama.cpp oracle tests need STRATA_ENABLE_CUDA=ON, STRATA_ORACLE_SOURCE_DIR (the pinned "
      "llama.cpp source) and STRATA_ORACLE_BUILD_DIR (its shared build); clear both paths to build without them")
  elseif(NOT IS_DIRECTORY "${STRATA_ORACLE_SOURCE_DIR}/ggml/include" OR NOT IS_DIRECTORY "${STRATA_ORACLE_BUILD_DIR}")
    message(FATAL_ERROR "STRATA_ORACLE_SOURCE_DIR has no ggml/include, or STRATA_ORACLE_BUILD_DIR does not exist")
  elseif(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/native_mmvq_parity.cpp")
    message(FATAL_ERROR "The llama.cpp oracle tests need bench/micro, which this copy of the source does not have")
  endif()
endif()
if(STRATA_ENABLE_HIP)
  include(cmake/hip_backend.cmake)
endif()
# The test suite and the micro benchmarks live in tests/ and bench/micro/, which the published source leaves out.
set(_strata_tests_default OFF)
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/bench/micro)
  set(_strata_tests_default ON)
endif()
option(STRATA_BUILD_TESTS "Build the test suite" ${_strata_tests_default})
option(STRATA_WERROR "Treat compiler warnings as errors" OFF)

if(STRATA_ENABLE_CUDA)
  # the default before `enable_language(CUDA)`: that call fills CMAKE_CUDA_ARCHITECTURES with nvcc's own default
  # (sm_75 on CUDA 13), so a default set after it never applied - a hand-run configure built sm_75 without a word
  # (CUDAARCHS in the environment still wins, as CMake reads it)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "CUDA architectures")
  endif()
  enable_language(CUDA)
  # `enable_language(CUDA)` gives the .cu compile rules but NOT the imported targets, so `CUDA::cudart` has to
  # be brought in explicitly for the host-side tests that call cudaMalloc themselves.
  find_package(CUDAToolkit REQUIRED)
  foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
    string(REGEX REPLACE "-.*$" "" _base "${_a}")     # 120-real / 120-virtual are still 120
    # Turing port: developed and measured on sm_120 (RTX 50); the tf32 mma in the QSA scorer has a
    # portable fp32-FMA fallback, so RTX 20 (75), 30 (86), RTX 40 (89) and RTX 50 (120) build too.
    # V100 (70) builds too: the sm_75/80 features (ldmatrix, mma.sync, bf16, cp.async) keep their fallbacks below
    # them.  Pre-sm_70 is refused.
    if(_base STREQUAL "native" OR _base STREQUAL "all" OR _base STREQUAL "all-major")
      continue()
    endif()
    if(_base LESS 70)
      message(FATAL_ERROR
        "Strata needs an NVIDIA GPU of compute capability 7.0 or newer (V100, RTX 20 / 30 / 40 / 50 series), but "
        "CMAKE_CUDA_ARCHITECTURES is '${CMAKE_CUDA_ARCHITECTURES}'.")
    endif()
  endforeach()
  message(STATUS "Strata: CUDA enabled, arch ${CMAKE_CUDA_ARCHITECTURES}")
  # CMake links CUDA code with the static runtime (CMAKE_CUDA_RUNTIME_LIBRARY's default); on Windows the same runtime
  # must be named here too - MSVC's linker refuses cudart_static.lib and cudart.lib (the DLL's) in one program,
  # where Linux's takes the first of the duplicates
  if(WIN32)
    set(_strata_gpu_runtime_target CUDA::cudart_static)
  else()
    set(_strata_gpu_runtime_target CUDA::cudart)
  endif()
  set(_strata_gpu_blas_target CUDA::cublas)
  set(_strata_gpu_include_directories ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
elseif(STRATA_ENABLE_HIP)
  set(_strata_gpu_runtime_target strata_hip_runtime)
  # The engine's own GEMM (include/strata/hip_compat/hip_gemm.hpp): the cuBLAS spellings land there, hipBLAS stays
  # behind it for STRATA_HIP_OWN_GEMM=0 and for what the own kernels do not cover (created only when first needed).
  add_library(strata_hip_gemm STATIC src/kernels/hip/own_gemm.cu)
  target_link_libraries(strata_hip_gemm PUBLIC strata_hip_runtime roc::hipblas)
  set(_strata_gpu_blas_target strata_hip_gemm)
  # its check against a double-precision reference and hipBLAS, and its timing (`hip_own_gemm_test --bench`); built
  # with the tests, else only when asked for by name
  if(STRATA_BUILD_TESTS)
    add_executable(hip_own_gemm_test tests/hip/own_gemm_test.cu)
  else()
    add_executable(hip_own_gemm_test EXCLUDE_FROM_ALL tests/hip/own_gemm_test.cu)
  endif()
  target_link_libraries(hip_own_gemm_test PRIVATE strata_hip_gemm)
  set(_strata_gpu_include_directories ${STRATA_HIP_COMPAT_INCLUDE_DIR})
endif()

# Warnings live on an INTERFACE target the project's own code links, NOT in add_compile_options: applied
# globally they would also hit FetchContent'd Catch2, whose -W4 warnings are not this project's to fix and
# whose /WX failures would be indistinguishable from our own.
#
# Every flag is guarded by COMPILE_LANGUAGE:CXX.  Without that guard nvcc receives bare `/W4 /utf-8` and dies
# with "A single input file is required for a non-link phase" - it parses them as inputs rather than host
# flags.  Host flags for CUDA must go through -Xcompiler, which is what COMPILE_LANGUAGE:CUDA does below.
add_library(strata_warnings INTERFACE)
target_compile_options(strata_warnings INTERFACE
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/W4>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/utf-8>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wall>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wextra>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/W4>
  # CUDA 13's CCCL (pulled in by <cooperative_groups.h>) stops with #error under MSVC's traditional preprocessor.
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/Zc:preprocessor>
  $<$<COMPILE_LANGUAGE:HIP>:-Wall>
  $<$<COMPILE_LANGUAGE:HIP>:-Wextra>)
if(STRATA_WERROR)
  target_compile_options(strata_warnings INTERFACE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/WX>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Werror>
    $<$<COMPILE_LANGUAGE:HIP>:-Werror>)
endif()

# ---- strata_artifact -------------------------------------------------------
# Header-only, and that is a deliberate property rather than an unfinished split: the GGUF reader and the
# scalar dequantizers hold no state worth hiding, and a header-only boundary cannot introduce a
# duplicate-symbol or missing-declaration bug into code that is already validated against the real artifact.
add_library(strata_artifact INTERFACE)
target_include_directories(strata_artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(strata_artifact INTERFACE strata_warnings)

add_executable(strata-gguf src/artifact/gguf_reader.cpp)
target_link_libraries(strata-gguf PRIVATE strata_artifact)

add_executable(strata-dequant src/artifact/dequant.cpp)
target_link_libraries(strata-dequant PRIVATE strata_artifact)
# this file is now nothing but the CLI entry point, and its inherited guard spells that as a "selftest"
target_compile_definitions(strata-dequant PRIVATE STRATA_DEQUANT_SELFTEST)
if(STRATA_BUILD_TESTS)
  add_executable(logpos_writer_test tests/logpos_writer_test.cpp)
  target_include_directories(logpos_writer_test PRIVATE include)
  target_compile_options(logpos_writer_test PRIVATE -UNDEBUG)
  add_test(NAME logpos_writer_test COMMAND logpos_writer_test)
  # speculative sampling's column rule keeps the target's distribution (host only)
  add_executable(spec_sampling_test tests/spec_sampling_test.cpp)
  target_include_directories(spec_sampling_test PRIVATE include)
  add_test(NAME spec_sampling_test COMMAND spec_sampling_test)
  # the expert helper's price against the CPU lane, #77 (host only)
  add_executable(expert_helper_price_test tests/expert_helper_price_test.cpp)
  add_test(NAME expert_helper_price_test COMMAND expert_helper_price_test)
  # a served request without a seed gets a fresh one (host only)
  add_executable(request_seed_test tests/request_seed_test.cpp)
  target_include_directories(request_seed_test PRIVATE include)
  add_test(NAME request_seed_test COMMAND request_seed_test)
  # Windows: the page files' growth counted in the commit - the arithmetic only (host only)
  add_executable(page_file_growth_test tests/page_file_growth_test.cpp)
  target_include_directories(page_file_growth_test PRIVATE include)
  add_test(NAME page_file_growth_test COMMAND page_file_growth_test)
  # the reader refuses a duplicate tensor name at open, naming it (a synthetic GGUF: no model, no GPU)
  add_executable(gguf_reader_test src/artifact/gguf_reader_test.cpp)
  target_link_libraries(gguf_reader_test PRIVATE strata_artifact)
  add_test(NAME gguf_reader_test COMMAND gguf_reader_test)
endif()

# ---- strata_plan ----------------------------------------------------------
# Also header-only.  A "planner" that hides state would be one whose decision is not inspectable, and the
# whole point of P1.S9 is that the decision is arithmetic you can check by hand.
add_library(strata_plan INTERFACE)
target_include_directories(strata_plan INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(strata_plan INTERFACE strata_warnings)

add_executable(strata-plan src/plan/plan_main.cpp)
target_link_libraries(strata-plan PRIVATE strata_plan)

# ---- strata_core (GPU runtime) ---------------------------------------------
# Only built when a GPU backend is on, so the Phase 1 targets keep working without a toolkit.
if(STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP)
  add_library(strata_core STATIC src/core/device.cu src/core/pinned.cu src/platform/memory.cpp src/core/expert_source_plan.cpp src/core/graph.cpp src/core/weights.cpp
                               src/core/layout.cpp)
  target_include_directories(strata_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  # The selected runtime is PUBLIC because graph.cpp is a HOST translation unit that calls cudaGraphLaunch and
  # cudaEventQuery: the .cu sources get cudart through the CUDA language rules, a .cpp does not, and the
  # linker error ("unresolved external symbol cudaGraphInstantiate") names the function rather than the cause.
  target_link_libraries(strata_core PUBLIC strata_plan strata_warnings ${_strata_gpu_runtime_target})
  if(WIN32)
    # src/platform/memory.cpp reads the page file settings from the registry (RegGetValueW)
    target_link_libraries(strata_core PUBLIC advapi32)
  endif()

  add_executable(strata-device src/core/device_main.cpp)
  target_link_libraries(strata-device PRIVATE strata_core)

  add_executable(strata-load src/core/load_main.cpp)
  target_link_libraries(strata-load PRIVATE strata_core strata_kernels)

  add_executable(strata-concurrent src/core/concurrent_main.cpp)
  target_include_directories(strata-concurrent PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(strata-concurrent PRIVATE strata_core strata_kernels ${_strata_gpu_runtime_target})

  add_executable(strata-overlap src/core/overlap_main.cpp)
  # a .cpp that calls cudaMemcpyAsync itself needs the toolkit headers and cudart explicitly
  target_include_directories(strata-overlap PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(strata-overlap PRIVATE strata_core strata_kernels ${_strata_gpu_runtime_target})

  # The load test needs the 34 GB artifact, so it is registered ONLY where that artifact exists.  A test that
  # silently skips is a test that stops running; an absent registration is visible in the configure output.
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/pack/full/experts.bin)
    add_test(NAME expert_arena_load
             COMMAND strata-load --file ${CMAKE_CURRENT_SOURCE_DIR}/pack/full/experts.bin --layers 1)
    set_tests_properties(expert_arena_load PROPERTIES PASS_REGULAR_EXPRESSION "per-layer checksums")
  else()
    message(STATUS "strata: pack/full/experts.bin absent - the expert arena load test is NOT registered")
  endif()

  # ---- strata_kernels (P2.S2) ----
  # Naive first, each with a parity test against a reference that was itself validated against ggml.  The
  # kernels link `strata_artifact` for the scalar dequantizers, because using the VALIDATED scalar path as the
  # reference is the whole point - a kernel checked against another copy of itself proves nothing.
  add_library(strata_kernels STATIC src/kernels/cuda/dequant_s2.cu src/kernels/cuda/s2_gemv.cu
                          src/kernels/cuda/s_gemv.cu
                          src/kernels/cuda/s2_gemv_quads.cu
                          src/kernels/cuda/s2_gemv_fast.cu
                          src/kernels/cuda/router_top10.cu
                          src/kernels/cuda/router_sigmoid.cu
                          src/kernels/cuda/quantize_act.cu
                          src/kernels/cuda/rope.cu
                          src/kernels/cuda/sampler.cu
                          src/kernels/cuda/token_ban.cu
                          src/kernels/cuda/s2_gemv_q8.cu
    src/kernels/cuda/s2_expert_grouped.cu
                          src/kernels/cuda/shared_expert.cu
                          src/kernels/cuda/gr.cu
                          src/kernels/cuda/gdn.cu
                          src/kernels/cuda/glm_hc.cu
                          src/kernels/cuda/glm_kda.cu
                          src/kernels/cuda/glm_ffn.cu
                          src/kernels/cuda/glm_dsa.cu
                          src/kernels/cuda/qsa.cu
                          src/kernels/cuda/elementwise.cu
                          src/kernels/cuda/bf16_gemv.cu
                          src/kernels/cuda/native_mmvq.cu
                          src/kernels/cuda/native_bf16.cu
                          src/kernels/cuda/native_gr_norm.cu
                          src/kernels/cuda/native_moe.cu
                          src/kernels/cuda/native_gdn.cu
                          src/kernels/cuda/native_gr_postops.cu
                          src/kernels/cuda/native_router.cu
                          src/kernels/cuda/native_gdn_preprocess.cu
                          src/kernels/cuda/native_qsa.cu
                          src/kernels/cuda/native_rope.cu
                          src/kernels/cuda/native_ple_postops.cu
                          src/kernels/cuda/native_flash_attn.cu
                          src/kernels/cuda/native_qsa_indexer.cu
                          src/kernels/cuda/native_qsa_score.cu
                          src/kernels/cuda/ple.cu
                          src/kernels/cuda/kv_q8.cu
                          src/kernels/cuda/kv_stream.cu
                          src/kernels/cuda/kv_q4.cu
                          src/kernels/cuda/fused_gr.cu
                          src/kernels/cuda/cvec.cu
                          src/kernels/cuda/qsa_decode_attn.cu
                          src/kernels/cuda/qsa_prompt_attn.cu
                          src/kernels/cuda/qsa_group_attn.cu
                          src/kernels/cuda/qsa_row_attn.cu
                          src/kernels/cuda/hc4_gate_mix.cu
                          src/kernels/cuda/fused_gdn.cu
                          src/kernels/cuda/dequant_bf16.cu
                          src/kernels/cuda/qsa_select.cu
                          src/kernels/cuda/qsa27.cu
                          src/kernels/cuda/verify_kernels.cu
                          src/kernels/cuda/iq_kernels.cu
                          src/kernels/cuda/glm_fast.cu
                          src/kernels/cuda/glm_batch.cu
                          src/kernels/cuda/dsv4_fast.cu
                          src/kernels/cuda/dsv41_fast.cu
                          src/kernels/cuda/qwen35_fast.cu
                          src/kernels/cuda/gdn_tc.cu
                          src/kernels/cuda/gdn_prompt.cu
                          src/kernels/cuda/gdn_chain.cu
                          src/kernels/cuda/hc_chain.cu
                          src/prefill/i8_tile.cu
                          src/kernels/cuda/prism_had.cu
                          src/kernels/cuda/laguna_fast.cu
                          src/kernels/cuda/hy4_fast.cu
                          src/kernels/cuda/ernie_fast.cu
                          src/kernels/cuda/inkling_fast.cu
                          src/kernels/cuda/ling_fast.cu
                          src/kernels/cuda/ling_fitq2_dense.cu
                          src/kernels/cuda/raon_fast.cu
                          src/kernels/cuda/nemochonk_fast.cu
                          src/kernels/cuda/fp4_sparse_down.cu
                          src/kernels/cuda/nemochonk_gdp_tc.cu
                          src/kernels/cuda/nemotron_fast.cu
                          src/kernels/cuda/giga_fast.cu
                          src/kernels/cuda/ds32_fast.cu
                          src/kernels/cuda/gemma4_fast.cu
                          src/kernels/cuda/muse_fast.cu
                          src/kernels/cuda/memt.cu
                          src/kernels/cuda/prompt_flash_attn.cu
                          src/kernels/cuda/exl3.cu
                          src/kernels/cuda/exl3_legacy.cu
                          src/kernels/ngram.cpp
                          src/ngram/ple_reader.cpp
                          src/platform/direct_file.cpp)
  target_link_libraries(strata_kernels PUBLIC strata_core strata_artifact)
  if(STRATA_BUILD_TESTS AND STRATA_ENABLE_CUDA)
    add_executable(glm_layer_graph_test tests/glm_layer_graph_test.cu)
    target_link_libraries(glm_layer_graph_test PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME glm_layer_graph_test COMMAND glm_layer_graph_test)
    set_tests_properties(glm_layer_graph_test PROPERTIES TIMEOUT 60)
    # STRATA_GLM_UMA_DIRECT: the decode's expert step reading RAM-tier experts in place vs device memory vs the copy
    # path, bitwise (synthetic Qwen3.8-shaped experts, no model; --bench times the three)
    add_executable(glm_uma_direct_test tests/glm_uma_direct_test.cu)
    target_link_libraries(glm_uma_direct_test PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_test(NAME glm_uma_direct_test COMMAND glm_uma_direct_test)
    set_tests_properties(glm_uma_direct_test PROPERTIES TIMEOUT 120)
    # the CPU lane's experts (lane_q81) against the decode's expert kernels, bit for bit: each expert's swiglu q8_1,
    # the layer's fixed-point sum and the prompt's exact light rows (STRATA_GLM_LANE_XC; skipped where the CPU's rows
    # do not keep the device's order - no AVX2, HIP)
    add_executable(lane_exact_test tests/lane_exact_test.cu)
    target_link_libraries(lane_exact_test PRIVATE strata_kernels strata_kernels_cpu ${_strata_gpu_runtime_target})
    add_test(NAME lane_exact_test COMMAND lane_exact_test)
    set_tests_properties(lane_exact_test PROPERTIES TIMEOUT 120)
    # the EXL3 kernels against the scalar CPU reference (random matrices, no model)
    add_executable(exl3_test tests/exl3_test.cu)
    target_link_libraries(exl3_test PRIVATE strata_kernels strata_kernels_cpu ${_strata_gpu_runtime_target})
    add_test(NAME exl3_test COMMAND exl3_test)
    set_tests_properties(exl3_test PROPERTIES TIMEOUT 120)
    # mv's Q8_0 rows against float activations (kTypeQ8F: nemotron_h's dense projections) against a double reference
    add_executable(mv_q8f_test tests/mv_q8f_test.cu)
    target_link_libraries(mv_q8f_test PRIVATE strata_kernels strata_kernels_cpu ${_strata_gpu_runtime_target})
    add_test(NAME mv_q8f_test COMMAND mv_q8f_test)
    set_tests_properties(mv_q8f_test PROPERTIES TIMEOUT 120)
  endif()
  # the INT8 latent records' FP16 reads against the plain conversion, every code x every scale (GPU, no model)
  if(STRATA_BUILD_TESTS)
    add_executable(glm_lat8_test tests/glm_lat8_test.cu)
    target_link_libraries(glm_lat8_test PRIVATE ${_strata_gpu_runtime_target})
    add_test(NAME glm_lat8_test COMMAND glm_lat8_test)
    set_tests_properties(glm_lat8_test PROPERTIES TIMEOUT 60)
  endif()
  # perf-review D-1: the tensor-core prompt attention vs the FP32 kernel and FP64 (GPU, synthetic, no model); with
  # the tests, or alone with -DSTRATA_PARITY_PROMPT_ATTN=ON
  if(STRATA_BUILD_TESTS OR STRATA_PARITY_PROMPT_ATTN)
    add_executable(qsa_prompt_attn_parity src/kernels/qsa_prompt_attn_parity.cpp)
    target_include_directories(qsa_prompt_attn_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(qsa_prompt_attn_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  endif()
  # qwen4exp's hyper-connection mix in two launches (q35::hc4_fused) vs the five it replaces: the same bytes (GPU,
  # synthetic, no model); with the tests, or alone with -DSTRATA_PARITY_HC4=ON
  if(STRATA_BUILD_TESTS OR STRATA_PARITY_HC4)
    add_executable(hc4_fused_parity src/kernels/hc4_fused_parity.cpp)
    target_include_directories(hc4_fused_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(hc4_fused_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    # a verify window's mHC reads in one launch (gf::hc_cols) vs hc() a column: the same bits, and their times
    add_executable(hc_cols_parity src/kernels/hc_cols_parity.cpp)
    target_include_directories(hc_cols_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(hc_cols_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    # the route's 8-warp top-k against warp 0's: the same ids (GPU, synthetic)
    add_executable(topk_parity src/kernels/topk_parity.cpp)
    target_include_directories(topk_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(topk_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    # the delta-net middle in one launch (q35::gdn_core) vs the launches it replaces: the same bytes
    add_executable(gdn_core_parity src/kernels/gdn_core_parity.cpp)
    target_include_directories(gdn_core_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(gdn_core_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    # qwen4exp's QSA prompt attention, a group of rows in one launch (q35::attn_decode_rows) vs gather_rows +
    # attn_decode a row: the same bytes
    add_executable(q4x_prompt_parity src/kernels/q4x_prompt_parity.cpp)
    target_include_directories(q4x_prompt_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(q4x_prompt_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    # a KDA layer's prompt recurrence, four rows a step, against a row a step and FP64
    add_executable(kda_rows_parity src/kernels/kda_rows_parity.cpp)
    target_include_directories(kda_rows_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(kda_rows_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    add_executable(qsa_rows_parity src/kernels/qsa_rows_parity.cpp)
    target_include_directories(qsa_rows_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(qsa_rows_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    # the QSA block top-k's digit search by 256 threads vs thread 0's walk and the reference kernel: the same ids
    add_executable(qsa_topk_parity src/kernels/qsa_topk_parity.cpp)
    target_include_directories(qsa_topk_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(qsa_topk_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    # Qwen3.8-27B QSA's indexer keys and selection (qsa27.hpp) against a host reference from the model card's PyTorch
    # code: the pooled keys and the selected cells (GPU, synthetic)
    add_executable(qsa27_parity src/kernels/qsa27_parity.cpp)
    target_include_directories(qsa27_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(qsa27_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  endif()
  # plan v0.3 P6: llama.cpp's block layouts and codebook grids for the i-quant formats (MIT, third_party/ggml)
  target_include_directories(strata_kernels PRIVATE third_party/ggml)
  # Match the pinned llama.cpp CUDA arithmetic contract for this adapter only.
  if(STRATA_ENABLE_CUDA)
    set_source_files_properties(src/kernels/cuda/native_mmvq.cu src/kernels/cuda/native_bf16.cu
      src/kernels/cuda/native_gr_norm.cu
      src/kernels/cuda/native_moe.cu
      src/kernels/cuda/native_gdn.cu
      src/kernels/cuda/native_gr_postops.cu
      src/kernels/cuda/native_router.cu
      src/kernels/cuda/native_gdn_preprocess.cu
      src/kernels/cuda/native_qsa.cu
      src/kernels/cuda/native_rope.cu
      src/kernels/cuda/native_ple_postops.cu
      src/kernels/cuda/native_flash_attn.cu
      src/kernels/cuda/native_qsa_indexer.cu
      src/kernels/cuda/native_qsa_score.cu
      PROPERTIES COMPILE_OPTIONS "--use_fast_math")
  elseif(STRATA_ENABLE_HIP)
    # Keep Q8_K's multiply and magic-bias rounding as separate FP32 operations on HIP; contraction to an
    # FMA changes tie results. The embedding gather also relies on separately rounded operations.
    set_source_files_properties(src/kernels/cuda/elementwise.cu src/kernels/cuda/quantize_act.cu
      PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  endif()

  set(STRATA_ORACLE_SOURCE_DIR "" CACHE PATH "Pinned llama.cpp source for independent CUDA parity tests")
  set(STRATA_ORACLE_BUILD_DIR "" CACHE PATH "Matching existing shared llama.cpp build")
  # This oracle is a CUDA ggml build; do not pull CUDA libraries into a HIP build.
  if(STRATA_ENABLE_CUDA AND STRATA_ORACLE_SOURCE_DIR AND STRATA_ORACLE_BUILD_DIR)
    foreach(parity IN ITEMS native_mmvq native_bf16 native_shared native_gr_norm native_moe native_gdn native_gr_postops native_router native_gdn_preprocess native_gdn_pipeline native_qsa native_rope native_ple_postops native_flash_attn native_qsa_indexer native_qsa_score)
    add_executable(${parity}_parity bench/micro/${parity}_parity.cpp)
    target_include_directories(${parity}_parity PRIVATE
      "${STRATA_ORACLE_SOURCE_DIR}/ggml/include" ${_strata_gpu_include_directories})
    target_compile_definitions(${parity}_parity PRIVATE GGML_SHARED GGML_BACKEND_SHARED)
    target_link_libraries(${parity}_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    foreach(component IN ITEMS ggml ggml-base ggml-cpu ggml-cuda)
      string(REPLACE "-" "_" variable "STRATA_ORACLE_${component}")
      find_library(${variable} NAMES ${component} PATHS
        "${STRATA_ORACLE_BUILD_DIR}/ggml/src" "${STRATA_ORACLE_BUILD_DIR}/ggml/src/${component}"
        "${STRATA_ORACLE_BUILD_DIR}/bin" NO_DEFAULT_PATH REQUIRED)
      target_link_libraries(${parity}_parity PRIVATE "${${variable}}")
    endforeach()
    add_test(NAME ${parity}_parity COMMAND ${parity}_parity --selftest)
    if(WIN32)
      set_tests_properties(${parity}_parity PROPERTIES
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${STRATA_ORACLE_BUILD_DIR}/bin")
    endif()
    endforeach()
  endif()

  # ---- strata_engine (P2.S5) -----------------------------------------------------
  # The COMPOSED layer lives here and not in `strata_core`, because it calls kernels and `strata_kernels`
  # already links `strata_core` - putting `gdn_layer` in core would make the two mutually dependent.  A third
  # library is the honest shape of the dependency graph: core knows about devices and weights, kernels know
  # about arithmetic, and this one knows the ORDER the arithmetic happens in.
  add_library(strata_engine STATIC src/core/layer.cpp src/core/session.cpp src/core/expert_source.cpp src/core/remote_experts.cpp
    src/core/expert_cache.cpp src/core/native_head.cpp src/core/native_dense.cpp src/core/verify.cpp src/core/mtp.cpp
    src/core/glm_model.cu src/core/glm_fast_path.cu src/core/glm_prefill.cu src/core/dsv4_fast_path.cu src/core/dsv41_fast_path.cu src/core/qwen35_fast_path.cu src/core/qwen35_dense_ram.cu src/core/glm_elastic.cu src/core/glm_shared_layers.cu src/core/hy4_fast_path.cu src/core/inkling_fast_path.cu src/core/ling_fast_path.cu src/core/raon_fast_path.cu src/core/nemochonk_fast_path.cu src/core/nemochonk_prefill.cu src/core/nemotron_fast_path.cu
    src/core/nemotron_prefill.cu src/core/giga_bind.cu src/core/giga_fast_path.cu src/core/ds32_fast_path.cu
    src/core/ds32_prefill.cu src/core/ling_csa.cu src/core/giga_prefill.cu src/core/gemma4_fast_path.cu src/core/gemma4_prefill.cu src/core/gemma4_mtp.cu src/core/giga_mtp.cu src/core/ds32_mtp.cu src/core/hy4_dfly.cu src/core/memt_path.cu src/core/ernie_fast_path.cu src/core/prism_path.cu
    src/core/dsv4_verify.cu src/core/dspark.cu src/core/dflash2.cu src/core/ink_dspark.cu src/core/ink_dflash2.cu src/core/glm_abl.cu src/core/q4x_drafter.cu src/core/hop_link.cu src/core/part_port.cu src/core/shard_io.cpp)
  target_include_directories(strata_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(strata_engine PUBLIC strata_core strata_kernels strata_kernels_cpu ${_strata_gpu_runtime_target})
  if(STRATA_BUILD_TESTS AND STRATA_ENABLE_CUDA)
    add_executable(glm_pack_graph_test tests/glm_pack_graph_test.cpp)
    target_include_directories(glm_pack_graph_test PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(glm_pack_graph_test PRIVATE strata_engine ${_strata_gpu_runtime_target})
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/file_expert_source_test.cpp")
    enable_testing()
    add_executable(file_expert_source_test tests/core/file_expert_source_test.cpp)
    target_link_libraries(file_expert_source_test PRIVATE strata_engine)
    add_test(NAME file_expert_source_test COMMAND file_expert_source_test)
    set_tests_properties(file_expert_source_test PROPERTIES TIMEOUT 60)
  endif()

  # `strata generate` (P2.S6).  The FIRST user-facing program: everything under it is a component, and this is
  # what composes them into a token.  No tokenizer - the prompt arrives as ids - because Gate C1 compares logits
  # against llama.cpp on the SAME ids and a tokenizer on one side of that comparison is a second variable.
  # plan v0.3 P5: batched prompt processing (tensor-core GEMMs through cuBLAS).
  add_library(strata_prefill STATIC src/prefill/gemm.cu src/prefill/kernels.cu src/prefill/prefill.cpp)
  target_include_directories(strata_prefill PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
  target_link_libraries(strata_prefill PUBLIC strata_engine ${_strata_gpu_blas_target} ${_strata_gpu_runtime_target})
  if(STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP)
    # The prompt path's experts on Strata's own int8 tensor-core grouped GEMM (include/strata/prefill/moe_own.hpp):
    # no llama.cpp sources - third_party/ggml/ggml-common.h (the block layouts and codebooks) only.  CUDA: mma.sync;
    # HIP: WMMA on gfx11 / gfx12 (MMQ stays the default there).
    add_library(strata_moe_own STATIC src/prefill/moe_own.cu src/prefill/q8_dense.cu)
    target_include_directories(strata_moe_own PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                               PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml ${_strata_gpu_include_directories})
    target_link_libraries(strata_moe_own PUBLIC ${_strata_gpu_runtime_target})
    target_link_libraries(strata_engine PUBLIC strata_moe_own)
    # the prompt path's dense int8 product (include/strata/prefill/q8_dense.hpp) against FP64
    add_executable(q8_dense_parity src/prefill/q8_dense_parity.cpp)
    target_include_directories(q8_dense_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(q8_dense_parity PRIVATE strata_moe_own ${_strata_gpu_runtime_target})
    target_compile_definitions(strata_engine PUBLIC STRATA_MOE_OWN=1)
  endif()
  if(STRATA_ENABLE_HIP)
    # glm_prefill.cu (strata_engine) multiplies with strata::prefill::Gemm on HIP (hipBLASLt): every target that links
    # the engine alone (file_expert_source_test, hip_expert_cache_staging) needs the prefill library too
    target_link_libraries(strata_engine PUBLIC strata_prefill)
  endif()
  if(STRATA_ENABLE_HIP AND STRATA_HIPBLASLT_AVAILABLE)
    target_compile_definitions(strata_prefill PRIVATE STRATA_HIPBLASLT_AVAILABLE=1)
    target_link_libraries(strata_prefill PRIVATE roc::hipblaslt)

    add_executable(tune_hipblaslt tools/hip/tune_hipblaslt.cpp)
    target_link_libraries(tune_hipblaslt PRIVATE hip::host roc::hipblas roc::hipblaslt)
  endif()

  add_executable(strata src/program/generate.cpp)
  target_include_directories(strata PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(strata PRIVATE strata_engine strata_prefill strata_spec ${_strata_gpu_runtime_target})
  # the program is `abyss` (abyss.exe) from v1.3.164; the target keeps its name (--target strata), and `strata` stays
  # beside it as an alias for configs and scripts that name the old file (cmake/engine_alias.cmake)
  set_target_properties(strata PROPERTIES OUTPUT_NAME abyss)
  add_custom_command(TARGET strata POST_BUILD
                     COMMAND ${CMAKE_COMMAND} -DENGINE=$<TARGET_FILE:strata> -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/engine_alias.cmake
                     VERBATIM)
  # abyss-vision: Abyss's own image encoders for Ling-3.x's (ling3vl), Qwen4's (qwen3vl_merger), Inkling 2's
  # (inkling2v) and DeepSeek V4.1's (deepseek41v, native Maya port) mmproj - strata-vision's protocol, cuBLAS/hipBLAS,
  # no llama.cpp (src/vision/abyss_vision.cu; the server prepares the pictures).  Built for HIP as well as CUDA.
  if(STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP)
    add_executable(abyss_vision src/vision/abyss_vision.cu src/vision/dsv41_vision.cu)
    target_include_directories(abyss_vision PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(abyss_vision PRIVATE strata_artifact ${_strata_gpu_runtime_target} ${_strata_gpu_blas_target})
    set_target_properties(abyss_vision PROPERTIES OUTPUT_NAME abyss-vision)
  endif()
  # abyss --gpu-tune: the per-GPU kernel choices measured on this GPU without a model (src/program/gpu_tune.cpp)
  add_executable(abyss_gpu_tune src/program/gpu_tune.cpp)
  target_include_directories(abyss_gpu_tune PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(abyss_gpu_tune PRIVATE strata_kernels ${_strata_gpu_runtime_target})

  # the iGPU lane (src/igpu/igpu_lane.cpp, STRATA_GLM_IGPU=1): glm_fast's expert kernels built by ROCm's hipcc into
  # libabyss_igpu.so beside the engine, which loads it at run time - a separate compiler, so CUDA and HIP never
  # meet in one translation unit.  A HIP engine on a discrete Radeon loads it too: one HIP runtime, the lane on the
  # integrated GPU.  Skipped (the CPU lane only) when hipcc is not found.
  option(STRATA_IGPU_LANE "Build libabyss_igpu.so for an AMD APU's integrated GPU (needs ROCm's hipcc)" ON)
  set(STRATA_IGPU_ARCH "gfx1151" CACHE STRING "The iGPU lane's HIP target (gfx1151: Ryzen AI Max / Radeon 8060S)")
  if((STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP) AND STRATA_IGPU_LANE AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    find_program(STRATA_HIPCC hipcc HINTS $ENV{ROCM_PATH}/bin /opt/rocm/bin)
    if(STRATA_HIPCC)
      get_filename_component(_strata_rocm_bin "${STRATA_HIPCC}" DIRECTORY)
      get_filename_component(_strata_rocm "${_strata_rocm_bin}" DIRECTORY)
      set(_strata_igpu_so "${CMAKE_CURRENT_BINARY_DIR}/libabyss_igpu.so")
      # a HIP engine's GPU is visible to the lane's HIP too, and HIP refuses a library's kernels on every device
      # when one visible device has no code object in it: the engine's targets as well (only the iGPU runs them)
      set(_strata_igpu_archs ${STRATA_IGPU_ARCH})
      if(STRATA_ENABLE_HIP)
        list(APPEND _strata_igpu_archs ${CMAKE_HIP_ARCHITECTURES})
        list(REMOVE_DUPLICATES _strata_igpu_archs)
      endif()
      list(TRANSFORM _strata_igpu_archs PREPEND "--offload-arch=" OUTPUT_VARIABLE _strata_igpu_offload)
      add_custom_command(OUTPUT "${_strata_igpu_so}"
        COMMAND "${STRATA_HIPCC}" -O3 -std=c++20 ${_strata_igpu_offload} -fPIC -shared -fvisibility=hidden
                -Wl,-Bsymbolic -Wl,--no-undefined "-Wl,-rpath,${_strata_rocm}/lib"
                -DSTRATA_USE_HIP=1 -D__HIP_PLATFORM_AMD__=1
                -I${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml -I${CMAKE_CURRENT_SOURCE_DIR}/include
                -I${CMAKE_CURRENT_SOURCE_DIR}/include/strata/hip_compat
                -include ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/hip_compat/cuda_runtime.h
                -x hip ${CMAKE_CURRENT_SOURCE_DIR}/src/igpu/igpu_lane.cpp ${CMAKE_CURRENT_SOURCE_DIR}/src/igpu/igpu_fused.cu
                ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cuda/exl3.cu ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cuda/exl3_legacy.cu
                ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cuda/token_ban.cu
                -o "${_strata_igpu_so}"
        DEPENDS src/igpu/igpu_lane.cpp src/igpu/igpu_fused.cu src/igpu/igpu_fused.h src/kernels/cuda/glm_fast.cu include/strata/kernels/glm_fast.hpp
                src/kernels/cuda/exl3.cu src/kernels/cuda/exl3_legacy.cu include/strata/kernels/exl3.hpp
                src/kernels/cuda/token_ban.cu include/strata/kernels/token_ban.hpp
                include/strata/igpu/igpu_lane.h
        COMMENT "Building the iGPU lane (libabyss_igpu.so, ${_strata_igpu_archs})"
        VERBATIM)
      add_custom_target(abyss_igpu ALL DEPENDS "${_strata_igpu_so}")
      add_dependencies(strata abyss_igpu)   # (./abyss.sh builds the strata target)
    else()
      message(STATUS "Abyss: no hipcc found - the iGPU lane (libabyss_igpu.so) is not built")
    endif()
  endif()

  if(STRATA_ENABLE_HIP)
    enable_testing()
    set(_strata_hip_tests)
    add_executable(hip_expert_kernel_bench tests/hip/expert_kernel_bench.cpp)
    target_include_directories(hip_expert_kernel_bench PRIVATE third_party/ggml)
    target_link_libraries(hip_expert_kernel_bench PRIVATE strata_kernels strata_hip_runtime)
    add_test(NAME hip_expert_kernel_parity COMMAND hip_expert_kernel_bench --parity-only)
    add_executable(hip_mvn_rows tests/hip/mvn_rows.cpp)
    target_include_directories(hip_mvn_rows PRIVATE third_party/ggml)
    target_link_libraries(hip_mvn_rows PRIVATE strata_kernels strata_hip_runtime)
    add_test(NAME hip_mvn_rows COMMAND hip_mvn_rows)
    # the route's top-k by ranks over the block against one wave's scan: the same ids
    add_executable(hip_route_topk src/kernels/topk_parity.cpp)
    target_link_libraries(hip_route_topk PRIVATE strata_kernels strata_hip_runtime)
    add_test(NAME hip_route_topk COMMAND hip_route_topk 4000)
    add_executable(hip_norm_long tests/hip/norm_long.cpp)
    target_link_libraries(hip_norm_long PRIVATE strata_kernels strata_hip_runtime)
    add_test(NAME hip_norm_long COMMAND hip_norm_long)
    set_tests_properties(hip_expert_kernel_parity PROPERTIES TIMEOUT 120)
    # the Decode expert helper (STRATA_GLM_EXPERT_HELPER, #77) without a model: its answers against the same kernels
    # on the model's GPU - two visible cards, or the helper on the one card itself (`hip_expert_helper --bench` times it)
    add_executable(hip_expert_helper tests/hip/expert_helper.cpp)
    target_include_directories(hip_expert_helper PRIVATE third_party/ggml)
    target_link_libraries(hip_expert_helper PRIVATE strata_kernels strata_hip_runtime)
    add_test(NAME hip_expert_helper COMMAND hip_expert_helper)
    list(APPEND _strata_hip_tests hip_expert_helper)
    add_executable(hip_expert_cache_staging tests/hip/expert_cache_staging.cpp)
    target_link_libraries(hip_expert_cache_staging PRIVATE strata_engine)
    add_test(NAME hip_expert_cache_staging COMMAND hip_expert_cache_staging)
    list(APPEND _strata_hip_tests hip_expert_cache_staging)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/intrinsics.cpp")
      add_executable(hip_intrinsics tests/hip/intrinsics.cpp)
      target_link_libraries(hip_intrinsics PRIVATE strata_hip_runtime)
      add_test(NAME hip_intrinsics COMMAND hip_intrinsics)
      list(APPEND _strata_hip_tests hip_intrinsics)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/handoff.cpp")
      add_executable(hip_handoff tests/hip/handoff.cpp)
      target_link_libraries(hip_handoff PRIVATE strata_kernels strata_hip_runtime)
      add_test(NAME hip_handoff COMMAND hip_handoff)
      list(APPEND _strata_hip_tests hip_handoff)
      add_executable(hip_glm_handoff tests/hip/glm_handoff.cpp)
      target_link_libraries(hip_glm_handoff PRIVATE strata_kernels strata_hip_runtime)
      add_test(NAME hip_glm_handoff COMMAND hip_glm_handoff)
      list(APPEND _strata_hip_tests hip_glm_handoff)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/glm_prefill_attention.cpp")
      add_executable(hip_glm_prefill_attention tests/hip/glm_prefill_attention.cpp)
      target_link_libraries(hip_glm_prefill_attention PRIVATE strata_kernels strata_hip_runtime)
      add_test(NAME hip_glm_prefill_attention COMMAND hip_glm_prefill_attention)
      list(APPEND _strata_hip_tests hip_glm_prefill_attention)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/prompt_attn_amd.cpp")
      add_executable(hip_prompt_attn_amd tests/hip/prompt_attn_amd.cpp)
      target_link_libraries(hip_prompt_attn_amd PRIVATE strata_kernels strata_hip_runtime)
      add_test(NAME hip_prompt_attn_amd COMMAND hip_prompt_attn_amd)
      list(APPEND _strata_hip_tests hip_prompt_attn_amd)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/q35_attn_window.cpp")
      add_executable(hip_q35_attn_window tests/hip/q35_attn_window.cpp)
      target_link_libraries(hip_q35_attn_window PRIVATE strata_kernels strata_hip_runtime)
      add_test(NAME hip_q35_attn_window COMMAND hip_q35_attn_window)
      list(APPEND _strata_hip_tests hip_q35_attn_window)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/native_qsa_score.cpp")
      add_executable(hip_native_qsa_score tests/hip/native_qsa_score.cpp)
      target_link_libraries(hip_native_qsa_score PRIVATE strata_kernels strata_hip_runtime)
      add_test(NAME hip_native_qsa_score COMMAND hip_native_qsa_score)
      list(APPEND _strata_hip_tests hip_native_qsa_score)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/qsa_block_scores.cpp")
      add_executable(hip_qsa_block_scores tests/hip/qsa_block_scores.cpp)
      target_link_libraries(hip_qsa_block_scores PRIVATE strata_kernels strata_hip_runtime)
      add_test(NAME hip_qsa_block_scores COMMAND hip_qsa_block_scores)
      list(APPEND _strata_hip_tests hip_qsa_block_scores)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/hc4_gate_mix.cpp")
      add_executable(hip_hc4_gate_mix tests/hip/hc4_gate_mix.cpp)
      target_link_libraries(hip_hc4_gate_mix PRIVATE strata_kernels strata_hip_runtime)
      add_test(NAME hip_hc4_gate_mix COMMAND hip_hc4_gate_mix)
      list(APPEND _strata_hip_tests hip_hc4_gate_mix)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/route_wave.cpp")
      add_executable(hip_route_wave tests/hip/route_wave.cpp)
      target_link_libraries(hip_route_wave PRIVATE strata_kernels strata_hip_runtime)
      add_test(NAME hip_route_wave COMMAND hip_route_wave)
      list(APPEND _strata_hip_tests hip_route_wave)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/prefill_native_batch.cpp")
      add_executable(hip_prefill_native_batch tests/hip/prefill_native_batch.cpp)
      target_link_libraries(hip_prefill_native_batch PRIVATE strata_kernels strata_hip_runtime)
      add_test(NAME hip_prefill_native_batch COMMAND hip_prefill_native_batch)
      list(APPEND _strata_hip_tests hip_prefill_native_batch)
    endif()
    add_test(NAME hip_own_gemm_test COMMAND hip_own_gemm_test)
    list(APPEND _strata_hip_tests hip_own_gemm_test)
    if(STRATA_HIPBLASLT_AVAILABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/prefill_hipblaslt_gemm.cpp")
      add_executable(hip_prefill_hipblaslt_gemm tests/hip/prefill_hipblaslt_gemm.cpp)
      target_include_directories(hip_prefill_hipblaslt_gemm PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/prefill")
      target_link_libraries(hip_prefill_hipblaslt_gemm PRIVATE strata_prefill strata_hip_runtime roc::hipblaslt roc::hipblas)
      add_test(NAME hip_prefill_hipblaslt_gemm COMMAND hip_prefill_hipblaslt_gemm)
      set_tests_properties(hip_prefill_hipblaslt_gemm PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
      list(APPEND _strata_hip_tests hip_prefill_hipblaslt_gemm)
    endif()
    if(_strata_hip_tests)
      set_tests_properties(${_strata_hip_tests} PROPERTIES TIMEOUT 60)
    endif()
    if(TARGET hip_prefill_native_batch)
      set_tests_properties(hip_prefill_native_batch PROPERTIES TIMEOUT 120)
    endif()
    if(TARGET hip_prefill_hipblaslt_gemm)
      # (hipBLASLt's solution dispatch is the library path's)
      set_tests_properties(hip_prefill_hipblaslt_gemm PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77
                           ENVIRONMENT "STRATA_HIP_OWN_GEMM=0")
    endif()
  endif()

  add_executable(dequant_s2_parity src/kernels/dequant_s2_parity.cpp)
  # The tests are HOST C++ files that call cudaMalloc/cudaMemcpy themselves, so they need the toolkit headers
  # and cudart explicitly: enabling the CUDA language gives those to .cu sources automatically, but a .cpp
  # target is just a C++ target and gets neither.
  target_include_directories(dequant_s2_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(dequant_s2_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME dequant_s2_parity COMMAND dequant_s2_parity --selftest)

  add_executable(s2_gemv_parity src/kernels/s2_gemv_parity.cpp)
  target_include_directories(s2_gemv_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(s2_gemv_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME s2_gemv_parity COMMAND s2_gemv_parity --selftest)

  add_executable(iq_parity src/kernels/iq_parity.cpp)
  target_include_directories(iq_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(iq_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_executable(iq1_s_parity src/kernels/iq1_s_parity.cpp)
  target_include_directories(iq1_s_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(iq1_s_parity PRIVATE strata_kernels strata_kernels_cpu ${_strata_gpu_runtime_target})
  add_test(NAME iq1_s_parity COMMAND iq1_s_parity)
  # not a ctest: needs 2 GPUs + peer access; run by hand when a driver wedges on P2P (see NEXT-STEPS.md)
  add_executable(peer_probe src/kernels/peer_probe.cu)
  target_include_directories(peer_probe PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(peer_probe PRIVATE ${_strata_gpu_runtime_target})
  add_executable(shared_expert_parity src/kernels/shared_expert_parity.cpp)
  target_include_directories(shared_expert_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(shared_expert_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME shared_expert_parity COMMAND shared_expert_parity --selftest)

  add_executable(gr_parity src/kernels/gr_parity.cpp)
  target_include_directories(gr_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(gr_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME gr_parity COMMAND gr_parity --selftest)

  add_executable(glm_hc_parity src/kernels/glm_hc_parity.cpp)
  target_include_directories(glm_hc_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(glm_hc_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME glm_hc_parity COMMAND glm_hc_parity --selftest)

  add_executable(router_sigmoid_parity src/kernels/router_sigmoid_parity.cpp)
  target_include_directories(router_sigmoid_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(router_sigmoid_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME router_sigmoid_parity COMMAND router_sigmoid_parity --selftest)

  add_executable(glm_kda_parity src/kernels/glm_kda_parity.cpp)
  target_include_directories(glm_kda_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(glm_kda_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME glm_kda_parity COMMAND glm_kda_parity --selftest)

  add_executable(glm_ffn_parity src/kernels/glm_ffn_parity.cpp)
  target_include_directories(glm_ffn_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(glm_ffn_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME glm_ffn_parity COMMAND glm_ffn_parity --selftest)

  add_executable(glm_dsa_parity src/kernels/glm_dsa_parity.cpp)
  target_include_directories(glm_dsa_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(glm_dsa_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME glm_dsa_parity COMMAND glm_dsa_parity --selftest)

  add_executable(glm_layer_parity src/kernels/glm_layer_parity.cpp)
  target_include_directories(glm_layer_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(glm_layer_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME glm_layer_parity COMMAND glm_layer_parity --selftest)
  set_tests_properties(glm_layer_parity PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

  # On HIP the GLM prompt GEMMs can go through strata::prefill::Gemm (hipBLASLt), so the GLM binaries link
  # strata_prefill after strata_engine, as `strata` does.
  if(STRATA_ENABLE_HIP)
    set(_strata_gpu_glm_libs strata_engine strata_prefill)
  else()
    set(_strata_gpu_glm_libs strata_engine)
  endif()
  add_executable(glm_model_test src/core/glm_model_test.cpp)
  target_include_directories(glm_model_test PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(glm_model_test PRIVATE ${_strata_gpu_glm_libs} ${_strata_gpu_runtime_target})
  add_test(NAME glm_model_test COMMAND glm_model_test --selftest)
  set_tests_properties(glm_model_test PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

  # the 45-layer big fixture: its 1.2 GB GGUF is generated into the build tree by a ctest
  # fixture (far too large to commit); the f64 expectation IS committed (data/glm5-big-dumps)
  add_executable(glm_model_big_test src/core/glm_model_big_test.cpp)
  if(NOT WIN32)   # pread / unistd.h
    add_executable(glm_cpu_bench src/core/glm_cpu_bench.cpp)
    target_link_libraries(glm_cpu_bench PRIVATE strata_kernels_cpu)
  endif()
  add_executable(glm_pack_test src/core/glm_pack_test.cpp)
  target_include_directories(glm_pack_test PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(glm_pack_test PRIVATE ${_strata_gpu_glm_libs} ${_strata_gpu_runtime_target})
  target_include_directories(glm_model_big_test PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(glm_model_big_test PRIVATE ${_strata_gpu_glm_libs} ${_strata_gpu_runtime_target})
  find_program(STRATA_PYTHON3 python3)
  # the generator needs numpy: the repo's own venv (setup's .venv) has it where the system python may not (a fresh
  # Ubuntu, the DGX Spark); without numpy both tests report SKIPPED (exit 77) with the reason, not a failure
  set(_strata_fixture_python "${STRATA_PYTHON3}")
  foreach(_venv_py IN ITEMS "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python3" "${CMAKE_CURRENT_SOURCE_DIR}/.venv/Scripts/python.exe")
    if(EXISTS "${_venv_py}")
      set(_strata_fixture_python "${_venv_py}")
      break()
    endif()
  endforeach()
  if(_strata_fixture_python)
    add_test(NAME glm_model_big_gen
             COMMAND ${_strata_fixture_python} ${CMAKE_CURRENT_SOURCE_DIR}/tools/glm_big_fixture.py
                     --out ${CMAKE_CURRENT_BINARY_DIR}/glm5-big-fixture.gguf)
    set_tests_properties(glm_model_big_gen PROPERTIES FIXTURES_SETUP glm5_big_gguf SKIP_RETURN_CODE 77)
    add_test(NAME glm_model_big_test
             COMMAND glm_model_big_test ${CMAKE_CURRENT_BINARY_DIR}/glm5-big-fixture.gguf)
    set_tests_properties(glm_model_big_test PROPERTIES
                         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                         FIXTURES_REQUIRED glm5_big_gguf SKIP_RETURN_CODE 77)
  endif()

  add_executable(gdn_parity src/kernels/gdn_parity.cpp)
  target_include_directories(gdn_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(gdn_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME gdn_parity COMMAND gdn_parity --selftest)

  add_executable(s2_gemv_q8_parity src/kernels/s2_gemv_q8_parity.cpp)
  target_include_directories(s2_gemv_q8_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(s2_gemv_q8_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME s2_gemv_q8_parity COMMAND s2_gemv_q8_parity --selftest)

  add_executable(sampler_parity src/kernels/sampler_parity.cpp)
  target_include_directories(sampler_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(sampler_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME sampler_parity COMMAND sampler_parity --selftest)

  add_executable(rope_parity src/kernels/rope_parity.cpp)
  target_include_directories(rope_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(rope_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME rope_parity COMMAND rope_parity --selftest)

  add_executable(quantize_act_parity src/kernels/quantize_act_parity.cpp)
  target_include_directories(quantize_act_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(quantize_act_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME quantize_act_parity COMMAND quantize_act_parity --selftest)

  add_executable(router_top10_parity src/kernels/router_top10_parity.cpp)
  target_include_directories(router_top10_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(router_top10_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME router_top10_parity COMMAND router_top10_parity --selftest)

  add_executable(s_gemv_parity src/kernels/s_gemv_parity.cpp)
  target_include_directories(s_gemv_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(s_gemv_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME s_gemv_parity COMMAND s_gemv_parity --selftest)

  add_executable(elementwise_parity src/kernels/elementwise_parity.cpp)
  target_include_directories(elementwise_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(elementwise_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME elementwise_parity COMMAND elementwise_parity --selftest)

  add_executable(bf16_gemv_parity src/kernels/bf16_gemv_parity.cpp)
  target_include_directories(bf16_gemv_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(bf16_gemv_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME bf16_gemv_parity COMMAND bf16_gemv_parity --selftest)

  add_executable(s_gemv_q8k_parity src/kernels/s_gemv_q8k_parity.cpp)
  target_include_directories(s_gemv_q8k_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(s_gemv_q8k_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME s_gemv_q8k_parity COMMAND s_gemv_q8k_parity --selftest)

  add_executable(qsa_parity src/kernels/qsa_parity.cpp)
  target_include_directories(qsa_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(qsa_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME qsa_parity COMMAND qsa_parity --selftest)

  # ---- P2.S4: the PLE n-gram hash, the IQ4_NL table read, and the PLE block ----
  # `ngram.cpp` is host-only but lives in `strata_kernels` because `ple.cu` shares its geometry constants, and
  # splitting them across two libraries would only add a layer.
  #
  # The pack, the original GGUF and the ggml capture are all REQUIRED inputs: this test's oracles are real
  # artifacts, so the working directory is pinned to the source tree and a missing input is a hard error
  # INSIDE the test.  A test that passes by finding nothing to compare is the failure mode this project keeps
  # re-learning.
  if(STRATA_NATIVE_EXPERTS AND STRATA_GGML)   # (ggml-base's dequantizers as the oracle)
    add_executable(embed_rows_parity src/kernels/embed_rows_parity.cpp)
    target_include_directories(embed_rows_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(embed_rows_parity PRIVATE strata_kernels ggml-base ${_strata_gpu_runtime_target})
    add_test(NAME embed_rows_parity COMMAND embed_rows_parity)
    set_tests_properties(embed_rows_parity PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  add_executable(ple_rows_test src/kernels/ple_rows_test.cpp)
  target_include_directories(ple_rows_test PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(ple_rows_test PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME ple_rows_test COMMAND ple_rows_test)
  add_executable(ple_parity src/kernels/ple_parity.cpp)
  target_include_directories(ple_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(ple_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  set(STRATA_PLE_FIXTURE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro" CACHE PATH
      "Directory containing required ple_in.bin and ple_out.bin parity fixtures")
  add_test(NAME ple_parity COMMAND ple_parity --selftest
    --in "${STRATA_PLE_FIXTURE_DIR}/ple_in.bin" --out "${STRATA_PLE_FIXTURE_DIR}/ple_out.bin"
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  # (an ABSENT input - a checkout without the Qwen3.8 Q2_0 GGUF / pack / capture, e.g. a CI box or a DGX Spark - is
  # reported SKIPPED, exit 77, naming the file; one that is present but wrong still fails)
  set_tests_properties(ple_parity PROPERTIES SKIP_RETURN_CODE 77)

  # Plan v0.3 P7: INT8 KV storage vs a host reference and vs the FP16 path (GPU, synthetic, no model).
  add_executable(kv_q8_parity src/kernels/kv_q8_parity.cpp)
  target_include_directories(kv_q8_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(kv_q8_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME kv_q8_parity COMMAND kv_q8_parity)

  # KV streaming (docs/kv-streaming-design.md): streamed vs resident attention, bitwise (GPU, synthetic, no model).
  add_executable(kv_stream_parity src/kernels/kv_stream_parity.cpp)
  target_include_directories(kv_stream_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(kv_stream_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME kv_stream_parity COMMAND kv_stream_parity)

  # PR #120: the hybrid K8V4 KV (INT8 K + rotated Q4_0 V) vs host references (GPU, synthetic, no model).
  add_executable(kv_hybrid_parity src/kernels/kv_hybrid_parity.cpp)
  target_include_directories(kv_hybrid_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(kv_hybrid_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME kv_hybrid_parity COMMAND kv_hybrid_parity)
  # PR #21: Q4_0 KV with Walsh-Hadamard rotation vs a host reference (GPU, synthetic, no model).
  add_executable(kv_q4_parity src/kernels/kv_q4_parity.cpp)
  target_include_directories(kv_q4_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(kv_q4_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME kv_q4_parity COMMAND kv_q4_parity)
  add_executable(cvec_parity src/kernels/cvec_parity.cpp)
  target_include_directories(cvec_parity PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(cvec_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME cvec_parity COMMAND cvec_parity)

  # Plan v0.3 P3: native MMVQ for 1..8 tokens (bitwise selftest + --bench timing); synthetic data, no model.
  if(STRATA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/native_mmvq_multi.cpp")
  add_executable(native_mmvq_multi bench/micro/native_mmvq_multi.cpp)
  target_include_directories(native_mmvq_multi PRIVATE ${_strata_gpu_include_directories})
  target_link_libraries(native_mmvq_multi PRIVATE strata_kernels ${_strata_gpu_runtime_target})
  add_test(NAME native_mmvq_multi COMMAND native_mmvq_multi --selftest)
  endif()


  # The GPU test runs ON THE TARGET PC. `--selftest` allocates
  # and writes real VRAM, so a machine without a device fails this test rather than skipping it silently -
  # which is correct: an engine that targets one GPU should not report a pass for having no GPU.
  if(STRATA_ENABLE_CUDA)
    add_test(NAME cuda_device_selftest COMMAND strata-device --selftest)
  else()
    add_test(NAME hip_device_selftest COMMAND strata-device --selftest)
  endif()

  # ---- P2.S5: the GraphRegistry --------------------------------------------------
  # A .cu because the test needs real kernels to capture; it links `strata_core` and not `strata_kernels`,
  # because what it exercises is the capture machinery and not any kernel in it.
  if(STRATA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/graph_registry_test.cu")
    add_executable(graph_registry_test bench/micro/graph_registry_test.cu)
    target_include_directories(graph_registry_test PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(graph_registry_test PRIVATE strata_core ${_strata_gpu_runtime_target})
    add_test(NAME graph_registry_test COMMAND graph_registry_test)
  endif()

  # ---- P2.S5's GATE: is a device<->pinned-memory handoff graph-capturable? --------------------
  # The doorbell protocol puts the D2H of `x_f` and the miss list INSIDE G[l] - that is the whole overlap.  The
  # phase doc says to verify this "before building on it", and this project has already lost two rounds to
  # building first (a memory-only spin that DEADLOCKS on Windows, and a `cudaEventRecord` inside a capture that
  # is SILENTLY DROPPED).  It links only cudart: it is about the capture machinery, not about any kernel.
  if(STRATA_ENABLE_CUDA AND STRATA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/pinned_capture.cu")
    add_executable(pinned_capture bench/micro/pinned_capture.cu)
    target_include_directories(pinned_capture PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(pinned_capture PRIVATE ${_strata_gpu_runtime_target})
    add_test(NAME pinned_capture COMMAND pinned_capture)
  endif()

  # Tells tests/CMakeLists.txt to add the CUDA-dependent Catch2 target.  It cannot be declared there
  # unconditionally: tests/ is added at the end of this file, but the flag has to be known before it runs.
  if(STRATA_ENABLE_CUDA)
    set(STRATA_CUDA_TESTS ON)
  endif()
endif()

# ---- strata_kernels_cpu (P2.S3) ----
#
# A SEPARATE LIBRARY from `strata_kernels`, and `/arch:AVX512` is set on the SOURCE rather than on the target
# so that the flag applies only to the TU that needs it.  Both parts matter:
#
#   * the CPU expert kernel uses `_mm256_dpbusd_epi32` (AVX512-VNNI) and `_mm256_multishift_epi64_epi8`
#     (AVX512-VBMI); without the flag MSVC reports undeclared intrinsics and never mentions AVX-512;
#   * a TU compiled WITH `/arch:AVX512` may use AVX-512 in ANY of its code, so the scalar fallback and the
#     test drivers must NOT be in it - otherwise the fallback is not a fallback, it is the same bet with
#     worse opt-out.  `cpu_require_expert_support()` therefore refuses at startup on a CPU without the
#     features, and the fallback exists for tests, exactly as P2.S3 specifies.
# Plan v0.3 P6: speculation components that need no GPU.
add_library(strata_spec STATIC src/spec/suffix_drafter.cpp src/spec/controller.cpp src/spec/draft_policy.cpp)
target_include_directories(strata_spec PUBLIC include)
if(STRATA_BUILD_TESTS)
  add_executable(suffix_drafter_test src/spec/suffix_drafter_test.cpp)
  target_link_libraries(suffix_drafter_test PRIVATE strata_spec)
  add_test(NAME suffix_drafter_test COMMAND suffix_drafter_test)
  add_executable(controller_test src/spec/controller_test.cpp)
  target_link_libraries(controller_test PRIVATE strata_spec)
  add_test(NAME controller_test COMMAND controller_test)
  add_executable(draft_policy_test src/spec/draft_policy_test.cpp)
  target_link_libraries(draft_policy_test PRIVATE strata_spec)
  add_test(NAME draft_policy_test COMMAND draft_policy_test)
  # the serve loop's conversation-cache retention policy (header-only, no library to link)
  add_executable(conv_cache_test src/program/conv_cache_test.cpp)
  target_include_directories(conv_cache_test PRIVATE include)
  add_test(NAME conv_cache_test COMMAND conv_cache_test)
  # the conversation slots' store (header-only: a fake model's state through RAM, disk and a kept folder)
  add_executable(conv_slots_test src/program/conv_slots_test.cpp)
  target_include_directories(conv_slots_test PRIVATE include)
  find_package(Threads REQUIRED)
  target_link_libraries(conv_slots_test PRIVATE Threads::Threads)
  add_test(NAME conv_slots_test COMMAND conv_slots_test)
endif()

if(STRATA_X86)
  add_library(strata_kernels_cpu STATIC src/kernels/cpu/expert.cpp src/kernels/cpu/pool.cpp
              src/kernels/cpu/expert_layout.cpp src/kernels/cpu/q2_avx2.cpp src/kernels/cpu/exl3_ref.cpp
              src/kernels/cpu/exl3_cpu.cpp src/kernels/cpu/fitq_cpu.cpp)
else()
  # not x86: the probes answer no and expert_portable.cpp stands in for expert.cpp and every AVX kernel file
  add_library(strata_kernels_cpu STATIC src/kernels/cpu/expert_portable.cpp src/kernels/cpu/pool.cpp
              src/kernels/cpu/expert_layout.cpp src/kernels/cpu/exl3_ref.cpp src/kernels/cpu/exl3_cpu.cpp
              src/kernels/cpu/fitq_cpu.cpp)
endif()
target_include_directories(strata_kernels_cpu PUBLIC include)
# the GGUF types without ggml (include/strata/qtypes.hpp) and the CPU experts' own dot products and activation
# quantizers (own_dot.hpp; ggml_cpu_oracle.cpp is ggml-cpu's, compiled in only with STRATA_GGML): no FP contraction -
# their float steps are the ones written (own_dot_body.hpp)
target_sources(strata_kernels_cpu PRIVATE src/kernels/qtypes.cpp src/kernels/cpu/own_dot.cpp
                                         src/kernels/cpu/ggml_cpu_oracle.cpp)
target_include_directories(strata_kernels_cpu PRIVATE third_party/ggml)
if(STRATA_X86)
  target_sources(strata_kernels_cpu PRIVATE src/kernels/cpu/own_dot_avx2.cpp)
endif()
if(MSVC)
  set_source_files_properties(src/kernels/qtypes.cpp src/kernels/cpu/own_dot.cpp PROPERTIES COMPILE_OPTIONS "/fp:precise")
  set_source_files_properties(src/kernels/cpu/own_dot_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:precise")
else()
  set_source_files_properties(src/kernels/qtypes.cpp src/kernels/cpu/own_dot.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  if(STRATA_X86)
    set_source_files_properties(src/kernels/cpu/own_dot_avx2.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx2;-mfma;-mf16c;-ffp-contract=off")
  endif()
endif()
# Plan v0.3 P6: only the kernel files get the AVX-512 / AVX2 flags; the pool and the probe run on any x86-64,
# and the engine picks the kernels at run time (cpu_avx512_ok).
if(NOT STRATA_X86)
  # (no AVX kernel sources to give flags to)
elseif(MSVC)
  set_source_files_properties(src/kernels/cpu/expert.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  set_source_files_properties(src/kernels/cpu/fitq_cpu.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:precise")
else()
  # GCC/Clang spell it differently, and `-mavx512vnni` alone is not enough: VBMI is a separate feature bit.
  set_source_files_properties(src/kernels/cpu/expert.cpp
                              PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
  set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  set_source_files_properties(src/kernels/cpu/fitq_cpu.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mavxvnni;-ffp-contract=off")
endif()
find_package(Threads REQUIRED)
target_link_libraries(strata_kernels_cpu PUBLIC Threads::Threads)

# ---- plan v0.3 P6: the i-quant models' CPU experts (IQ2_XS / IQ3_XXS files) ----
#
# The CPU computes a native expert with Strata's own dot products (src/kernels/cpu/own_dot*.cpp): the arithmetic of
# the x86 AVX2 dots of ggml-cpu, so an IQ weight means exactly what it means in llama.cpp.
#
# STRATA_GGML=ON (the default while the move off llama.cpp goes on) still builds ggml (ggml-base, ggml-cpu) static
# from a llama.cpp checkout - a local one with -DSTRATA_GGML_DIR=..., otherwise the pinned upstream commit
# (third_party/ggml/VERSION.txt) - for the old CPU path (STRATA_CPU_GGML=1) and the parity tests' oracles.
# STRATA_GGML=OFF builds no ggml library.  The MMQ prompt kernels (CUDA, and HIP's STRATA_PREFILL_MMQ) still compile
# ggml-cuda's sources from the checkout until Strata has its own (worklog: no-llamacpp); a CPU-only build fetches
# nothing.
option(STRATA_NATIVE_EXPERTS "Native (GGUF-form) CPU experts" ON)
option(STRATA_GGML "Build llama.cpp's ggml libraries (the old CPU dots, STRATA_CPU_GGML=1, and test oracles)" ON)
# STRATA_MMQ=OFF (CUDA): no ggml-cuda sources either - the prompt path's experts run on Strata's own int8 GEMM
# (src/prefill/moe_own.cu) for the weight types it covers and on the FP16 path for the rest.  With STRATA_GGML=OFF
# too, the build takes nothing from llama.cpp but third_party/ggml/ggml-common.h.
option(STRATA_MMQ "Build llama.cpp's MMQ prompt kernels on CUDA (OFF: Strata's own prompt GEMM only)" ON)
set(STRATA_GGML_DIR "" CACHE PATH "llama.cpp checkout to take ggml from (empty: fetch the pinned commit)")
if(STRATA_PREFILL_MMQ AND NOT STRATA_NATIVE_EXPERTS)
  message(FATAL_ERROR "STRATA_PREFILL_MMQ requires STRATA_NATIVE_EXPERTS=ON for GGML sources")
endif()
set(_strata_need_ggml_src OFF)
if(STRATA_NATIVE_EXPERTS AND (STRATA_GGML OR (STRATA_ENABLE_CUDA AND STRATA_MMQ) OR STRATA_PREFILL_MMQ))
  set(_strata_need_ggml_src ON)
endif()
if(_strata_need_ggml_src AND NOT STRATA_GGML_DIR)
  include(FetchContent)
  FetchContent_Declare(strata_llamacpp
    GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
    GIT_TAG 3cf03257f219afbe7334045ff7c6a06ac68c627d
    GIT_SHALLOW FALSE)
  FetchContent_GetProperties(strata_llamacpp)
  if(NOT strata_llamacpp_POPULATED)
    FetchContent_Populate(strata_llamacpp)
  endif()
endif()
if(STRATA_NATIVE_EXPERTS AND STRATA_GGML)
  enable_language(C)
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  set(GGML_STATIC ON CACHE BOOL "" FORCE)
  set(GGML_CUDA OFF CACHE BOOL "" FORCE)
  set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
  set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  if(STRATA_PORTABLE AND STRATA_X86)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    foreach(_f GGML_AVX GGML_AVX2 GGML_FMA GGML_F16C GGML_BMI2)
      set(${_f} ON CACHE BOOL "" FORCE)
    endforeach()
  elseif(STRATA_PORTABLE)
    # not x86: ggml's own baseline for the architecture (aarch64: armv8 + its default extensions), no x86 flags
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
  elseif(NOT STRATA_X86 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$" AND EXISTS "/proc/cpuinfo")
    # aarch64 Linux: ggml's GGML_NATIVE asks the compiler which -mcpu "native" is, and a GCC older than the core (GCC 13
    # on the DGX Spark's Cortex-X925 / A725) answers nothing - ggml then builds plain armv8-a: no dotprod, i8mm or fp16,
    # and its feature probes fail on "-mcpu=native+dotprod".  The CPU's own feature list instead: armv8.2-a plus what
    # /proc/cpuinfo says it has.  GB10, one expert's ggml-cpu dots on one core: Qwen3.8 IQ3_XXS/IQ4_NL 320 -> 241 us,
    # IQ2_XXS 1444 -> 1075, Q4_K 905 -> 522, bitwise the same results.  No +sve: ggml's SVE paths were no faster there
    # (128-bit SVE), Q4_K slower.  -DGGML_CPU_ARM_ARCH=<march> sets it by hand (kept as given).
    if(NOT GGML_CPU_ARM_ARCH)
      file(STRINGS "/proc/cpuinfo" _strata_arm_feat REGEX "^Features" LIMIT_COUNT 1)
      set(_strata_arm_arch "armv8.2-a")
      foreach(_pair IN ITEMS "asimddp:dotprod" "asimdhp:fp16" "i8mm:i8mm")
        string(REPLACE ":" ";" _pair "${_pair}")
        list(GET _pair 0 _flag)
        list(GET _pair 1 _ext)
        if(_strata_arm_feat MATCHES "[ \t]${_flag}( |$)")
          string(APPEND _strata_arm_arch "+${_ext}")
        endif()
      endforeach()
      set(GGML_CPU_ARM_ARCH "${_strata_arm_arch}" CACHE STRING "" FORCE)
    endif()
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    message(STATUS "Strata: ggml-cpu for this aarch64 CPU: -march=${GGML_CPU_ARM_ARCH}")
  else()
    set(GGML_NATIVE ON CACHE BOOL "" FORCE)
  endif()
  if(STRATA_GGML_DIR)
    add_subdirectory(${STRATA_GGML_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
  else()
    add_subdirectory(${strata_llamacpp_SOURCE_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
  endif()
endif()
if(STRATA_NATIVE_EXPERTS)
  # part of strata_kernels_cpu (the pool calls these and they call its CPU probe: one library, so GNU ld's
  # one-pass static linking has no cycle to resolve)
  target_sources(strata_kernels_cpu PRIVATE src/kernels/cpu/native_expert.cpp src/kernels/cpu/lane_q81.cpp
                                           src/kernels/cpu/lane_q81_gpu_tables.cpp src/kernels/cpu/fp4_colmajor.cpp)
  if(STRATA_X86)
    target_sources(strata_kernels_cpu PRIVATE src/kernels/cpu/iq_avx512.cpp src/kernels/cpu/iq_avx512_vbmi.cpp
                                             src/kernels/cpu/iq_avx2.cpp src/kernels/cpu/kq_avx512.cpp
                                             src/kernels/cpu/lane_q81_avx2.cpp)
  endif()
  target_include_directories(strata_kernels_cpu PRIVATE third_party/ggml)
  if(NOT STRATA_X86)
    # (expert_portable.cpp has the i-quant / K-quant kernels' entry points: no AVX sources)
  elseif(MSVC)
    set_source_files_properties(src/kernels/cpu/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    set_source_files_properties(src/kernels/cpu/iq_avx512_vbmi.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    set_source_files_properties(src/kernels/cpu/kq_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(src/kernels/cpu/lane_q81_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:precise")
    set_source_files_properties(src/kernels/cpu/lane_q81.cpp PROPERTIES COMPILE_OPTIONS "/fp:precise")
    set_source_files_properties(src/kernels/cpu/fp4_colmajor.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512;/fp:precise")
  else()
    # (no VNNI / VBMI needed - cpu_avx512bw_ok() is enough to run them; no FP contraction: their sums must take
    # ggml-cpu's float steps exactly, see iq_avx512.cpp)
    set_source_files_properties(src/kernels/cpu/iq_avx512.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mf16c;-mfma;-ffp-contract=off")
    set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
    # (lane_q81: the device's arithmetic - each product rounded on its own, as nvcc's kernels round them when it does
    # not contract; the scalar reference too)
    set_source_files_properties(src/kernels/cpu/lane_q81_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
    set_source_files_properties(src/kernels/cpu/lane_q81.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off"
                                COMPILE_DEFINITIONS "STRATA_LANE_Q81_VNNI=1")
    # (the same rows with AVX-VNNI's dpbusd: lane_q81_rows picks them on the CPUs that have it)
    target_sources(strata_kernels_cpu PRIVATE src/kernels/cpu/lane_q81_vnni.cpp)
    set_source_files_properties(src/kernels/cpu/lane_q81_vnni.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx2;-mfma;-mf16c;-mavxvnni;-ffp-contract=off")
    # (the register-lookup rows: VNNI and VBMI too - cpu_avx512_ok() picks them; no FP contraction, as above)
    set_source_files_properties(src/kernels/cpu/iq_avx512_vbmi.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma;-ffp-contract=off")
    # (the column-major FP4 down: one build, its scalar form where the CPU has no AVX-512 VNNI - see fp4_colmajor_ok)
    set_source_files_properties(src/kernels/cpu/fp4_colmajor.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma;-ffp-contract=off")
    # (AVX-512F/BW only: Skylake-SP Xeons have no VNNI, and this kernel does not need it)
    set_source_files_properties(src/kernels/cpu/kq_avx512.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mf16c;-mfma")
  endif()
  if(STRATA_GGML)
    # ggml-cpu stays linked as the old path (STRATA_CPU_GGML=1) and own_dot_test's oracle
    target_link_libraries(strata_kernels_cpu PUBLIC ggml-cpu ggml-base)
    target_compile_definitions(strata_kernels_cpu PRIVATE STRATA_HAVE_GGML_CPU=1)
  endif()
  target_compile_definitions(strata_kernels_cpu PUBLIC STRATA_NATIVE_EXPERTS=1)
  if(STRATA_BUILD_TESTS AND STRATA_GGML)   # (these take ggml-cpu's dots as the oracle)
    # GLM's split-base expert rows (the CPU lane on a GGUF's own gate/up/down tensors) vs the contiguous blob path
    add_executable(native_split_test src/kernels/cpu/native_split_test.cpp)
    target_link_libraries(native_split_test PRIVATE strata_kernels_cpu)
    add_test(NAME native_split_test COMMAND native_split_test)
    # the multi-token expert rows (iq_avx512 / iq_avx2) bit for bit against ggml-cpu's dot, and GLM's split rows for a
    # window of tokens against the same tokens one at a time
    add_executable(native_rows_exact_test src/kernels/cpu/native_rows_exact_test.cpp)
    target_link_libraries(native_rows_exact_test PRIVATE strata_kernels_cpu)
    add_test(NAME native_rows_exact_test COMMAND native_rows_exact_test)
    # the CPU lane's device-arithmetic rows (lane_q81) against the device's dot functions transcribed, every type
    add_executable(lane_q81_test src/kernels/cpu/lane_q81_test.cpp)
    target_link_libraries(lane_q81_test PRIVATE strata_kernels_cpu)
    target_include_directories(lane_q81_test PRIVATE third_party/ggml)
    add_test(NAME lane_q81_test COMMAND lane_q81_test)
    # the CPU lane's rows on NemoChonk-shaped experts (768 latent, 4096 hidden, ReLU^2, no gate role), its seven up /
    # down type pairs against a scalar reference; `nc_lane_test --bench [threads]`: an expert's time
    add_executable(nc_lane_test src/kernels/cpu/nc_lane_test.cpp)
    target_link_libraries(nc_lane_test PRIVATE strata_kernels_cpu)
    add_test(NAME nc_lane_test COMMAND nc_lane_test)
    set_tests_properties(nc_lane_test PROPERTIES TIMEOUT 900)
  endif()
  if(STRATA_ENABLE_CUDA AND NOT STRATA_MMQ)
    # no MMQ: the wrapper's ggml-free helpers and a stub (mmq::built() is false)
    add_library(strata_mmq STATIC src/prefill/moe_mmq_none.cu src/prefill/moe_mmq_util.cu)
    target_include_directories(strata_mmq PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_options(strata_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-use_fast_math>)
    target_link_libraries(strata_mmq PUBLIC strata_kernels_cpu ${_strata_gpu_runtime_target})
    target_link_libraries(strata_prefill PUBLIC strata_mmq)
    # (the mmq:: functions come from strata_mmq, not prefill.cpp's own stubs)
    target_compile_definitions(strata_prefill PUBLIC STRATA_PREFILL_MMQ=1)
    target_link_libraries(strata_engine PUBLIC strata_mmq ${_strata_gpu_blas_target})
    if(STRATA_BUILD_TESTS)
      add_executable(moe_own_test tests/moe_own_test.cu)
      target_include_directories(moe_own_test PRIVATE ${_strata_gpu_include_directories})
      target_link_libraries(moe_own_test PRIVATE strata_moe_own strata_kernels_cpu ${_strata_gpu_runtime_target})
      add_test(NAME moe_own_test COMMAND moe_own_test)
      set_tests_properties(moe_own_test PROPERTIES TIMEOUT 300)
    endif()
  elseif(STRATA_ENABLE_CUDA)
    # prompt-speed plan step 2b: llama.cpp's MMQ kernels (ggml-cuda, MIT) for the prompt path's experts, compiled
    # from the same checkout as ggml above - only mmq.cuh's instances for the packs' types and the quantizer, with
    # the few host symbols of ggml-cuda.cu they use in src/prefill/ggml_cuda_host.cu
    if(STRATA_GGML_DIR)
      set(_strata_gg ${STRATA_GGML_DIR}/ggml)
    else()
      set(_strata_gg ${strata_llamacpp_SOURCE_DIR}/ggml)
    endif()
    # The MMQ sources are a copy of the checkout's ggml-cuda in the build tree with third_party/ggml/mmq-fused-swiglu.patch
    # applied (the experts' SwiGLU in the gate/up product's write-back, on the MoE path; the checkout
    # stays untouched).  The copy is redone when the checkout, its mmq.cuh or the patch changes.  A checkout the patch
    # does not apply to builds from its own sources, and the prompt path keeps the separate SwiGLU kernel.
    set(_strata_mmq_patch ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml/mmq-fused-swiglu.patch)
    set(_strata_mmq_copy ${CMAKE_BINARY_DIR}/strata-ggml-cuda)
    file(SHA256 ${_strata_mmq_patch} _strata_mmq_patch_sha)
    # (and third_party/ggml/mmq-whole-k.patch: STRATA_MMQ_WHOLE_K=1 runs the stream-k kernels a tile a block - every
    # output summed over the whole K in one order, whatever else the launch carries; STRATA_DETERMINISTIC sets it)
    set(_strata_mmq_patch2 ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml/mmq-whole-k.patch)
    file(SHA256 ${_strata_mmq_patch2} _strata_mmq_patch2_sha)
    file(SHA256 ${_strata_gg}/src/ggml-cuda/mmq.cuh _strata_mmq_src_sha)
    set(_strata_mmq_stamp "${_strata_gg}|${_strata_mmq_src_sha}|${_strata_mmq_patch_sha}|${_strata_mmq_patch2_sha}")
    set(_strata_mmq_done "")
    if(EXISTS ${_strata_mmq_copy}/.strata-stamp)
      file(READ ${_strata_mmq_copy}/.strata-stamp _strata_mmq_done)
    endif()
    set(_strata_mmq_glu ON)
    if(NOT _strata_mmq_done STREQUAL _strata_mmq_stamp)
      find_package(Git)
    endif()
    if(NOT _strata_mmq_done STREQUAL _strata_mmq_stamp AND NOT GIT_FOUND)
      # (a source zip without git - docs/WINDOWS.md offers one: the checkout's own MMQ sources, as for a patch that
      # does not apply)
      message(WARNING "git was not found to apply third_party/ggml/mmq-fused-swiglu.patch: the pinned MMQ sources are "
                      "built as they are, and the prompt path keeps the separate SwiGLU kernel")
      set(_strata_mmq_glu OFF)
    elseif(NOT _strata_mmq_done STREQUAL _strata_mmq_stamp)
      file(REMOVE_RECURSE ${_strata_mmq_copy})
      file(COPY ${_strata_gg}/src/ggml-cuda/ DESTINATION ${_strata_mmq_copy})
      # (GIT_CEILING_DIRECTORIES: git applies the patch as a plain patch tool, not inside the repository holding the
      # build tree)
      execute_process(COMMAND ${CMAKE_COMMAND} -E env GIT_CEILING_DIRECTORIES=${CMAKE_BINARY_DIR}
                              ${GIT_EXECUTABLE} apply --ignore-whitespace ${_strata_mmq_patch}
                      WORKING_DIRECTORY ${_strata_mmq_copy} RESULT_VARIABLE _strata_mmq_rc ERROR_VARIABLE _strata_mmq_err)
      if(_strata_mmq_rc EQUAL 0)
        execute_process(COMMAND ${CMAKE_COMMAND} -E env GIT_CEILING_DIRECTORIES=${CMAKE_BINARY_DIR}
                                ${GIT_EXECUTABLE} apply --ignore-whitespace ${_strata_mmq_patch2}
                        WORKING_DIRECTORY ${_strata_mmq_copy} RESULT_VARIABLE _strata_mmq_rc ERROR_VARIABLE _strata_mmq_err)
      endif()
      if(_strata_mmq_rc EQUAL 0)
        file(WRITE ${_strata_mmq_copy}/.strata-stamp "${_strata_mmq_stamp}")
      else()
        message(WARNING "third_party/ggml/mmq-fused-swiglu.patch (made for the pinned ggml, third_party/ggml/VERSION.txt) "
                        "does not apply to ${_strata_gg}/src/ggml-cuda - its own MMQ sources are built and "
                        "the prompt path keeps the separate SwiGLU kernel:\n${_strata_mmq_err}")
        file(REMOVE_RECURSE ${_strata_mmq_copy})
        set(_strata_mmq_glu OFF)
      endif()
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_strata_mmq_patch} ${_strata_mmq_patch2}
                 ${_strata_gg}/src/ggml-cuda/mmq.cuh)
    if(_strata_mmq_glu)
      set(_strata_mmq ${_strata_mmq_copy})
    else()
      set(_strata_mmq ${_strata_gg}/src/ggml-cuda)
    endif()
    add_library(strata_mmq STATIC src/prefill/moe_mmq.cu src/prefill/moe_mmq_util.cu src/prefill/ggml_cuda_host.cu
                ${_strata_mmq}/quantize.cu)
    if(_strata_mmq_glu)
      target_compile_definitions(strata_mmq PRIVATE STRATA_MMQ_GLU=1)
    endif()
    foreach(_t q2_0 iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs q8_0 q5_0 iq1_s q2_k q3_k q4_k q5_k q6_k mxfp4 nvfp4 q4_0 q4_1 q5_1)   # mxfp4: deepseek4 experts; nvfp4: NVIDIA FP4 checkpoints; q8_0: the drafter's matrices (E-9); iq1_s, k-quants: GLM experts (docs/maya/QUANT-PLAN.md)
      target_sources(strata_mmq PRIVATE ${_strata_mmq}/template-instances/mmq-instance-${_t}.cu)
    endforeach()
    target_include_directories(strata_mmq PRIVATE ${_strata_gg}/include ${_strata_gg}/src ${_strata_mmq}
                               PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_options(strata_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
    if(MSVC)
      target_compile_options(strata_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
    endif()
    if(STRATA_GGML)
      target_link_libraries(strata_mmq PUBLIC ggml-base ${_strata_gpu_runtime_target})
    else()
      # (no ggml library: the three ggml-base functions the MMQ sources call, on Strata's type table)
      target_sources(strata_mmq PRIVATE src/prefill/ggml_base_shim.cpp)
      target_link_libraries(strata_mmq PUBLIC strata_kernels_cpu ${_strata_gpu_runtime_target})
    endif()
    target_link_libraries(strata_prefill PUBLIC strata_mmq)
    target_compile_definitions(strata_prefill PUBLIC STRATA_PREFILL_MMQ=1)
    # the GLM fast path's prompt path (src/core/glm_prefill.cu) multiplies its experts with MMQ too
    target_link_libraries(strata_engine PUBLIC strata_mmq ${_strata_gpu_blas_target})
    if(STRATA_BUILD_TESTS)
      # the own prompt GEMM against a scalar reference and against MMQ (random blocks; --dump: real expert tensors)
      add_executable(moe_own_test tests/moe_own_test.cu)
      target_include_directories(moe_own_test PRIVATE ${_strata_gpu_include_directories})
      target_compile_definitions(moe_own_test PRIVATE STRATA_TEST_HAVE_MMQ=1)
      target_link_libraries(moe_own_test PRIVATE strata_moe_own strata_mmq strata_kernels_cpu ${_strata_gpu_runtime_target})
      add_test(NAME moe_own_test COMMAND moe_own_test)
      set_tests_properties(moe_own_test PROPERTIES TIMEOUT 300)
      add_executable(fp4_sparse_down_test tests/fp4_sparse_down_test.cu)
      target_include_directories(fp4_sparse_down_test PRIVATE ${_strata_gpu_include_directories})
      target_link_libraries(fp4_sparse_down_test PRIVATE strata_kernels strata_kernels_cpu ${_strata_gpu_runtime_target})
      add_test(NAME fp4_sparse_down_test COMMAND fp4_sparse_down_test)
      add_executable(nemochonk_gdp_tc_test tests/nemochonk_gdp_tc_test.cu)
      target_include_directories(nemochonk_gdp_tc_test PRIVATE ${_strata_gpu_include_directories})
      target_link_libraries(nemochonk_gdp_tc_test PRIVATE strata_kernels ${_strata_gpu_runtime_target})
      add_test(NAME nemochonk_gdp_tc_test COMMAND nemochonk_gdp_tc_test)
      add_executable(nemochonk_hc_step_test tests/nemochonk_hc_step_test.cu)
      target_include_directories(nemochonk_hc_step_test PRIVATE ${_strata_gpu_include_directories})
      target_link_libraries(nemochonk_hc_step_test PRIVATE strata_kernels ${_strata_gpu_runtime_target})
      add_test(NAME nemochonk_hc_step_test COMMAND nemochonk_hc_step_test)
      if(TARGET strata_moe_own)
        add_executable(moe_own_relu2_test tests/moe_own_relu2_test.cu)
        target_include_directories(moe_own_relu2_test PRIVATE ${_strata_gpu_include_directories})
        target_link_libraries(moe_own_relu2_test PRIVATE strata_moe_own strata_kernels_cpu ${_strata_gpu_runtime_target})
        add_test(NAME moe_own_relu2_test COMMAND moe_own_relu2_test)
      endif()
    endif()
    if(STRATA_BUILD_TESTS AND STRATA_GGML)
      # the fused gate/up + SwiGLU product against the plain product + the SwiGLU kernel, bit for bit (synthetic
      # weights from ggml's quantizers)
      add_executable(glm_mmq_glu_test tests/glm_mmq_glu_test.cu)
      target_include_directories(glm_mmq_glu_test PRIVATE ${_strata_gpu_include_directories})
      target_link_libraries(glm_mmq_glu_test PRIVATE strata_mmq strata_kernels ggml-base ${_strata_gpu_runtime_target})
      add_test(NAME glm_mmq_glu_test COMMAND glm_mmq_glu_test)
      set_tests_properties(glm_mmq_glu_test PROPERTIES TIMEOUT 300)
    endif()
  elseif(STRATA_PREFILL_MMQ)
    # Compile only the pinned GGML MMQ and activation-quantizer sources used by prefill. This uses
    # common.cuh's native HIP path without enabling a second GGML HIP backend.
    if(STRATA_GGML_DIR)
      set(_strata_gg "${STRATA_GGML_DIR}/ggml")
    else()
      set(_strata_gg "${strata_llamacpp_SOURCE_DIR}/ggml")
    endif()
    set(_strata_mmq "${_strata_gg}/src/ggml-cuda")
    if(NOT EXISTS "${_strata_mmq}/common.cuh" OR NOT EXISTS "${_strata_mmq}/quantize.cu")
      message(FATAL_ERROR "The selected GGML source is missing the ggml-cuda MMQ sources: ${_strata_mmq}")
    endif()
    set(_strata_mmq_sources
      src/prefill/moe_mmq.cu
      src/prefill/moe_mmq_util.cu
      src/prefill/ggml_cuda_host.cu
      "${_strata_mmq}/quantize.cu")
    foreach(_t q2_0 iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs q8_0 q5_0 iq1_s q2_k q3_k q4_k q5_k q6_k mxfp4 nvfp4 q4_0 q4_1 q5_1)   # mxfp4: deepseek4 (moe_mmq.cu's case 39), nvfp4 (case 40)
      list(APPEND _strata_mmq_sources "${_strata_mmq}/template-instances/mmq-instance-${_t}.cu")
    endforeach()
    set_source_files_properties(${_strata_mmq_sources} PROPERTIES LANGUAGE HIP)
    add_library(strata_mmq STATIC ${_strata_mmq_sources})
    target_include_directories(strata_mmq
      PRIVATE "${_strata_gg}/include" "${_strata_gg}/src" "${_strata_mmq}"
      PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(strata_mmq PRIVATE GGML_USE_HIP=1)
    if(STRATA_GGML)
      target_link_libraries(strata_mmq PUBLIC ggml-base hip::host roc::hipblas)
    else()
      target_sources(strata_mmq PRIVATE src/prefill/ggml_base_shim.cpp)
      target_link_libraries(strata_mmq PUBLIC strata_kernels_cpu hip::host roc::hipblas)
    endif()
    target_link_libraries(strata_prefill PUBLIC strata_mmq)
    target_compile_definitions(strata_prefill PUBLIC STRATA_PREFILL_MMQ=1)

    if(STRATA_BUILD_TESTS)
      # the own prompt GEMM (WMMA) against a scalar reference and against MMQ
      add_executable(moe_own_test tests/moe_own_test.cu)
      target_compile_definitions(moe_own_test PRIVATE STRATA_TEST_HAVE_MMQ=1)
      target_link_libraries(moe_own_test PRIVATE strata_moe_own strata_mmq strata_kernels_cpu strata_hip_runtime)
      add_test(NAME moe_own_test COMMAND moe_own_test)
      set_tests_properties(moe_own_test PROPERTIES TIMEOUT 600)
    endif()
    # Maya's GLM batched prompt path calls MMQ and BLAS directly, as on CUDA.
    target_link_libraries(strata_engine PUBLIC strata_mmq ${_strata_gpu_blas_target})
    # Numerical diagnostic: synthetic layouts by default, optional first-expert IQ3_XXS/IQ4_NL check with a pack.
    add_executable(hip_prefill_mmq_parity tests/hip/prefill_mmq_parity.cpp)
    target_include_directories(hip_prefill_mmq_parity PRIVATE "${_strata_gg}/include")
    target_link_libraries(hip_prefill_mmq_parity PRIVATE strata_prefill)
    add_test(NAME hip_prefill_mmq_parity COMMAND hip_prefill_mmq_parity)
    set_tests_properties(hip_prefill_mmq_parity PROPERTIES TIMEOUT 120)
    list(APPEND _strata_hip_tests hip_prefill_mmq_parity)
  endif()
  if(STRATA_ENABLE_HIP AND STRATA_NATIVE_EXPERTS AND STRATA_GGML)
    # Optional real-model diagnostic: pass the GGUF shard containing the native PLE key.
    add_executable(hip_ple_iq4 tests/hip/ple_iq4.cpp)
    target_link_libraries(hip_ple_iq4 PRIVATE strata_kernels strata_hip_runtime ggml-base)
  endif()
  if((STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP) AND STRATA_NATIVE_EXPERTS AND STRATA_GGML)
    add_executable(native_expert_parity src/kernels/native_expert_parity.cpp)
    target_include_directories(native_expert_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(native_expert_parity PRIVATE strata_kernels strata_kernels_cpu strata_artifact ${_strata_gpu_runtime_target})
  endif()
endif()

if(STRATA_ENABLE_CUDA AND STRATA_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/hit_cpu_order_parity.cu")
  add_executable(hit_cpu_order_parity bench/micro/hit_cpu_order_parity.cu)
  target_link_libraries(hit_cpu_order_parity PRIVATE strata_kernels strata_kernels_cpu ${_strata_gpu_runtime_target})
endif()

if(STRATA_BUILD_TESTS)
  # Plan v0.3 P6: one expert applied to several tokens, bitwise vs the single-token kernel (synthetic, CPU only).
  # plan v0.3 P5: the device dequantizers vs the artifact's CPU dequantizers on the real shards (not a ctest: needs
  # the 38 GB model; run it by hand or from tools/gpu_session.py)
  if(STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP)   # #93: it needs the device dequantizers and a GPU runtime
    add_executable(dequant_bf16_test src/kernels/dequant_bf16_test.cpp)
    target_link_libraries(dequant_bf16_test PRIVATE strata_kernels strata_artifact ${_strata_gpu_runtime_target})
  endif()

  # Host-only policy checks: no CUDA/HIP headers, device queries or allocations.
  add_executable(glm_memory_test tests/glm_memory_test.cpp)
  add_test(NAME glm_memory_test COMMAND glm_memory_test)
  set_tests_properties(glm_memory_test PROPERTIES ENVIRONMENT "STRATA_GLM_UMA_OTHERS_GB=16")

  # CPU-only cgroup/cache-complement policy seams; no CUDA runtime or device queries.
  add_executable(expert_source_plan_test tests/core/expert_source_plan_test.cpp src/core/expert_source_plan.cpp)
  target_include_directories(expert_source_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME expert_source_plan_test COMMAND expert_source_plan_test)

  # Working-set lock of a host region; the test skips only when RLIMIT_MEMLOCK is below 256 MiB.
  add_executable(platform_memory_test src/platform/memory_test.cpp src/platform/memory.cpp)
  target_include_directories(platform_memory_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(platform_memory_test PRIVATE Threads::Threads)
  if(WIN32)
    target_link_libraries(platform_memory_test PRIVATE advapi32 psapi)
  endif()
  add_test(NAME platform_memory_test COMMAND platform_memory_test)
  set_tests_properties(platform_memory_test PROPERTIES SKIP_RETURN_CODE 77)

  # The n-gram table read straight from the SSD: CPU and a temporary synthetic file only.
  # direct_file.cpp's POSIX path uses O_DIRECT, which macOS does not provide; guard like direct_file_async_test.
  if(NOT APPLE)
    add_executable(ple_reader_test src/ngram/ple_reader_test.cpp src/ngram/ple_reader.cpp src/kernels/ngram.cpp src/platform/direct_file.cpp)
    target_include_directories(ple_reader_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(ple_reader_test PRIVATE Threads::Threads strata_warnings)
    add_test(NAME ple_reader_selftest COMMAND ple_reader_test --selftest)
    set_tests_properties(ple_reader_selftest PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  # Host numeric comparison boundary checks (empty, unequal, NaN/infinity, zero-only output).
  add_executable(numeric_compare_test tests/numeric_compare_test.cpp)
  target_include_directories(numeric_compare_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME numeric_compare_test COMMAND numeric_compare_test)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(cpu_affinity_test tests/cpu_affinity_test.cpp)
    target_include_directories(cpu_affinity_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(cpu_affinity_test PRIVATE strata_kernels_cpu)
    add_test(NAME cpu_affinity_test COMMAND cpu_affinity_test)
  endif()

  if(STRATA_X86)   # (the VNNI kernel against itself: refuses a CPU without it, so not built where it never runs)
    add_executable(expert_multi_test src/kernels/cpu/expert_multi_test.cpp)
    target_link_libraries(expert_multi_test PRIVATE strata_kernels_cpu)
    add_test(NAME expert_multi_test COMMAND expert_multi_test)
    set_tests_properties(expert_multi_test PROPERTIES SKIP_RETURN_CODE 77)

    # Deterministic pack-free VNNI parity and pool job-accounting checks (no model or pack required).
    add_executable(expert_synthetic_test src/kernels/cpu/expert_synthetic_test.cpp)
    target_link_libraries(expert_synthetic_test PRIVATE strata_kernels_cpu)
    add_test(NAME expert_synthetic_test COMMAND expert_synthetic_test)
    set_tests_properties(expert_synthetic_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  endif()

  # own_dot_test: the own GGUF arithmetic (qtypes.cpp, own_dot*.cpp) against ggml's, bit for bit (STRATA_GGML=ON;
  # without ggml: independent known answers plus the AVX2 build against the portable one).
  # --bench: one-row timings, own vs ggml-cpu
  add_executable(own_dot_test src/kernels/cpu/own_dot_test.cpp)
  target_link_libraries(own_dot_test PRIVATE strata_kernels_cpu)
  add_test(NAME own_dot_test COMMAND own_dot_test)
  set_tests_properties(own_dot_test PROPERTIES TIMEOUT 600)
  add_test(NAME own_dot_test_portable COMMAND own_dot_test)   # the portable quantizers and dots (no AVX2 build)
  set_tests_properties(own_dot_test_portable PROPERTIES TIMEOUT 600 ENVIRONMENT "STRATA_NO_OWN_AVX2=1")

  add_executable(expert_parity src/kernels/cpu/expert_parity.cpp)
  target_link_libraries(expert_parity PRIVATE strata_kernels_cpu)
  # The pack is a REQUIRED input, not an optional one: this test compares against a real expert blob, and a
  # missing file would otherwise be reported as a pass by a test that skipped everything.
  add_test(NAME expert_parity COMMAND expert_parity --selftest
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(expert_parity PROPERTIES SKIP_RETURN_CODE 77)

  add_executable(pool_test src/kernels/cpu/pool_test.cpp)
  target_link_libraries(pool_test PRIVATE strata_kernels_cpu)
  add_test(NAME pool_test COMMAND pool_test --selftest WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(pool_test PROPERTIES SKIP_RETURN_CODE 77)
  # issue #29: tiny batches with sleeping workers, as on a big-VRAM card; a hang fails it
  add_executable(pool_stress src/kernels/cpu/pool_stress.cpp)
  target_link_libraries(pool_stress PRIVATE strata_kernels_cpu)
  add_test(NAME pool_stress COMMAND pool_stress 20)
  set_tests_properties(pool_stress PROPERTIES SKIP_RETURN_CODE 77)
  # the EXL3 CPU lane's tiers on random experts: a band's compute speed, and an expert's time on T threads from DRAM
  # in the engine's jobs (what the start-up timing compares with a copy over PCIe) - a benchmark, not a test
  add_executable(exl3_cpu_bench src/kernels/cpu/exl3_cpu_bench.cpp)
  target_link_libraries(exl3_cpu_bench PRIVATE strata_kernels_cpu)
  # the native CPU lane rows on synthetic experts: --hash (the rows' bits: the same on every ISA), --st / --mt
  # (timings; STRATA_FORCE_AVX2=1 / STRATA_NO_AVXVNNI=1 pick the ISA) - a benchmark, and a bit check by hand
  if(STRATA_NATIVE_EXPERTS)
    add_executable(native_lane_bench src/kernels/cpu/native_lane_bench.cpp)
    target_link_libraries(native_lane_bench PRIVATE strata_kernels_cpu)
  endif()

  if(UNIX AND NOT APPLE)
    add_executable(direct_file_async_test tests/platform/direct_file_async.cpp src/platform/direct_file.cpp)
    target_include_directories(direct_file_async_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(direct_file_async_test PRIVATE Threads::Threads)
    add_test(NAME direct_file_async_test COMMAND direct_file_async_test)
  endif()
endif()

if(STRATA_BUILD_TESTS)
  enable_testing()
  # Model-level checks may be absent from source distributions.
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/CMakeLists.txt")
    add_subdirectory(tests)
  endif()
endif()
