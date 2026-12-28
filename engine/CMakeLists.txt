cmake_minimum_required(VERSION 3.20)
project(BhramaEngine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(BHRAMA_BUILD_CPU_DIAGNOSTICS "Build CPU-only diagnostics and GEMV benchmark executable" OFF)

include(CheckLanguage)
check_language(CUDA)

if(CMAKE_CUDA_COMPILER)
    set(CMAKE_CUDA_ARCHITECTURES "75;86;89" CACHE STRING "CUDA architectures")
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    add_library(bhrama_cuda_execution STATIC BhramaEngine_cuda.cu)
    set_target_properties(bhrama_cuda_execution PROPERTIES CUDA_ARCHITECTURES "75;86;89")
    target_include_directories(bhrama_cuda_execution PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
    add_executable(BhramaEngine BhramaEngine.cpp)
    target_link_libraries(BhramaEngine PRIVATE bhrama_cuda_execution)
    target_compile_definitions(BhramaEngine PRIVATE BHRAMA_USE_CUDA)
    target_include_directories(BhramaEngine PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
else()
    add_executable(BhramaEngine BhramaEngine.cpp)
endif()

add_library(bhrama_architecture STATIC
    core/architecture/architecture_registry.cpp
    core/architecture/architecture_detector.cpp
    core/architecture/architecture_validator.cpp
    core/architecture/operator_registry.cpp
    core/architecture/model_compatibility.cpp
)
target_include_directories(bhrama_architecture PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
if(CMAKE_CUDA_COMPILER)
    target_compile_definitions(bhrama_architecture PRIVATE BHRAMA_ARCH_HAS_CUDA)
endif()

if(MSVC)
    target_compile_options(BhramaEngine PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/O2 /EHsc /W3>)
else()
    target_compile_options(BhramaEngine PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>)
endif()

if(WIN32)
    target_link_libraries(BhramaEngine PRIVATE ws2_32)
endif()
target_link_libraries(BhramaEngine PRIVATE bhrama_kv_cache bhrama_architecture bhrama_moe)

# BhramaFlashKV Phase 1-6: KV Block Manager + SSD Storage + Memory Tier & Eviction + Async I/O + Prefetch
add_library(bhrama_kv_cache STATIC
    core/kv_cache/kv_block_manager.cpp
    core/memory/memory_tier_manager.cpp
    storage/bhrama_flash_kv/ssd_backend.cpp
    storage/bhrama_flash_kv/eviction_manager.cpp
    storage/bhrama_flash_kv/async_io.cpp
    storage/bhrama_flash_kv/prefetch_engine.cpp
    storage/bhrama_flash_kv/flash_kv.cpp
)
target_include_directories(bhrama_kv_cache PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

# Phase 14 CPU reference components
add_library(bhrama_moe STATIC
    core/moe/moe_config.cpp
    core/moe/moe_router.cpp
    core/moe/moe_dispatcher.cpp
    core/moe/moe_executor_cpu.cpp
    core/moe/moe_streamed_experts.cpp
    core/moe/routing/topk_selector.cpp
    core/moe/routing/routing_normalizer.cpp
    core/moe/adapters/qwen3_moe_router.cpp
    core/moe/adapters/mixtral_router.cpp
)
target_include_directories(bhrama_moe PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

if(BHRAMA_BUILD_CPU_DIAGNOSTICS)
    if(CMAKE_CUDA_COMPILER)
        message(FATAL_ERROR "Configure BHRAMA_BUILD_CPU_DIAGNOSTICS with -DCMAKE_CUDA_COMPILER=NOTFOUND so this target is strictly CPU-only")
    endif()
    add_executable(BhramaEngineCpuDiagnostics BhramaEngine.cpp)
    target_compile_definitions(BhramaEngineCpuDiagnostics PRIVATE BHRAMA_CPU_DIAGNOSTICS)
    target_link_libraries(BhramaEngineCpuDiagnostics PRIVATE bhrama_kv_cache bhrama_architecture bhrama_moe)
    add_executable(BhramaEngineCpuScalarDiagnostics BhramaEngine.cpp)
    target_compile_definitions(BhramaEngineCpuScalarDiagnostics PRIVATE BHRAMA_CPU_DIAGNOSTICS)
    target_link_libraries(BhramaEngineCpuScalarDiagnostics PRIVATE bhrama_kv_cache bhrama_architecture bhrama_moe)
    add_executable(BhramaEngineCpuDiagnosticsLegacy BhramaEngine.cpp)
    target_compile_definitions(BhramaEngineCpuDiagnosticsLegacy PRIVATE BHRAMA_CPU_DIAGNOSTICS BHRAMA_CPU_DIAG_LEGACY_SLEEP)
    target_link_libraries(BhramaEngineCpuDiagnosticsLegacy PRIVATE bhrama_kv_cache bhrama_architecture bhrama_moe)
    add_executable(BhramaEngineCpuDiagnosticsNoYield BhramaEngine.cpp)
    target_compile_definitions(BhramaEngineCpuDiagnosticsNoYield PRIVATE BHRAMA_CPU_DIAGNOSTICS BHRAMA_CPU_DIAG_LEGACY_SLEEP BHRAMA_CPU_DIAG_NO_CALLER_YIELD)
    target_link_libraries(BhramaEngineCpuDiagnosticsNoYield PRIVATE bhrama_kv_cache bhrama_architecture bhrama_moe)
    add_executable(BhramaEngineCpuDiagnosticsNoSleep BhramaEngine.cpp)
    target_compile_definitions(BhramaEngineCpuDiagnosticsNoSleep PRIVATE BHRAMA_CPU_DIAGNOSTICS BHRAMA_CPU_DIAG_LEGACY_SLEEP BHRAMA_CPU_DIAG_NO_WORKER_SLEEP)
    target_link_libraries(BhramaEngineCpuDiagnosticsNoSleep PRIVATE bhrama_kv_cache bhrama_architecture bhrama_moe)
    add_executable(BhramaEngineCpuDiagnosticsAtomicWait BhramaEngine.cpp)
    target_compile_definitions(BhramaEngineCpuDiagnosticsAtomicWait PRIVATE BHRAMA_CPU_DIAGNOSTICS BHRAMA_CPU_DIAG_ATOMIC_WAIT)
    target_link_libraries(BhramaEngineCpuDiagnosticsAtomicWait PRIVATE bhrama_kv_cache bhrama_architecture bhrama_moe)
    if(MSVC)
        target_compile_options(BhramaEngineCpuDiagnostics PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/O2 /EHsc /W3 /arch:AVX2>)
        target_compile_options(BhramaEngineCpuScalarDiagnostics PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/O2 /EHsc /W3 /arch:AVX2>)
        target_compile_options(BhramaEngineCpuDiagnosticsLegacy PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/O2 /EHsc /W3 /arch:AVX2>)
        target_compile_options(BhramaEngineCpuDiagnosticsNoYield PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/O2 /EHsc /W3 /arch:AVX2>)
        target_compile_options(BhramaEngineCpuDiagnosticsNoSleep PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/O2 /EHsc /W3 /arch:AVX2>)
        target_compile_options(BhramaEngineCpuDiagnosticsAtomicWait PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/O2 /EHsc /W3 /arch:AVX2>)
    else()
        target_compile_options(BhramaEngineCpuDiagnostics PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -mavx2 -mfma>)
        target_compile_options(BhramaEngineCpuScalarDiagnostics PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -mavx2 -mfma>)
        target_compile_options(BhramaEngineCpuDiagnosticsLegacy PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -mavx2 -mfma>)
        target_compile_options(BhramaEngineCpuDiagnosticsNoYield PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -mavx2 -mfma>)
        target_compile_options(BhramaEngineCpuDiagnosticsNoSleep PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -mavx2 -mfma>)
        target_compile_options(BhramaEngineCpuDiagnosticsAtomicWait PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -mavx2 -mfma>)
    endif()
    if(WIN32)
        target_link_libraries(BhramaEngineCpuDiagnostics PRIVATE ws2_32)
        target_link_libraries(BhramaEngineCpuScalarDiagnostics PRIVATE ws2_32)
        target_link_libraries(BhramaEngineCpuDiagnosticsLegacy PRIVATE ws2_32)
        target_link_libraries(BhramaEngineCpuDiagnosticsNoYield PRIVATE ws2_32)
        target_link_libraries(BhramaEngineCpuDiagnosticsNoSleep PRIVATE ws2_32)
        target_link_libraries(BhramaEngineCpuDiagnosticsAtomicWait PRIVATE ws2_32)
    endif()
endif()

enable_testing()
add_executable(test_kv_block_manager tests/test_kv_block_manager.cpp)
target_link_libraries(test_kv_block_manager PRIVATE bhrama_kv_cache)
add_test(NAME test_kv_block_manager COMMAND test_kv_block_manager)

add_executable(test_ssd_backend tests/test_ssd_backend.cpp)
target_link_libraries(test_ssd_backend PRIVATE bhrama_kv_cache)
add_test(NAME test_ssd_backend COMMAND test_ssd_backend)

add_executable(test_memory_tier_manager tests/test_memory_tier_manager.cpp)
target_link_libraries(test_memory_tier_manager PRIVATE bhrama_kv_cache)
add_test(NAME test_memory_tier_manager COMMAND test_memory_tier_manager)

add_executable(test_eviction_manager tests/test_eviction_manager.cpp)
target_link_libraries(test_eviction_manager PRIVATE bhrama_kv_cache)
add_test(NAME test_eviction_manager COMMAND test_eviction_manager)

add_executable(test_async_io tests/test_async_io.cpp)
target_link_libraries(test_async_io PRIVATE bhrama_kv_cache)
add_test(NAME test_async_io COMMAND test_async_io)

if(CMAKE_CUDA_COMPILER)
    add_library(bhrama_cuda_kv STATIC
        backends/cuda/kv_transfer.cu
        backends/cuda/attention.cu
    )
    set_target_properties(bhrama_cuda_kv PROPERTIES CUDA_ARCHITECTURES "75;86;89")
    target_include_directories(bhrama_cuda_kv PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(bhrama_cuda_kv PUBLIC bhrama_kv_cache)

    add_executable(test_cuda_kv_transfer tests/test_cuda_kv_transfer.cpp)
    target_link_libraries(test_cuda_kv_transfer PRIVATE bhrama_cuda_kv)
    add_test(NAME test_cuda_kv_transfer COMMAND test_cuda_kv_transfer)
    set_tests_properties(test_cuda_kv_transfer PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test_kv_pipeline tests/test_kv_pipeline.cpp)
    target_link_libraries(test_kv_pipeline PRIVATE bhrama_kv_cache)
    add_test(NAME test_kv_pipeline COMMAND test_kv_pipeline)
    set_tests_properties(test_kv_pipeline PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test_cuda_attention tests/test_cuda_attention.cpp)
    target_link_libraries(test_cuda_attention PRIVATE bhrama_cuda_kv)
    add_test(NAME test_cuda_attention COMMAND test_cuda_attention)
    set_tests_properties(test_cuda_attention PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test_cuda_execution tests/test_cuda_execution.cpp)
    target_link_libraries(test_cuda_execution PRIVATE bhrama_cuda_execution)
    add_test(NAME test_cuda_execution COMMAND test_cuda_execution)
    set_tests_properties(test_cuda_execution PROPERTIES SKIP_RETURN_CODE 77)

    target_compile_definitions(bhrama_kv_cache PUBLIC BHRAMA_USE_CUDA)
    target_include_directories(bhrama_kv_cache PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_sources(bhrama_kv_cache PRIVATE storage/bhrama_flash_kv/pipeline.cpp)
    target_link_libraries(bhrama_kv_cache PUBLIC bhrama_cuda_kv)
endif()

add_executable(test_selection tests/test_selection.cpp)
add_test(NAME test_selection COMMAND test_selection)

add_executable(test_prefetch_engine tests/test_prefetch_engine.cpp)
target_link_libraries(test_prefetch_engine PRIVATE bhrama_kv_cache)
add_test(NAME test_prefetch_engine COMMAND test_prefetch_engine)

add_executable(test_kv_cache_storage tests/test_kv_cache_storage.cpp)
target_include_directories(test_kv_cache_storage PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME test_kv_cache_storage COMMAND test_kv_cache_storage)

add_executable(test_predictive_kv tests/test_predictive_kv.cpp)
target_link_libraries(test_predictive_kv PRIVATE bhrama_kv_cache)
add_test(NAME test_predictive_kv COMMAND test_predictive_kv)

add_executable(test_flash_kv_cache_storage tests/test_flash_kv_cache_storage.cpp)
target_link_libraries(test_flash_kv_cache_storage PRIVATE bhrama_kv_cache)
add_test(NAME test_flash_kv_cache_storage COMMAND test_flash_kv_cache_storage)

add_executable(test_architecture_framework tests/test_architecture_framework.cpp)
target_link_libraries(test_architecture_framework PRIVATE bhrama_architecture)
if(CMAKE_CUDA_COMPILER)
    target_compile_definitions(test_architecture_framework PRIVATE BHRAMA_TEST_HAS_CUDA)
endif()
add_test(NAME test_architecture_framework COMMAND test_architecture_framework)

add_executable(test_moe_router tests/test_moe_router.cpp)
target_link_libraries(test_moe_router PRIVATE bhrama_moe)
add_test(NAME test_moe_router COMMAND test_moe_router)

add_executable(test_moe_dispatcher tests/test_moe_dispatcher.cpp)
target_link_libraries(test_moe_dispatcher PRIVATE bhrama_moe)
add_test(NAME test_moe_dispatcher COMMAND test_moe_dispatcher)

add_executable(test_moe_expert_cpu tests/test_moe_expert_cpu.cpp)
target_link_libraries(test_moe_expert_cpu PRIVATE bhrama_moe)
add_test(NAME test_moe_expert_cpu COMMAND test_moe_expert_cpu)

add_executable(test_moe_vram_cache tests/test_moe_vram_cache.cpp)
target_link_libraries(test_moe_vram_cache PRIVATE bhrama_moe)
add_test(NAME test_moe_vram_cache COMMAND test_moe_vram_cache)

add_executable(test_agent_tools tests/test_agent_tools.cpp)
add_test(NAME test_agent_tools COMMAND test_agent_tools)

add_executable(test_weight_stream tests/test_weight_stream.cpp)
target_link_libraries(test_weight_stream PRIVATE bhrama_moe)
add_test(NAME test_weight_stream COMMAND test_weight_stream)
add_executable(test_flash_weight tests/test_flash_weight.cpp)
target_include_directories(test_flash_weight PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
if(CMAKE_CUDA_COMPILER)
    target_compile_definitions(test_flash_weight PRIVATE BHRAMA_USE_CUDA)
    target_include_directories(test_flash_weight PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(test_flash_weight PRIVATE bhrama_cuda_execution)
endif()
add_test(NAME test_flash_weight COMMAND test_flash_weight)

add_test(NAME reject_removed_runtime COMMAND BhramaEngine --runtime native --help)
set_tests_properties(reject_removed_runtime PROPERTIES PASS_REGULAR_EXPRESSION "Unknown option: --runtime")

# Optional test dependency only. Native inference does not invoke Python.
find_package(Python3 QUIET COMPONENTS Interpreter NumPy)
if(Python3_NumPy_FOUND)
    add_test(NAME native_hybrid COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_hybrid.py" "$<TARGET_FILE:BhramaEngine>"
        "$<IF:$<BOOL:${CMAKE_CUDA_COMPILER}>,cuda,cpu>")
    add_test(NAME native_reference COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_reference.py" "$<TARGET_FILE:BhramaEngine>")
    add_test(NAME desktop_latency COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/desktop_latency.py" "$<TARGET_FILE:BhramaEngine>")
    set_tests_properties(desktop_latency PROPERTIES TIMEOUT 115)
endif()

add_executable(test_native_packed tests/test_native_packed.cpp)
target_include_directories(test_native_packed PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
add_test(NAME native_packed COMMAND test_native_packed)

set(BHRAMA_SMOLVLM_DIR "" CACHE PATH "Directory of optional SmolVLM 256M test weights")
set(BHRAMA_DENSE_TEST_MODEL "" CACHE FILEPATH "Optional Qwen2.5 0.5B GGUF for CPU placement tests")
if(CMAKE_CUDA_COMPILER AND Python3_Interpreter_FOUND AND BHRAMA_DENSE_TEST_MODEL)
    add_test(NAME dense_cpu_placement COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/dense_cpu_placement.py" "$<TARGET_FILE:BhramaEngine>" "${BHRAMA_DENSE_TEST_MODEL}")
endif()
if(WIN32 AND Python3_Interpreter_FOUND AND BHRAMA_SMOLVLM_DIR)
    add_test(NAME native_vision COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/native_vision.py" "$<TARGET_FILE:BhramaEngine>" "${BHRAMA_SMOLVLM_DIR}")
endif()

option(BHRAMA_BENCH_KERNELS "Build the isolated CPU and CUDA projection benchmark" OFF)
if(BHRAMA_BENCH_KERNELS)
    add_executable(bench_projections benchmarks/v13/kernels.cpp)
    target_include_directories(bench_projections PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(bench_projections PRIVATE bhrama_kv_cache bhrama_architecture bhrama_moe)
    if(CMAKE_CUDA_COMPILER)
        target_compile_definitions(bench_projections PRIVATE BHRAMA_USE_CUDA)
        target_include_directories(bench_projections PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_link_libraries(bench_projections PRIVATE bhrama_cuda_execution)
    endif()
    if(WIN32)
        target_link_libraries(bench_projections PRIVATE ws2_32)
    endif()
endif()
