cmake_minimum_required(VERSION 3.20)
project(ComparisonHarness LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
find_package(CUDAToolkit REQUIRED)
get_filename_component(ENGINE "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(LIBDIR "${ENGINE}/build/phase14_cuda/Release")
add_executable(bhrama_comparison bhrama_harness.cpp)
target_include_directories(bhrama_comparison PRIVATE "${ENGINE}" "${CUDAToolkit_INCLUDE_DIRS}")
target_compile_definitions(bhrama_comparison PRIVATE BHRAMA_USE_CUDA)
target_compile_options(bhrama_comparison PRIVATE /O2 /EHsc /arch:AVX2)
target_link_libraries(bhrama_comparison PRIVATE
 "${LIBDIR}/bhrama_cuda_execution.lib" "${LIBDIR}/bhrama_cuda_kv.lib"
 "${LIBDIR}/bhrama_kv_cache.lib" "${LIBDIR}/bhrama_architecture.lib" "${LIBDIR}/bhrama_moe.lib"
 CUDA::cudart_static ws2_32)

if(DEFINED LLAMA_SRC AND DEFINED LLAMA_BUILD)
 add_executable(llama_harness llama_harness.cpp)
 target_include_directories(llama_harness PRIVATE "${LLAMA_SRC}/include" "${LLAMA_SRC}/ggml/include")
 target_link_libraries(llama_harness PRIVATE
  "${LLAMA_BUILD}/src/Release/llama.lib"
  "${LLAMA_BUILD}/ggml/src/Release/ggml.lib"
  "${LLAMA_BUILD}/ggml/src/Release/ggml-base.lib"
  "${LLAMA_BUILD}/ggml/src/Release/ggml-cpu.lib")
 set_target_properties(llama_harness PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${LLAMA_BUILD}/bin")
endif()


