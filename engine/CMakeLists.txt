cmake_minimum_required(VERSION 3.20)
project(BhramaEngine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(CheckLanguage)
check_language(CUDA)

if(CMAKE_CUDA_COMPILER)
    set(CMAKE_CUDA_ARCHITECTURES "75;86;89" CACHE STRING "CUDA architectures")
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    add_executable(BhramaEngine BhramaEngine.cpp BhramaEngine_cuda.cu)
    target_compile_definitions(BhramaEngine PRIVATE BHRAMA_USE_CUDA)
else()
    add_executable(BhramaEngine BhramaEngine.cpp)
endif()

if(MSVC)
    target_compile_options(BhramaEngine PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/O2 /EHsc /W3 /arch:AVX2>)
else()
    target_compile_options(BhramaEngine PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -mavx2 -mfma>)
endif()

if(WIN32)
    target_link_libraries(BhramaEngine PRIVATE ws2_32)
endif()
