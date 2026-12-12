# metal/host: the parts of abyss-metal that do not touch the GPU (the sampler chain, the prefix cache's
# bookkeeping, the engram's hash rows), buildable on Linux too:
#   cmake -S metal/host -B build-host && cmake --build build-host -j && ./build-host/abyss_host_tests
# metal/CMakeLists.txt pulls it in with add_subdirectory(host) and links abyss_host.
cmake_minimum_required(VERSION 3.20)
project(abyss_host LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(abyss_host STATIC sampling.cpp prefix_cache.cpp ple_host.cpp)
target_include_directories(abyss_host PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(abyss_host PUBLIC cxx_std_17)
# no fast-math: the top_p cut and the draw compare sums in double, exactly as the CUDA sampler does
target_compile_options(abyss_host PRIVATE -Wall -Wextra -fno-fast-math)

add_executable(abyss_host_tests tests.cpp prefix_tests.cpp)
target_link_libraries(abyss_host_tests PRIVATE abyss_host)
target_compile_options(abyss_host_tests PRIVATE -Wall -fno-fast-math)

enable_testing()
add_test(NAME abyss_host_tests COMMAND abyss_host_tests)
