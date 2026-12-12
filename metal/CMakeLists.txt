# abyss-metal: the Apple-silicon engine (docs/metal/STAGE1.ja.md).  Separate from the root CUDA/HIP build:
#   cmake -S metal -B build-metal -DCMAKE_BUILD_TYPE=Release && cmake --build build-metal -j
cmake_minimum_required(VERSION 3.20)
project(abyss_metal LANGUAGES C CXX OBJCXX)

if(NOT APPLE)
  message(FATAL_ERROR "abyss-metal builds on macOS only")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# ---- shaders -> abyss.metallib (next to the binary; the engine also embeds its path)
# The metallib targets the same oldest macOS as the binary (else it targets the SDK's, and an older macOS may not load
# it): CMAKE_OSX_DEPLOYMENT_TARGET, else 15.0.
if(CMAKE_OSX_DEPLOYMENT_TARGET)
  set(ABYSS_METAL_MACOS_MIN ${CMAKE_OSX_DEPLOYMENT_TARGET})
else()
  set(ABYSS_METAL_MACOS_MIN 15.0)
endif()
file(GLOB ABYSS_METAL_SHADERS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.metal)
file(GLOB ABYSS_METAL_HEADERS CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.h)
set(ABYSS_AIR_FILES)
foreach(src ${ABYSS_METAL_SHADERS})
  get_filename_component(stem ${src} NAME_WE)
  set(air ${CMAKE_CURRENT_BINARY_DIR}/${stem}.air)
  add_custom_command(
    OUTPUT ${air}
    COMMAND xcrun -sdk macosx metal -std=metal3.1 -mmacosx-version-min=${ABYSS_METAL_MACOS_MIN} -O3 -fno-fast-math
            -I ${CMAKE_CURRENT_SOURCE_DIR}/shaders -c ${src} -o ${air}
    DEPENDS ${src} ${ABYSS_METAL_HEADERS}
    COMMENT "metal ${stem}.metal"
    VERBATIM)
  list(APPEND ABYSS_AIR_FILES ${air})
endforeach()
set(ABYSS_METALLIB ${CMAKE_CURRENT_BINARY_DIR}/abyss.metallib)
add_custom_command(
  OUTPUT ${ABYSS_METALLIB}
  COMMAND xcrun -sdk macosx metallib ${ABYSS_AIR_FILES} -o ${ABYSS_METALLIB}
  DEPENDS ${ABYSS_AIR_FILES}
  COMMENT "metallib abyss.metallib"
  VERBATIM)
add_custom_target(abyss_metallib ALL DEPENDS ${ABYSS_METALLIB})

# the sampler chain on the CPU (metal/host/, no Metal): abyss_host (its tests: build-host, metal/host/CMakeLists.txt)
add_subdirectory(host EXCLUDE_FROM_ALL)

# ABYSS_LOG's commit (log engine): gen/commit.h, rewritten only when the commit (or "-dirty") changes
set(ABYSS_COMMIT_H ${CMAKE_CURRENT_BINARY_DIR}/gen/commit.h)
add_custom_target(abyss_commit ALL
  COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR}/.. -DOUT=${ABYSS_COMMIT_H}
          -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/commit.cmake
  BYPRODUCTS ${ABYSS_COMMIT_H}
  COMMENT "" VERBATIM)

set(ABYSS_COMMON_SRC src/gguf.cpp src/mtl.mm src/model.mm src/model_mlx.mm src/forward.mm)

add_executable(abyss-metal src/main.mm ${ABYSS_COMMON_SRC})
add_executable(abyss-metal-test tests/kernels.mm ${ABYSS_COMMON_SRC})
foreach(t abyss-metal abyss-metal-test)
  add_dependencies(${t} abyss_metallib)
  target_include_directories(${t} PRIVATE src tools)
  target_compile_options(${t} PRIVATE -Wall -Wno-unused-function $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
  target_compile_definitions(${t} PRIVATE ABYSS_METALLIB_PATH="${ABYSS_METALLIB}")
  target_link_libraries(${t} PRIVATE abyss_host "-framework Metal" "-framework Foundation" "-framework IOKit")
endforeach()
add_dependencies(abyss-metal abyss_commit)
target_include_directories(abyss-metal PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/gen)
