# Copyright (c) 2023 - 2025 Chair for Design Automation, TUM
# Copyright (c) 2025 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

cmake_minimum_required(VERSION 3.18)
project(GPU_DD_Multiply2 LANGUAGES CXX CUDA)

# CUDA settings
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find CUDA
find_package(CUDAToolkit REQUIRED)

# Find nlohmann_json
find_package(nlohmann_json REQUIRED)

# Include directories
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include
                    ${CMAKE_CURRENT_SOURCE_DIR}/../build/_deps/mqt-core-src/include)

# GPU Kernel Library
add_library(gpu_multiply2 STATIC src/gpu_multiply2.cu)

target_include_directories(gpu_multiply2 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                ${CUDAToolkit_INCLUDE_DIRS})

target_link_libraries(gpu_multiply2 PUBLIC CUDA::cudart)

set_target_properties(
  gpu_multiply2
  PROPERTIES CUDA_SEPARABLE_COMPILATION ON
             CUDA_RESOLVE_DEVICE_SYMBOLS ON
             POSITION_INDEPENDENT_CODE ON)

# Benchmark executable
add_executable(gpu_benchmark benchmark/gpu_benchmark.cpp)

target_link_libraries(gpu_benchmark PRIVATE gpu_multiply2 nlohmann_json::nlohmann_json CUDA::cudart)

# Test executable
add_executable(gpu_multiply2_test test/test_gpu_multiply2.cpp)

target_link_libraries(gpu_multiply2_test PRIVATE gpu_multiply2 CUDA::cudart)

# Set CUDA architectures
set_property(TARGET gpu_multiply2 PROPERTY CUDA_ARCHITECTURES 70 75 80 86)

# Installation
install(
  TARGETS gpu_multiply2 gpu_benchmark
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
  RUNTIME DESTINATION bin)

# Print configuration
message(STATUS "CUDA Toolkit: ${CUDAToolkit_VERSION}")
message(STATUS "CUDA Include: ${CUDAToolkit_INCLUDE_DIRS}")
