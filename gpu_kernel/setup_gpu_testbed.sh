#!/bin/bash
# Copyright (c) 2023 - 2025 Chair for Design Automation, TUM
# Copyright (c) 2025 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

# GPU Multiply2 Testbed Setup Script
# This script sets up the complete environment for benchmarking GPU vs CPU multiply2

set -e

echo "=== GPU Multiply2 Testbed Setup ==="
echo ""

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Check for CUDA
echo -n "Checking for CUDA... "
if ! command -v nvcc &> /dev/null; then
    echo -e "${RED}FAILED${NC}"
    echo "CUDA toolkit not found. Please install CUDA 11.0 or newer."
    exit 1
fi
CUDA_VERSION=$(nvcc --version | grep "release" | awk '{print $5}' | cut -d',' -f1)
echo -e "${GREEN}OK${NC} (Version: $CUDA_VERSION)"

# Check for CMake
echo -n "Checking for CMake... "
if ! command -v cmake &> /dev/null; then
    echo -e "${RED}FAILED${NC}"
    echo "CMake not found. Please install CMake 3.18 or newer."
    exit 1
fi
CMAKE_VERSION=$(cmake --version | head -n1 | awk '{print $3}')
echo -e "${GREEN}OK${NC} (Version: $CMAKE_VERSION)"

# Check for GPU
echo -n "Checking for NVIDIA GPU... "
if ! command -v nvidia-smi &> /dev/null; then
    echo -e "${RED}FAILED${NC}"
    echo "nvidia-smi not found. Is the NVIDIA driver installed?"
    exit 1
fi
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)
echo -e "${GREEN}OK${NC} ($GPU_NAME)"

# Get GPU compute capability
GPU_CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1)
echo "  Compute Capability: $GPU_CC"

# Create build directory
echo ""
echo "Creating build directory..."
mkdir -p build
cd build

# Configure CMake
echo ""
echo "Configuring CMake..."
cmake .. -DCMAKE_BUILD_TYPE=Release \
         -DCMAKE_CUDA_ARCHITECTURES="${GPU_CC//./}" \
         -DCMAKE_EXPORT_COMPILE_COMMANDS=ON

# Build
echo ""
echo "Building GPU kernels and benchmarks..."
cmake --build . --parallel $(nproc) --target gpu_multiply2 gpu_benchmark gpu_multiply2_test

# Run tests
echo ""
echo "Running unit tests..."
if ./gpu_multiply2_test; then
    echo -e "${GREEN}✓ Tests passed${NC}"
else
    echo -e "${RED}✗ Tests failed${NC}"
    exit 1
fi

# Create results directory
cd ..
mkdir -p results

echo ""
echo -e "${GREEN}=== Setup Complete ===${NC}"
echo ""
echo "Next steps:"
echo "  1. Run benchmarks:"
echo "     cd build && ./gpu_benchmark"
echo ""
echo "  2. Compare with CPU baseline:"
echo "     # First generate CPU baseline from main build"
echo "     cd ../../build"
echo "     cmake .. -DBUILD_MQT_CORE_BENCHMARKS=ON"
echo "     cmake --build . --target mqt-core-dd-eval -- baseline"
echo ""
echo "     # Then compare results"
echo "     pip install mqt.core[evaluation]"
echo "     mqt-core-dd-compare results_baseline.json gpu_benchmark_results.json"
echo ""
echo "  3. View this directory structure:"
echo "     tree -L 2"
echo ""
