/*
 * Copyright (c) 2023 - 2025 Chair for Design Automation, TUM
 * Copyright (c) 2025 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#ifndef GPU_MULTIPLY2_CUH
#define GPU_MULTIPLY2_CUH

#include "gpu_dd_types.cuh"

#include <cuda_runtime.h>

namespace gpu_dd {

// GPU memory manager for DD nodes
class GPUMemoryManager {
public:
  GPUMemoryManager(size_t max_nodes);
  ~GPUMemoryManager();

  // Allocate device memory
  cudaError_t allocate();

  // Free device memory
  void deallocate();

  // Get device pointers
  GPUMatrixNode* getMatrixNodePool() { return d_matrix_nodes_; }
  GPUVectorNode* getVectorNodePool() { return d_vector_nodes_; }

private:
  size_t max_nodes_;
  GPUMatrixNode* d_matrix_nodes_;
  GPUVectorNode* d_vector_nodes_;
};

// Data transfer utilities
class DDTransferManager {
public:
  // Transfer DD from CPU to GPU
  static GPUMatrixEdge transferToGPU(const void* cpu_dd_root,
                                     GPUMemoryManager& gpu_mem);

  // Transfer DD from GPU to CPU
  static void* transferFromGPU(const GPUMatrixEdge& gpu_edge,
                               GPUMemoryManager& gpu_mem);

  // Copy complex weight
  static GPUComplex cpuToGPUComplex(double real, double imag);
  static void gpuToCPUComplex(const GPUComplex& gpu_val, double& real,
                              double& imag);
};

// GPU kernel launcher
class GPUMultiply2Launcher {
public:
  // Initialize GPU context
  static cudaError_t initialize();

  // Launch multiply2 kernel
  static MultiplyResult launch(const GPUMatrixEdge& x, const GPUMatrixEdge& y,
                               uint16_t var, GPUMemoryManager& gpu_mem);

  // Synchronize GPU
  static cudaError_t synchronize();
};

// GPU multiply2 kernel (device function)
__device__ MultiplyResult gpu_multiply2_device(const GPUMatrixEdge& x,
                                               const GPUMatrixEdge& y,
                                               uint16_t var,
                                               GPUMatrixNode* node_pool,
                                               int* node_counter);

// GPU kernel (global entry point)
__global__ void gpu_multiply2_kernel(GPUMatrixEdge* d_x, GPUMatrixEdge* d_y,
                                     uint16_t var, GPUMatrixNode* node_pool,
                                     MultiplyResult* d_result,
                                     int* node_counter);

} // namespace gpu_dd

#endif // GPU_MULTIPLY2_CUH
