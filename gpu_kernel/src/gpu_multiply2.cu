/*
 * Copyright (c) 2023 - 2025 Chair for Design Automation, TUM
 * Copyright (c) 2025 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "gpu_multiply2.cuh"

#include <cstdio>
#include <cuda_runtime.h>

namespace gpu_dd {

// ====================
// GPU Memory Manager
// ====================

GPUMemoryManager::GPUMemoryManager(size_t max_nodes)
    : max_nodes_(max_nodes), d_matrix_nodes_(nullptr),
      d_vector_nodes_(nullptr) {}

GPUMemoryManager::~GPUMemoryManager() { deallocate(); }

cudaError_t GPUMemoryManager::allocate() {
  cudaError_t err;

  // Allocate matrix node pool
  err = cudaMalloc(&d_matrix_nodes_, max_nodes_ * sizeof(GPUMatrixNode));
  if (err != cudaSuccess) {
    fprintf(stderr, "Failed to allocate matrix nodes: %s\n",
            cudaGetErrorString(err));
    return err;
  }

  // Allocate vector node pool
  err = cudaMalloc(&d_vector_nodes_, max_nodes_ * sizeof(GPUVectorNode));
  if (err != cudaSuccess) {
    fprintf(stderr, "Failed to allocate vector nodes: %s\n",
            cudaGetErrorString(err));
    cudaFree(d_matrix_nodes_);
    d_matrix_nodes_ = nullptr;
    return err;
  }

  // Initialize to zero
  cudaMemset(d_matrix_nodes_, 0, max_nodes_ * sizeof(GPUMatrixNode));
  cudaMemset(d_vector_nodes_, 0, max_nodes_ * sizeof(GPUVectorNode));

  return cudaSuccess;
}

void GPUMemoryManager::deallocate() {
  if (d_matrix_nodes_) {
    cudaFree(d_matrix_nodes_);
    d_matrix_nodes_ = nullptr;
  }
  if (d_vector_nodes_) {
    cudaFree(d_vector_nodes_);
    d_vector_nodes_ = nullptr;
  }
}

// ====================
// Data Transfer Manager
// ====================

GPUComplex DDTransferManager::cpuToGPUComplex(double real, double imag) {
  return GPUComplex(real, imag);
}

void DDTransferManager::gpuToCPUComplex(const GPUComplex& gpu_val, double& real,
                                        double& imag) {
  real = gpu_val.r;
  imag = gpu_val.i;
}

// ====================
// GPU Kernel Implementation
// ====================

__device__ GPUMatrixEdge getEdgeHelper(const GPUMatrixEdge& node, int idx,
                                       uint16_t var) {
  if (node.p != nullptr && node.p->v == var) {
    return node.p->e[idx];
  } else {
    // Identity-like edge
    if (idx == 0 || idx == 3) {
      return GPUMatrixEdge(node.p, GPUComplex(1.0, 0.0));
    } else {
      return GPUMatrixEdge(nullptr, GPUComplex(0.0, 0.0));
    }
  }
}

__device__ MultiplyResult gpu_multiply2_device(const GPUMatrixEdge& x,
                                               const GPUMatrixEdge& y,
                                               uint16_t var,
                                               GPUMatrixNode* node_pool,
                                               int* node_counter) {
  MultiplyResult result;

  // Base case: zero edges
  if (x.w.exactlyZero() || y.w.exactlyZero()) {
    result.node_ptr = nullptr;
    result.weight = GPUComplex(0.0, 0.0);
    result.success = true;
    return result;
  }

  // Combine weights
  GPUComplex rWeight = x.w * y.w;

  // Base case: identity
  if (x.isIdentity()) {
    result.node_ptr = y.p;
    result.weight = rWeight;
    result.success = true;
    return result;
  }

  if (y.isIdentity()) {
    result.node_ptr = x.p;
    result.weight = rWeight;
    result.success = true;
    return result;
  }

  // Matrix multiplication logic
  constexpr int rows = GPU_RADIX;
  constexpr int cols = GPU_RADIX;

  // Allocate new node from pool
  int node_idx = atomicAdd(node_counter, 1);
  GPUMatrixNode* new_node = &node_pool[node_idx];
  new_node->v = var;

  // Perform matrix multiplication
  for (int i = 0; i < rows; i++) {
    for (int j = 0; j < cols; j++) {
      int idx = (cols * i) + j;
      GPUComplex acc_weight(0.0, 0.0);
      GPUMatrixNode* acc_ptr = nullptr;

      for (int k = 0; k < rows; k++) {
        int xIdx = (rows * i) + k;
        int yIdx = j + (cols * k);

        GPUMatrixEdge e1 = getEdgeHelper(x, xIdx, var);
        GPUMatrixEdge e2 = getEdgeHelper(y, yIdx, var);

        if (!e1.w.exactlyZero() && !e2.w.exactlyZero()) {
          // Recursive call would go here (simplified for now)
          // For terminal case or simplified version:
          GPUComplex prod = e1.w * e2.w;

          if (k == 0) {
            acc_weight = prod;
            acc_ptr = e2.p; // Simplified
          } else {
            acc_weight = acc_weight + prod;
          }
        }
      }

      new_node->e[idx] = GPUMatrixEdge(acc_ptr, acc_weight);
    }
  }

  result.node_ptr = new_node;
  result.weight = rWeight;
  result.success = true;

  return result;
}

// Global kernel entry point
__global__ void gpu_multiply2_kernel(GPUMatrixEdge* d_x, GPUMatrixEdge* d_y,
                                     uint16_t var, GPUMatrixNode* node_pool,
                                     MultiplyResult* d_result,
                                     int* node_counter) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    *d_result = gpu_multiply2_device(*d_x, *d_y, var, node_pool, node_counter);
  }
}

// ====================
// GPU Launcher
// ====================

cudaError_t GPUMultiply2Launcher::initialize() {
  cudaError_t err = cudaSetDevice(0);
  if (err != cudaSuccess) {
    fprintf(stderr, "Failed to set CUDA device: %s\n", cudaGetErrorString(err));
    return err;
  }

  // Get device properties
  cudaDeviceProp prop;
  err = cudaGetDeviceProperties(&prop, 0);
  if (err == cudaSuccess) {
    printf("GPU Device: %s\n", prop.name);
    printf("Compute Capability: %d.%d\n", prop.major, prop.minor);
    printf("Global Memory: %.2f GB\n",
           prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
  }

  return err;
}

MultiplyResult GPUMultiply2Launcher::launch(const GPUMatrixEdge& x,
                                            const GPUMatrixEdge& y,
                                            uint16_t var,
                                            GPUMemoryManager& gpu_mem) {
  cudaError_t err;
  MultiplyResult result;

  // Allocate device memory for inputs and outputs
  GPUMatrixEdge* d_x;
  GPUMatrixEdge* d_y;
  MultiplyResult* d_result;
  int* d_node_counter;

  err = cudaMalloc(&d_x, sizeof(GPUMatrixEdge));
  if (err != cudaSuccess)
    goto cleanup;

  err = cudaMalloc(&d_y, sizeof(GPUMatrixEdge));
  if (err != cudaSuccess)
    goto cleanup;

  err = cudaMalloc(&d_result, sizeof(MultiplyResult));
  if (err != cudaSuccess)
    goto cleanup;

  err = cudaMalloc(&d_node_counter, sizeof(int));
  if (err != cudaSuccess)
    goto cleanup;

  // Copy inputs to device
  cudaMemcpy(d_x, &x, sizeof(GPUMatrixEdge), cudaMemcpyHostToDevice);
  cudaMemcpy(d_y, &y, sizeof(GPUMatrixEdge), cudaMemcpyHostToDevice);

  int zero = 0;
  cudaMemcpy(d_node_counter, &zero, sizeof(int), cudaMemcpyHostToDevice);

  // Launch kernel
  gpu_multiply2_kernel<<<1, 1>>>(d_x, d_y, var, gpu_mem.getMatrixNodePool(),
                                 d_result, d_node_counter);

  // Wait for completion
  err = cudaDeviceSynchronize();
  if (err != cudaSuccess) {
    fprintf(stderr, "Kernel launch failed: %s\n", cudaGetErrorString(err));
    goto cleanup;
  }

  // Copy result back
  cudaMemcpy(&result, d_result, sizeof(MultiplyResult), cudaMemcpyDeviceToHost);

cleanup:
  cudaFree(d_x);
  cudaFree(d_y);
  cudaFree(d_result);
  cudaFree(d_node_counter);

  return result;
}

cudaError_t GPUMultiply2Launcher::synchronize() {
  return cudaDeviceSynchronize();
}

} // namespace gpu_dd
