/*
 * Copyright (c) 2023 - 2025 Chair for Design Automation, TUM
 * Copyright (c) 2025 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#ifndef GPU_DD_TYPES_CUH
#define GPU_DD_TYPES_CUH

#include <cstdint>
#include <cuda_runtime.h>

namespace gpu_dd {

// GPU-compatible complex number
struct GPUComplex {
  double r; // real part
  double i; // imaginary part

  __device__ __host__ GPUComplex() : r(0.0), i(0.0) {}
  __device__ __host__ GPUComplex(double real, double imag) : r(real), i(imag) {}

  __device__ __host__ GPUComplex operator*(const GPUComplex& other) const {
    return GPUComplex(r * other.r - i * other.i, r * other.i + i * other.r);
  }

  __device__ __host__ GPUComplex operator+(const GPUComplex& other) const {
    return GPUComplex(r + other.r, i + other.i);
  }

  __device__ __host__ bool exactlyZero() const { return r == 0.0 && i == 0.0; }

  __device__ __host__ bool exactlyOne() const { return r == 1.0 && i == 0.0; }
};

// GPU-compatible edge structure
template <typename NodeType> struct GPUEdge {
  NodeType* p;  // pointer to node
  GPUComplex w; // edge weight

  __device__ __host__ GPUEdge() : p(nullptr), w() {}
  __device__ __host__ GPUEdge(NodeType* ptr, const GPUComplex& weight)
      : p(ptr), w(weight) {}

  __device__ __host__ bool isTerminal() const { return p == nullptr; }

  __device__ __host__ bool isIdentity() const {
    return isTerminal() && !w.exactlyZero();
  }
};

// GPU-compatible vector node (2 edges)
struct GPUVectorNode {
  uint16_t v;                  // variable index (qubit level)
  GPUEdge<GPUVectorNode> e[2]; // 2 edges for RADIX=2

  __device__ __host__ GPUVectorNode() : v(0) {}
};

// GPU-compatible matrix node (4 edges)
struct GPUMatrixNode {
  uint16_t v;                  // variable index (qubit level)
  GPUEdge<GPUMatrixNode> e[4]; // 4 edges for NEDGE=4

  __device__ __host__ GPUMatrixNode() : v(0) {}
};

// Type aliases
using GPUVectorEdge = GPUEdge<GPUVectorNode>;
using GPUMatrixEdge = GPUEdge<GPUMatrixNode>;

// Constants
constexpr uint8_t GPU_RADIX = 2;
constexpr uint8_t GPU_NEDGE = 4;

// Result structure for multiply2
struct MultiplyResult {
  GPUMatrixNode* node_ptr;
  GPUComplex weight;
  bool success;

  __device__ __host__ MultiplyResult()
      : node_ptr(nullptr), weight(), success(false) {}
};

} // namespace gpu_dd

#endif // GPU_DD_TYPES_CUH
