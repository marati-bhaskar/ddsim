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

#include <cassert>
#include <iostream>

using namespace gpu_dd;

void test_gpu_complex() {
  std::cout << "Testing GPUComplex..." << std::endl;

  GPUComplex a(1.0, 0.0);
  GPUComplex b(0.0, 1.0);
  GPUComplex c = a * b;

  assert(c.r == 0.0 && c.i == 1.0);

  GPUComplex d = a + b;
  assert(d.r == 1.0 && d.i == 1.0);

  GPUComplex zero(0.0, 0.0);
  assert(zero.exactlyZero());

  GPUComplex one(1.0, 0.0);
  assert(one.exactlyOne());

  std::cout << "  ✓ GPUComplex tests passed" << std::endl;
}

void test_gpu_edge() {
  std::cout << "Testing GPUEdge..." << std::endl;

  GPUMatrixNode node;
  node.v = 5;

  GPUComplex weight(0.707, 0.0);
  GPUMatrixEdge edge(&node, weight);

  assert(edge.p == &node);
  assert(!edge.isTerminal());
  assert(!edge.isIdentity());

  GPUMatrixEdge terminal(nullptr, weight);
  assert(terminal.isTerminal());
  assert(terminal.isIdentity());

  std::cout << "  ✓ GPUEdge tests passed" << std::endl;
}

void test_gpu_memory_manager() {
  std::cout << "Testing GPUMemoryManager..." << std::endl;

  GPUMemoryManager mem(1000);

  cudaError_t err = mem.allocate();
  assert(err == cudaSuccess);

  assert(mem.getMatrixNodePool() != nullptr);
  assert(mem.getVectorNodePool() != nullptr);

  mem.deallocate();

  std::cout << "  ✓ GPUMemoryManager tests passed" << std::endl;
}

void test_gpu_multiply2_simple() {
  std::cout << "Testing GPU multiply2 (simple case)..." << std::endl;

  // Initialize GPU
  cudaError_t err = GPUMultiply2Launcher::initialize();
  assert(err == cudaSuccess);

  // Allocate memory
  GPUMemoryManager mem(1000);
  err = mem.allocate();
  assert(err == cudaSuccess);

  // Create simple test case: identity × identity
  GPUMatrixEdge x(nullptr, GPUComplex(1.0, 0.0));
  GPUMatrixEdge y(nullptr, GPUComplex(1.0, 0.0));

  MultiplyResult result = GPUMultiply2Launcher::launch(x, y, 0, mem);

  assert(result.success);
  assert(result.weight.r == 1.0);
  assert(result.weight.i == 0.0);

  std::cout << "  ✓ GPU multiply2 simple test passed" << std::endl;
}

void test_gpu_transfer() {
  std::cout << "Testing CPU-GPU transfer..." << std::endl;

  double real = 0.707;
  double imag = 0.707;

  GPUComplex gpu_val = DDTransferManager::cpuToGPUComplex(real, imag);
  assert(gpu_val.r == real);
  assert(gpu_val.i == imag);

  double out_real, out_imag;
  DDTransferManager::gpuToCPUComplex(gpu_val, out_real, out_imag);
  assert(out_real == real);
  assert(out_imag == imag);

  std::cout << "  ✓ Transfer tests passed" << std::endl;
}

int main() {
  std::cout << "\n=== GPU Multiply2 Test Suite ===\n" << std::endl;

  try {
    test_gpu_complex();
    test_gpu_edge();
    test_gpu_memory_manager();
    test_gpu_transfer();
    test_gpu_multiply2_simple();

    std::cout << "\n✓ All tests passed!" << std::endl;
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "\n✗ Test failed: " << e.what() << std::endl;
    return 1;
  }
}
