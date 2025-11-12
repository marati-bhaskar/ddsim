/*
 * Copyright (c) 2023 - 2025 Chair for Design Automation, TUM
 * Copyright (c) 2025 Munich Quantum Software Company GmbH
 * All rights reserved.
 *
 * SPDX-License-Identifier: MIT
 *
 * Licensed under the MIT License
 */

#include "../build/_deps/mqt-core-src/include/mqt-core/dd/Package.hpp"
#include "gpu_multiply2.cuh"

#include <chrono>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>

using json = nlohmann::json;
using namespace std::chrono;

class Multiply2Benchmark {
public:
  struct BenchmarkResult {
    double cpu_time_ms;
    double gpu_time_ms;
    double gpu_transfer_time_ms;
    double gpu_compute_time_ms;
    double speedup;
    size_t num_nodes;
    size_t num_qubits;
    std::string algorithm;
    bool success;
  };

  Multiply2Benchmark(size_t max_nodes = 1000000)
      : gpu_mem_(max_nodes), max_nodes_(max_nodes) {}

  bool initialize() {
    // Initialize GPU
    cudaError_t err = gpu_dd::GPUMultiply2Launcher::initialize();
    if (err != cudaSuccess) {
      std::cerr << "Failed to initialize GPU\n";
      return false;
    }

    // Allocate GPU memory
    err = gpu_mem_.allocate();
    if (err != cudaSuccess) {
      std::cerr << "Failed to allocate GPU memory\n";
      return false;
    }

    std::cout << "GPU initialization successful\n";
    return true;
  }

  BenchmarkResult runCPUMultiply2(const dd::MatrixDD& x, const dd::MatrixDD& y,
                                  dd::Qubit var, dd::Package& dd_package) {
    BenchmarkResult result;
    result.algorithm = "CPU";

    auto start = high_resolution_clock::now();

    // Call CPU multiply2
    auto cpu_result = dd_package.multiply(x, y);

    auto end = high_resolution_clock::now();

    result.cpu_time_ms = duration<double, std::milli>(end - start).count();
    result.success = true;

    return result;
  }

  BenchmarkResult runGPUMultiply2(const dd::MatrixDD& x, const dd::MatrixDD& y,
                                  dd::Qubit var) {
    BenchmarkResult result;
    result.algorithm = "GPU";

    auto total_start = high_resolution_clock::now();

    // Step 1: Transfer to GPU
    auto transfer_start = high_resolution_clock::now();

    gpu_dd::GPUMatrixEdge gpu_x = convertToGPUEdge(x);
    gpu_dd::GPUMatrixEdge gpu_y = convertToGPUEdge(y);

    auto transfer_end = high_resolution_clock::now();
    result.gpu_transfer_time_ms =
        duration<double, std::milli>(transfer_end - transfer_start).count();

    // Step 2: GPU computation
    auto compute_start = high_resolution_clock::now();

    auto gpu_result =
        gpu_dd::GPUMultiply2Launcher::launch(gpu_x, gpu_y, var, gpu_mem_);

    auto compute_end = high_resolution_clock::now();
    result.gpu_compute_time_ms =
        duration<double, std::milli>(compute_end - compute_start).count();

    auto total_end = high_resolution_clock::now();
    result.gpu_time_ms =
        duration<double, std::milli>(total_end - total_start).count();

    result.success = gpu_result.success;

    return result;
  }

  BenchmarkResult compareBoth(const dd::MatrixDD& x, const dd::MatrixDD& y,
                              dd::Qubit var, dd::Package& dd_package,
                              size_t num_qubits,
                              const std::string& algorithm_name) {
    BenchmarkResult result;
    result.num_qubits = num_qubits;
    result.algorithm = algorithm_name;

    // Run CPU version
    auto cpu_result = runCPUMultiply2(x, y, var, dd_package);
    result.cpu_time_ms = cpu_result.cpu_time_ms;

    // Run GPU version
    auto gpu_result = runGPUMultiply2(x, y, var);
    result.gpu_time_ms = gpu_result.gpu_time_ms;
    result.gpu_transfer_time_ms = gpu_result.gpu_transfer_time_ms;
    result.gpu_compute_time_ms = gpu_result.gpu_compute_time_ms;

    // Calculate speedup
    if (result.gpu_time_ms > 0) {
      result.speedup = result.cpu_time_ms / result.gpu_time_ms;
    }

    result.success = cpu_result.success && gpu_result.success;

    return result;
  }

  void saveResults(const std::vector<BenchmarkResult>& results,
                   const std::string& filename) {
    json j = json::array();

    for (const auto& result : results) {
      json entry = {{"algorithm", result.algorithm},
                    {"num_qubits", result.num_qubits},
                    {"cpu_time_ms", result.cpu_time_ms},
                    {"gpu_time_ms", result.gpu_time_ms},
                    {"gpu_transfer_time_ms", result.gpu_transfer_time_ms},
                    {"gpu_compute_time_ms", result.gpu_compute_time_ms},
                    {"speedup", result.speedup},
                    {"success", result.success}};
      j.push_back(entry);
    }

    std::ofstream file(filename);
    file << j.dump(2);
    file.close();

    std::cout << "Results saved to " << filename << "\n";
  }

  void printResults(const std::vector<BenchmarkResult>& results) {
    std::cout << "\n=== Benchmark Results ===\n\n";
    std::cout << "Algorithm | Qubits | CPU (ms) | GPU Total (ms) | "
              << "GPU Transfer (ms) | GPU Compute (ms) | Speedup\n";
    std::cout << std::string(100, '-') << "\n";

    for (const auto& r : results) {
      printf("%-10s | %6zu | %8.3f | %14.3f | %17.3f | %16.3f | %7.2fx\n",
             r.algorithm.c_str(), r.num_qubits, r.cpu_time_ms, r.gpu_time_ms,
             r.gpu_transfer_time_ms, r.gpu_compute_time_ms, r.speedup);
    }
    std::cout << "\n";
  }

private:
  gpu_dd::GPUMemoryManager gpu_mem_;
  size_t max_nodes_;

  gpu_dd::GPUMatrixEdge convertToGPUEdge(const dd::MatrixDD& edge) {
    gpu_dd::GPUComplex weight(
        edge.w.r->val, // Assuming RealNumber has val member
        edge.w.i->val);

    // Simplified conversion - in practice, need full DD traversal
    gpu_dd::GPUMatrixEdge gpu_edge(nullptr, weight);

    // TODO: Implement full DD traversal and conversion

    return gpu_edge;
  }
};

int main(int argc, char** argv) {
  std::cout << "=== GPU Multiply2 Benchmark ===" << std::endl;

  // Initialize benchmark
  Multiply2Benchmark benchmark(1000000);
  if (!benchmark.initialize()) {
    return 1;
  }

  // Create DD package for CPU tests
  auto dd_package = std::make_unique<dd::Package>(32);

  std::vector<Multiply2Benchmark::BenchmarkResult> results;

  // Example: Benchmark different qubit counts
  for (size_t n_qubits : {4, 8, 12, 16, 20}) {
    std::cout << "\nBenchmarking " << n_qubits << " qubits...\n";

    // Create test matrices (example: Hadamard on all qubits)
    // TODO: Implement actual quantum gate DD creation

    // For now, create dummy DDs
    auto x = dd::MatrixDD::one();
    auto y = dd::MatrixDD::one();

    auto result = benchmark.compareBoth(x, y, n_qubits - 1, *dd_package,
                                        n_qubits, "Hadamard");

    results.push_back(result);
  }

  // Print and save results
  benchmark.printResults(results);
  benchmark.saveResults(results, "gpu_benchmark_results.json");

  return 0;
}
