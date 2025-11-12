# GPU-Accelerated Decision Diagram Multiply2

This directory contains GPU-accelerated implementation of the `multiply2` algorithm for decision diagram operations in quantum circuit simulation.

## Overview

The GPU implementation provides:

- CUDA kernels for DD matrix multiplication
- Efficient CPU-GPU data transfer
- Benchmarking framework to compare CPU vs GPU performance
- Integration with MQT Core evaluation framework

## Directory Structure

```
gpu_kernel/
├── include/
│   ├── gpu_dd_types.cuh       # GPU data structures (nodes, edges)
│   └── gpu_multiply2.cuh      # GPU kernel headers
├── src/
│   └── gpu_multiply2.cu       # GPU kernel implementation
├── benchmark/
│   └── gpu_benchmark.cpp      # Benchmarking tool
├── test/
│   └── test_gpu_multiply2.cpp # Unit tests
├── CMakeLists.txt             # Build configuration
└── README.md                  # This file
```

## Requirements

### Hardware

- NVIDIA GPU with Compute Capability 7.0+ (Volta or newer)
- Minimum 4GB GPU memory

### Software

- CUDA Toolkit 11.0 or newer
- CMake 3.18 or newer
- C++20 compatible compiler
- Python 3.8+ (for benchmarking analysis)

## Building

### 1. Configure CMake

```bash
cd /home/rgbsm/quantum/mqt-ddsim/gpu_kernel
mkdir build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
```

### 2. Build

```bash
cmake --build . --parallel $(nproc)
```

This will create:

- `libgpu_multiply2.a` - GPU kernel library
- `gpu_benchmark` - Benchmarking executable
- `gpu_multiply2_test` - Test executable

## Running Tests

### Unit Tests

```bash
./gpu_multiply2_test
```

Expected output:

```
=== GPU Multiply2 Test Suite ===

Testing GPUComplex...
  ✓ GPUComplex tests passed
Testing GPUEdge...
  ✓ GPUEdge tests passed
Testing GPUMemoryManager...
  ✓ GPUMemoryManager tests passed
Testing CPU-GPU transfer...
  ✓ Transfer tests passed
Testing GPU multiply2 (simple case)...
  ✓ GPU multiply2 simple test passed

✓ All tests passed!
```

### Benchmark

```bash
./gpu_benchmark
```

This will:

1. Initialize GPU context
2. Run multiply2 on both CPU and GPU
3. Measure execution times
4. Calculate speedup
5. Save results to `gpu_benchmark_results.json`

## Integration with MQT Core Benchmarking

### Generate Baseline (CPU) Results

From the main mqt-ddsim build directory:

```bash
cd /home/rgbsm/quantum/mqt-ddsim/build
cmake .. -DBUILD_MQT_CORE_BENCHMARKS=ON
cmake --build . --target mqt-core-dd-eval -- baseline
```

This generates `results_baseline.json`.

### Generate GPU Results

```bash
cd /home/rgbsm/quantum/mqt-ddsim/gpu_kernel/build
./gpu_benchmark
# This generates gpu_benchmark_results.json
```

### Compare Results

Using MQT Core's comparison tool:

```bash
# Install mqt-core with evaluation tools
pip install mqt.core[evaluation]

# Compare results
mqt-core-dd-compare \
    /path/to/results_baseline.json \
    /path/to/gpu_benchmark_results.json \
    --output comparison_report.txt
```

Or using Python:

```python
from mqt.core.dd_evaluation import compare

compare("results_baseline.json", "gpu_benchmark_results.json", no_split=False, dd=True)
```

## Architecture

### Data Flow

```
CPU DD Structure
       ↓
   [Transfer to GPU]
       ↓
GPU DD Structure (GPUEdge, GPUMatrixNode)
       ↓
   [GPU Kernel: multiply2]
       ↓
GPU Result
       ↓
   [Transfer to CPU]
       ↓
CPU DD Structure
```

### GPU Kernel Design

The `gpu_multiply2_kernel` implements:

1. **Base Cases**
   - Zero edge handling
   - Identity matrix optimization
   - Terminal node detection

2. **Matrix Multiplication**
   - 2×2 matrix decomposition
   - Recursive edge processing
   - Weight factorization

3. **Memory Management**
   - Pre-allocated node pools
   - Atomic operations for node allocation
   - Unified memory for transfers

## Performance Considerations

### When GPU is Faster

- Large circuits (>12 qubits)
- Deep circuits (many gates)
- Batch processing multiple circuits

### When CPU is Faster

- Small circuits (<8 qubits)
- Sparse decision diagrams
- Operations dominated by control flow

### Optimization Tips

1. **Batch Operations**: Process multiple multiply2 calls together
2. **Persistent Memory**: Reuse GPU allocations across calls
3. **Asynchronous Transfers**: Overlap compute and transfer
4. **Custom Allocators**: Use memory pools for frequent allocations

## Benchmark Results Format

The `gpu_benchmark_results.json` follows this schema:

```json
[
  {
    "algorithm": "Hadamard",
    "num_qubits": 16,
    "cpu_time_ms": 125.4,
    "gpu_time_ms": 45.2,
    "gpu_transfer_time_ms": 12.1,
    "gpu_compute_time_ms": 33.1,
    "speedup": 2.77,
    "success": true
  }
]
```

## Extending the Implementation

### Adding New Operations

1. Define GPU data structures in `gpu_dd_types.cuh`
2. Implement device functions in `gpu_multiply2.cu`
3. Create host wrappers in `gpu_multiply2.cuh`
4. Add tests in `test/`
5. Update benchmarks

### Optimizing for Specific Hardware

Edit `CMakeLists.txt` to target your GPU architecture:

```cmake
set_property(TARGET gpu_multiply2
    PROPERTY CUDA_ARCHITECTURES 80 86)  # Ampere
```

Common architectures:

- Volta (V100): 70
- Turing (T4, RTX 20xx): 75
- Ampere (A100, RTX 30xx): 80, 86
- Hopper (H100): 90

## Troubleshooting

### CUDA Out of Memory

- Reduce `max_nodes` in GPUMemoryManager
- Process circuits in smaller batches
- Use GPU with more memory

### Slow Performance

- Check if data transfer dominates (reduce transfer overhead)
- Verify GPU is being utilized (`nvidia-smi`)
- Profile with `nvprof` or NVIDIA Nsight

### Build Errors

- Ensure CUDA toolkit is in PATH
- Check CMake finds correct CUDA version
- Verify GPU architecture is supported

## References

1. [MQT DDSIM Documentation](https://mqt.readthedocs.io/projects/ddsim/)
2. [MQT Core DD Package](https://mqt.readthedocs.io/projects/core/en/latest/dd_package_evaluation.html)
3. [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)

## Contributing

When adding features:

1. Add tests in `test/`
2. Update benchmarks
3. Document in this README
4. Profile performance impact

## License

Same as MQT DDSIM (MIT License)
