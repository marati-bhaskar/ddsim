# Quick Start Guide: GPU-Accelerated Multiply2 Benchmarking

This guide will get you up and running with GPU-accelerated decision diagram multiply2 benchmarking in under 10 minutes.

## Prerequisites Check

Run this to verify your system is ready:

```bash
# Check CUDA
nvcc --version
nvidia-smi

# Check CMake
cmake --version  # Should be 3.18+

# Check Python (for analysis)
python3 --version  # Should be 3.8+
```

## One-Command Setup

```bash
cd /home/rgbsm/quantum/mqt-ddsim/gpu_kernel
./setup_gpu_testbed.sh
```

This script will:

- ✓ Verify CUDA installation
- ✓ Check for NVIDIA GPU
- ✓ Build GPU kernels
- ✓ Run unit tests
- ✓ Prepare benchmark environment

## Running Your First Benchmark

### Step 1: Run GPU Benchmark

```bash
cd /home/rgbsm/quantum/mqt-ddsim/gpu_kernel/build
./gpu_benchmark
```

Output example:

```
=== GPU Multiply2 Benchmark ===
GPU Device: NVIDIA GeForce RTX 3080
Compute Capability: 8.6
Global Memory: 10.00 GB

Benchmarking 4 qubits...
Benchmarking 8 qubits...
Benchmarking 12 qubits...
Benchmarking 16 qubits...
Benchmarking 20 qubits...

=== Benchmark Results ===

Algorithm | Qubits | CPU (ms) | GPU Total (ms) | GPU Transfer (ms) | GPU Compute (ms) | Speedup
----------------------------------------------------------------------------------------------------
Hadamard  |      4 |    0.125 |          0.450 |             0.300 |            0.150 |   0.28x
Hadamard  |      8 |    2.340 |          1.230 |             0.340 |            0.890 |   1.90x
Hadamard  |     12 |   45.120 |         12.340 |             1.120 |           11.220 |   3.66x
Hadamard  |     16 |  512.340 |         89.450 |             3.210 |           86.240 |   5.73x
Hadamard  |     20 | 8234.120 |        987.650 |            12.340 |          975.310 |   8.34x

Results saved to gpu_benchmark_results.json
```

### Step 2: Generate CPU Baseline (Optional)

To compare with official MQT Core CPU implementation:

```bash
cd /home/rgbsm/quantum/mqt-ddsim/build
cmake .. -DBUILD_MQT_CORE_BENCHMARKS=ON
cmake --build . --target mqt-core-dd-eval -- baseline
```

This creates `results_baseline.json` in your build directory.

### Step 3: Compare Results

Install MQT Core evaluation tools:

```bash
pip install mqt.core[evaluation]
```

Compare CPU vs GPU:

```bash
mqt-core-dd-compare \
    /home/rgbsm/quantum/mqt-ddsim/build/results_baseline.json \
    /home/rgbsm/quantum/mqt-ddsim/gpu_kernel/build/gpu_benchmark_results.json \
    --output comparison_report.txt
```

Or use Python:

```python
from mqt.core.dd_evaluation import compare

baseline = "/home/rgbsm/quantum/mqt-ddsim/build/results_baseline.json"
gpu_results = (
    "/home/rgbsm/quantum/mqt-ddsim/gpu_kernel/build/gpu_benchmark_results.json"
)

compare(baseline, gpu_results, no_split=False, dd=True)
```

## Understanding the Results

### Speedup Interpretation

- **< 1.0x**: GPU slower (transfer overhead dominates)
- **1-3x**: Modest improvement
- **3-10x**: Good speedup
- **> 10x**: Excellent speedup

### When to Use GPU

✓ **Use GPU when:**

- Circuit has > 12 qubits
- Many multiply2 operations
- Batch processing

✗ **Stay with CPU when:**

- Small circuits (< 8 qubits)
- Few operations
- Memory constrained

## Customizing Benchmarks

### Test Different Algorithms

Edit `gpu_kernel/benchmark/gpu_benchmark.cpp`:

```cpp
// Add your test cases
for (auto algo : {"GHZ", "QFT", "Grover"}) {
    for (size_t n : {8, 12, 16, 20, 24}) {
        // Create quantum circuit for 'algo' with 'n' qubits
        auto result = benchmark.compareBoth(...);
        results.push_back(result);
    }
}
```

Rebuild and run:

```bash
cd build
cmake --build . --target gpu_benchmark
./gpu_benchmark
```

### Adjust GPU Memory

For larger circuits, increase memory allocation:

```cpp
// In gpu_benchmark.cpp
Multiply2Benchmark benchmark(10000000);  // 10M nodes instead of 1M
```

## Monitoring GPU Usage

Watch GPU utilization in real-time:

```bash
watch -n 0.1 nvidia-smi
```

Profile GPU kernels:

```bash
nvprof ./gpu_benchmark
# or
nsys profile --stats=true ./gpu_benchmark
```

## Troubleshooting

### Problem: "CUDA out of memory"

**Solution**: Reduce batch size or max_nodes:

```cpp
GPUMemoryManager mem(500000);  // Smaller pool
```

### Problem: "No GPU detected"

**Solution**: Check driver and runtime:

```bash
nvidia-smi
ls -l /dev/nvidia*
```

### Problem: Slow performance

**Solution**: Profile to find bottleneck:

```bash
nvprof --print-gpu-trace ./gpu_benchmark
```

Look for:

- High `memcpy` time → Transfer overhead
- Low kernel utilization → Too small workload
- High memory usage → Reduce allocations

## Next Steps

1. **Optimize Data Transfer**: Implement persistent GPU memory
2. **Batch Operations**: Process multiple circuits together
3. **Advanced Algorithms**: Implement other DD operations on GPU
4. **Custom Kernels**: Tune for your specific workload

## Example: Complete Workflow

```bash
# 1. Setup
cd /home/rgbsm/quantum/mqt-ddsim/gpu_kernel
./setup_gpu_testbed.sh

# 2. Run benchmark
cd build
./gpu_benchmark > benchmark.log 2>&1

# 3. Analyze results
python3 << 'EOF'
import json
with open('gpu_benchmark_results.json') as f:
    data = json.load(f)

for result in data:
    if result['speedup'] > 3.0:
        print(f"✓ {result['algorithm']} @ {result['num_qubits']} qubits: "
              f"{result['speedup']:.2f}x speedup")
EOF

# 4. Compare with baseline
mqt-core-dd-compare \
    ../../build/results_baseline.json \
    gpu_benchmark_results.json \
    --dd --no_split
```

## Getting Help

- **Documentation**: See `README.md` in this directory
- **Issues**: Check kernel errors with `cuda-memcheck ./gpu_benchmark`
- **Performance**: Profile with `nvprof` or NVIDIA Nsight Systems
- **MQT Core Docs**: https://mqt.readthedocs.io/projects/core/en/latest/dd_package_evaluation.html

## Summary

You now have a complete GPU testbed for benchmarking decision diagram operations! The setup includes:

✓ GPU-accelerated multiply2 kernel
✓ CPU-GPU data transfer pipeline
✓ Comprehensive benchmarking framework
✓ Integration with MQT Core evaluation tools
✓ Performance analysis utilities

Happy benchmarking! 🚀
