# BEVFormer Profiling Infrastructure

This directory contains profiling and benchmarking tools for the BEVFormer map reconstruction model, with specific support for automotive GPU deployment.

## Components

### 1. `cuda_profiler.py` - NVTX Profiling Utilities

Provides CUDA profiling with NVTX markers for Nsight Systems analysis.

**Usage:**

```python
from profiling import CUDAProfiler

profiler = CUDAProfiler()

# Profile a section of code
with profiler.range("map_decoder", color="blue"):
    output = model.map_decoder(image_features, intrinsics, extrinsics)

# Print summary
profiler.print_summary()

# Save results
profiler.save_results("profile_results.json")
```

### 2. `benchmark_suite.py` - End-to-End Benchmarking

Comprehensive benchmark suite for measuring:
- Inference latency (forward pass)
- Training throughput (forward + backward)
- GPU memory usage
- Component-level timings

**Command Line Usage:**

```bash
# Run full benchmark suite
python -m profiling.benchmark_suite \
    --device cuda \
    --precision fp32 \
    --batch_size 1 \
    --inference_iters 100 \
    --training_iters 50 \
    --output benchmark_results.json
```

**Programmatic Usage:**

```python
from profiling import BenchmarkSuite

benchmark = BenchmarkSuite(device='cuda', precision='fp32')

# Run complete benchmark
results = benchmark.run_full_benchmark(
    inference_iterations=100,
    training_iterations=50,
    batch_size=1
)

# Save results
benchmark.save_results('results.json')
```

### 3. `automotive_profile.py` - Orin-Specific Profiling

Automotive-specific profiling for NVIDIA Orin deployment:
- Latency jitter analysis (P99, P99.9)
- Thermal stress testing
- Power consumption monitoring
- Real-time performance validation

**Command Line Usage:**

```bash
# Measure latency jitter
python -m profiling.automotive_profile \
    --test jitter \
    --iterations 1000 \
    --output orin_jitter.json

# Run thermal stress test (5 minutes)
python -m profiling.automotive_profile \
    --test thermal \
    --duration 5.0 \
    --output orin_thermal.json

# Run both tests
python -m profiling.automotive_profile \
    --test both \
    --output orin_complete.json
```

### 4. `analyze_profile.py` - Profile Analysis

Tools for analyzing Nsight Systems profiling output.

**Usage:**

```bash
# Analyze single profile
python -m profiling.analyze_profile \
    --report nsys_export.json \
    --output analysis.json

# Compare baseline vs optimized
python -m profiling.analyze_profile \
    --compare baseline.json optimized.json
```

## Workflow

### Step 1: Baseline Profiling

Establish baseline performance before optimization:

```bash
# 1. Run benchmark suite
python -m profiling.benchmark_suite \
    --output baseline_benchmark.json

# 2. Profile with Nsight Systems
nsys profile -o baseline_profile \
    python your_training_script.py

# 3. Export and analyze
nsys export -t json -o baseline_nsys.json baseline_profile.qdrep
python -m profiling.analyze_profile --report baseline_nsys.json
```

### Step 2: Add NVTX Markers

Instrument your code with NVTX markers:

```python
from profiling import nvtx_range

class DirectCrossAttentionDecoder(nn.Module):
    def forward(self, image_features, intrinsics, extrinsics):
        with nvtx_range("self_attention", color="blue"):
            queries = self._self_attention(queries)
        
        with nvtx_range("cross_attention", color="green"):
            queries = self._cross_attention(queries, image_features)
        
        with nvtx_range("prediction_heads", color="red"):
            output = self._predict(queries)
        
        return output
```

### Step 3: Profile with Markers

```bash
# Profile with NVTX markers visible
nsys profile -o detailed_profile \
    --trace=cuda,nvtx \
    --cuda-memory-usage=true \
    python your_script.py

# Open in Nsight Systems GUI for visualization
nsys-ui detailed_profile.qdrep
```

### Step 4: Optimize and Compare

After implementing CUDA optimizations:

```bash
# Run optimized benchmark
python -m profiling.benchmark_suite \
    --output optimized_benchmark.json

# Compare results
python -m profiling.analyze_profile \
    --compare baseline_benchmark.json optimized_benchmark.json
```

### Step 5: Automotive Validation

For Orin deployment:

```bash
# Test on Orin hardware
python -m profiling.automotive_profile \
    --test both \
    --duration 10.0 \
    --output orin_validation.json
```

## Key Metrics

### Inference Metrics
- **Mean Latency**: Average inference time
- **P99 Latency**: 99th percentile (automotive safety requirement)
- **Throughput**: Frames per second
- **Memory Usage**: Peak GPU memory

### Training Metrics
- **Forward Pass**: Time for forward computation
- **Backward Pass**: Time for gradient computation
- **Samples/Second**: Training throughput

### Automotive Metrics (Orin)
- **Latency Jitter**: Max - Min latency (stability)
- **Thermal Stability**: Temperature variation under load
- **Real-Time Compliance**: P99 < 50ms target

## Expected Performance Targets

### Baseline (PyTorch, no optimization)
- Inference: ~120ms/frame
- Training: ~8 samples/second
- Memory: ~4.2GB

### After CUDA Optimization
- Inference: <50ms/frame (target)
- Training: >15 samples/second (target)
- Memory: <2GB (target)

### Orin Specific
- P99 Latency: <50ms
- Thermal: <75°C sustained
- Jitter: <20ms

## Dependencies

```bash
# Core dependencies
pip install torch numpy

# For NVTX profiling
pip install nvtx

# For Nsight Systems
# Download from: https://developer.nvidia.com/nsight-systems
# Available on x86 and ARM (Orin)

# Orin-specific (installed by default on Jetson)
# tegrastats - for power monitoring
```

## Tips

1. **Warmup**: Always run warmup iterations before benchmarking
2. **Synchronization**: Use `torch.cuda.synchronize()` for accurate timing
3. **Batch Size**: Test with target deployment batch size (usually 1 for automotive)
4. **Precision**: Profile with target precision (FP32, FP16, INT8)
5. **Hardware**: Profile on target hardware when possible (Orin for automotive)

## References

- [Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/)
- [CUDA Profiling Guide](https://docs.nvidia.com/cuda/profiler-users-guide/)
- [NVTX Documentation](https://docs.nvidia.com/cuda/profiler-users-guide/index.html#nvtx)

