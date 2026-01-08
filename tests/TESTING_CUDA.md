# CUDA Performance and Correctness Testing

This directory contains comprehensive tests for CUDA kernel implementations.

## Test Files

### 1. `test_cuda_performance.py` - Pytest Suite
Full pytest test suite with detailed correctness and performance tests.

**Features:**
- ✅ Forward pass correctness tests (small, standard, large configs)
- ✅ Backward pass correctness tests (gradcheck, gradient comparison)
- ✅ Boundary sampling tests
- ✅ Performance benchmarks (forward, backward, end-to-end)
- ✅ Pillar projection tests

**Run with pytest:**
```bash
cd /home/ukenryu/map_test/lanelet2_python_api_for_autoware
pytest bevformer_map/tests/test_cuda_performance.py -v -s
```

**Run specific test classes:**
```bash
# Correctness tests only
pytest bevformer_map/tests/test_cuda_performance.py::TestDeformableSamplingCorrectness -v -s

# Performance tests only
pytest bevformer_map/tests/test_cuda_performance.py::TestDeformableSamplingPerformance -v -s
```

### 2. `test_cuda_quick.py` - Quick Standalone Test
Fast standalone script for quick verification.

**Features:**
- ✅ Forward pass correctness
- ✅ Backward pass correctness
- ✅ Forward pass performance
- ✅ Backward pass performance
- ✅ Easy to read output

**Run directly:**
```bash
cd /home/ukenryu/map_test/lanelet2_python_api_for_autoware/bevformer_map
python test_cuda_quick.py
```

### 3. `test_cuda_correctness.py` - Detailed Correctness Tests
Tests from the CUDA implementation phase, focused on numerical correctness.

**Run with pytest:**
```bash
pytest bevformer_map/tests/test_cuda_correctness.py -v -s
```

## Test Configurations

### Small Config (Quick Tests)
- Batch: 2
- Queries: 10
- Cameras: 2
- Channels: 64
- Image: 16x16
- Heads: 4
- Ref heights: 2
- Points: 2

### Standard Config (BEVFormer Default)
- Batch: 2
- Queries: 100
- Cameras: 6
- Channels: 256
- Image: 32x32
- Heads: 8
- Ref heights: 4
- Points: 4

### Large Config (Performance Testing)
- Batch: 4
- Queries: 200
- Cameras: 6
- Channels: 256
- Image: 64x64
- Heads: 8
- Ref heights: 4
- Points: 4

## Expected Results

### Correctness Thresholds

**Forward Pass:**
- Max absolute difference: < 1e-4
- Mean absolute difference: < 1e-5

**Backward Pass:**
- Max gradient difference: < 1e-3
- Mean gradient difference: < 1e-4

**Why these tolerances?**
- Float32 precision limits
- Different reduction orders in CUDA vs PyTorch
- Acceptable for deep learning (much smaller than typical gradients)

### Performance Targets

**Forward Pass:**
- Expected speedup: 3-5x over PyTorch
- CUDA time (standard config): ~3-5 ms
- PyTorch time (standard config): ~15-20 ms

**Backward Pass:**
- Expected speedup: 2-4x over PyTorch
- CUDA time (standard config): ~5-8 ms
- PyTorch time (standard config): ~20-30 ms

**End-to-End:**
- Expected speedup: 3-4x overall
- Training iteration: ~8-13 ms (CUDA) vs ~35-50 ms (PyTorch)

## Running All Tests

### Quick Verification (1 minute)
```bash
# Quick standalone test
cd /home/ukenryu/map_test/lanelet2_python_api_for_autoware/bevformer_map
python test_cuda_quick.py
```

### Full Test Suite (5-10 minutes)
```bash
# All performance tests
cd /home/ukenryu/map_test/lanelet2_python_api_for_autoware
pytest bevformer_map/tests/test_cuda_performance.py -v -s

# All correctness tests
pytest bevformer_map/tests/test_cuda_correctness.py -v -s
```

### Specific Tests
```bash
# Only forward correctness
pytest bevformer_map/tests/test_cuda_performance.py::TestDeformableSamplingCorrectness::test_forward_pass_standard -v -s

# Only forward performance
pytest bevformer_map/tests/test_cuda_performance.py::TestDeformableSamplingPerformance::test_forward_performance_standard -v -s

# Gradcheck (slow but thorough)
pytest bevformer_map/tests/test_cuda_performance.py::TestDeformableSamplingCorrectness::test_backward_pass_gradcheck -v -s
```

## Interpreting Results

### ✅ PASS Criteria

**Forward Pass:**
```
Max diff: 5.234e-05
Mean diff: 1.234e-06
✅ PASS: Forward pass is accurate
```

**Backward Pass:**
```
Value grad - Max diff: 0.000234, Mean diff: 0.000012
✅ PASS: Backward pass is accurate
```

**Performance:**
```
CUDA time:    3.456 ms
PyTorch time: 15.234 ms
Speedup:      4.41x
✅ PASS: CUDA is 4.41x faster
```

### ❌ FAIL Indicators

**Numerical Issues:**
```
Max diff: 0.05234  ← Too large!
❌ FAIL: Forward pass difference too large
```

**Performance Issues:**
```
Speedup: 0.85x  ← CUDA slower!
⚠️  WARNING: CUDA is slower
```

### Common Issues

**1. CUDA ops not built:**
```
❌ Failed to import CUDA ops: No module named 'deformable_sampling_cuda'
```
**Solution:** Build CUDA ops first:
```bash
cd bevformer_map/cuda_ops
./build_cuda.sh
```

**2. CUDA not available:**
```
❌ CUDA not available. Exiting.
```
**Solution:** Run on a machine with CUDA GPU

**3. Out of memory:**
```
RuntimeError: CUDA out of memory
```
**Solution:** Reduce batch size or use smaller config

## Continuous Integration

Add to your CI pipeline:
```yaml
- name: Test CUDA kernels
  run: |
    cd bevformer_map/cuda_ops
    ./build_cuda.sh
    cd ../..
    pytest bevformer_map/tests/test_cuda_correctness.py -v
```

## Debugging Failed Tests

### Enable verbose output:
```bash
pytest bevformer_map/tests/test_cuda_performance.py -v -s --tb=long
```

### Run with Python debugger:
```bash
pytest bevformer_map/tests/test_cuda_performance.py --pdb
```

### Check CUDA compilation:
```bash
cd bevformer_map/cuda_ops
python -c "import deformable_sampling_cuda; print(dir(deformable_sampling_cuda))"
```

### Profile CUDA kernels:
```bash
nsys profile python test_cuda_quick.py
```

## Performance Profiling

### Detailed timing breakdown:
```python
import torch.autograd.profiler as profiler

with profiler.profile(use_cuda=True) as prof:
    output = fused_deformable_sampling(value, locs, weights, mask)

print(prof.key_averages().table(sort_by="cuda_time_total"))
```

### Memory usage:
```python
torch.cuda.reset_peak_memory_stats()
output = fused_deformable_sampling(value, locs, weights, mask)
peak_mem = torch.cuda.max_memory_allocated() / 1024**2
print(f"Peak memory: {peak_mem:.2f} MB")
```

## Test Coverage

- ✅ Forward pass numerical correctness
- ✅ Backward pass numerical correctness (gradcheck)
- ✅ Backward pass gradient comparison
- ✅ Boundary sampling (edge cases)
- ✅ Forward performance benchmarks
- ✅ Backward performance benchmarks
- ✅ End-to-end performance
- ✅ Different input sizes
- ✅ Pillar projection correctness
- ✅ NaN/Inf handling
- ✅ Valid mask behavior

## Next Steps After Testing

1. ✅ Tests pass → Integrate into training pipeline
2. ❌ Correctness fails → Debug CUDA kernel implementation
3. ⚠️  Performance poor → Profile and optimize CUDA kernel

## Questions?

See also:
- `bevformer_map/cuda_ops/IMPLEMENTATION_SUMMARY.md` - CUDA implementation details
- `.cursor/COMPLETE_PYTORCH_MODULES.md` - PyTorch module documentation
- `.cursor/cuda_implementation_complete.md` - Implementation summary

