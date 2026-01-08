"""Direct test of CUDA kernels with performance comparison"""

import torch
import time
import numpy as np
from pathlib import Path

from torch.utils.cpp_extension import load

# Build CUDA extensions if not already built
print("="*80)
print("Building/Loading CUDA Extensions")
print("="*80)

# Load pillar projection
try:
    pillar_cuda = load(
        name='pillar_projection_cuda',
        sources=['cuda_ops/pillar_projection.cpp', 'cuda_ops/pillar_projection.cu'],
        extra_cuda_cflags=['-O3', '--use_fast_math'],
        extra_cflags=['-O3'],
        verbose=False
    )
    print("✅ Pillar projection CUDA loaded")
except Exception as e:
    print(f"❌ Failed to load pillar projection: {e}")
    pillar_cuda = None

# Load deformable sampling  
try:
    deform_cuda = load(
        name='deformable_sampling_cuda',
        sources=['cuda_ops/deformable_sampling.cpp', 'cuda_ops/deformable_sampling.cu'],
        extra_cuda_cflags=['-O3', '--use_fast_math'],
        extra_cflags=['-O3'],
        verbose=False
    )
    print("✅ Deformable sampling CUDA loaded")
except Exception as e:
    print(f"❌ Failed to load deformable sampling: {e}")
    deform_cuda = None

print("="*80)

# Test pillar projection
if pillar_cuda:
    print("\n" + "="*80)
    print("Testing Pillar Projection CUDA Kernel")
    print("="*80)
    
    from cuda_ops.pillar_projection import _pillar_projection_pytorch
    
    # Create test data
    # NOTE: Using fixed test parameters (not from model config)
    B, N_query, N_cam = 1, 200, 6
    H_img, W_img = 360, 640
    N_ref = 4
    
    bev_coords = torch.randn(B, N_query, 2).cuda() * 50.0
    camera_intrinsics = torch.randn(B, N_cam, 3, 3).cuda()
    camera_extrinsics = torch.randn(B, N_cam, 4, 4).cuda()
    # Test with fixed heights (trained models may use different values)
    ref_heights = torch.tensor([0.0, 1.0, 2.0, 3.0]).cuda()
    
    # Make extrinsics valid
    for b in range(B):
        for c in range(N_cam):
            camera_extrinsics[b, c, 3, :3] = 0
            camera_extrinsics[b, c, 3, 3] = 1
    
    # Test CUDA kernel
    print("\nTesting CUDA kernel...")
    try:
        cuda_output = pillar_cuda.fused_pillar_projection(
            bev_coords, camera_intrinsics, camera_extrinsics,
            ref_heights, H_img, W_img
        )
        print(f"  Output shape: {cuda_output.shape}")
        print(f"  No NaN: {'✅' if not torch.isnan(cuda_output).any() else '❌'}")
        print(f"  No Inf: {'✅' if not torch.isinf(cuda_output).any() else '❌'}")
        
        # Compare with PyTorch
        print("\nComparing with PyTorch reference...")
        torch_output = _pillar_projection_pytorch(
            bev_coords, camera_intrinsics, camera_extrinsics,
            ref_heights, H_img, W_img
        )
        
        max_diff = torch.abs(cuda_output - torch_output).max().item()
        print(f"  Max difference: {max_diff:.6e}")
        
        if max_diff < 1e-4:
            print(f"  ✅ CUDA kernel matches PyTorch reference")
        else:
            print(f"  ❌ CUDA kernel differs from PyTorch")
        
        # Benchmark
        print("\nBenchmarking (100 iterations)...")
        num_iters = 100
        
        # PyTorch
        torch.cuda.synchronize()
        torch_times = []
        for _ in range(num_iters):
            torch.cuda.synchronize()
            start = time.perf_counter()
            _ = _pillar_projection_pytorch(
                bev_coords, camera_intrinsics, camera_extrinsics,
                ref_heights, H_img, W_img
            )
            torch.cuda.synchronize()
            torch_times.append((time.perf_counter() - start) * 1000)
        
        # CUDA
        torch.cuda.synchronize()
        cuda_times = []
        for _ in range(num_iters):
            torch.cuda.synchronize()
            start = time.perf_counter()
            _ = pillar_cuda.fused_pillar_projection(
                bev_coords, camera_intrinsics, camera_extrinsics,
                ref_heights, H_img, W_img
            )
            torch.cuda.synchronize()
            cuda_times.append((time.perf_counter() - start) * 1000)
        
        pytorch_mean = np.mean(torch_times)
        cuda_mean = np.mean(cuda_times)
        speedup = pytorch_mean / cuda_mean
        
        print(f"\nPerformance Results:")
        print(f"  PyTorch: {pytorch_mean:.2f} ± {np.std(torch_times):.2f} ms")
        print(f"  CUDA:    {cuda_mean:.2f} ± {np.std(cuda_times):.2f} ms")
        print(f"  Speedup: {speedup:.2f}x")
        
        if speedup > 1.5:
            print(f"  ✅ Significant speedup achieved!")
        else:
            print(f"  ⚠️  Speedup less than expected (workload may be too small)")
        
    except Exception as e:
        print(f"❌ Error testing pillar projection: {e}")
        import traceback
        traceback.print_exc()

# Test deformable sampling
if deform_cuda:
    print("\n" + "="*80)
    print("Testing Deformable Sampling CUDA Kernel")
    print("="*80)
    
    from cuda_ops.deformable_sampling import _deformable_sampling_pytorch
    
    # Create test data
    B, N_cam, C, H, W = 1, 6, 256, 40, 40
    N_query, num_heads, N_ref, K = 100, 8, 4, 4
    
    value = torch.randn(B, N_cam, C, H, W).cuda()
    sampling_locations = torch.rand(B, N_query, num_heads, N_cam, N_ref, K, 2).cuda()
    attention_weights = torch.softmax(
        torch.randn(B, N_query, num_heads, N_cam, N_ref, K).cuda(), dim=-1
    )
    
    # Test CUDA kernel
    print("\nTesting CUDA kernel...")
    try:
        cuda_output = deform_cuda.fused_deformable_sampling(
            value, sampling_locations, attention_weights, False
        )
        print(f"  Output shape: {cuda_output.shape}")
        print(f"  No NaN: {'✅' if not torch.isnan(cuda_output).any() else '❌'}")
        print(f"  No Inf: {'✅' if not torch.isinf(cuda_output).any() else '❌'}")
        
        # Compare with PyTorch
        print("\nComparing with PyTorch reference...")
        torch_output = _deformable_sampling_pytorch(
            value, sampling_locations, attention_weights
        )
        
        max_diff = torch.abs(cuda_output - torch_output).max().item()
        print(f"  Max difference: {max_diff:.6e}")
        
        if max_diff < 1e-3:
            print(f"  ✅ CUDA kernel matches PyTorch reference")
        else:
            print(f"  ❌ CUDA kernel differs from PyTorch")
        
        # Benchmark
        print("\nBenchmarking (100 iterations)...")
        num_iters = 100
        
        # PyTorch
        torch.cuda.synchronize()
        torch_times = []
        for _ in range(num_iters):
            torch.cuda.synchronize()
            start = time.perf_counter()
            _ = _deformable_sampling_pytorch(
                value, sampling_locations, attention_weights
            )
            torch.cuda.synchronize()
            torch_times.append((time.perf_counter() - start) * 1000)
        
        # CUDA
        torch.cuda.synchronize()
        cuda_times = []
        for _ in range(num_iters):
            torch.cuda.synchronize()
            start = time.perf_counter()
            _ = deform_cuda.fused_deformable_sampling(
                value, sampling_locations, attention_weights, False
            )
            torch.cuda.synchronize()
            cuda_times.append((time.perf_counter() - start) * 1000)
        
        pytorch_mean = np.mean(torch_times)
        cuda_mean = np.mean(cuda_times)
        speedup = pytorch_mean / cuda_mean
        
        print(f"\nPerformance Results:")
        print(f"  PyTorch: {pytorch_mean:.2f} ± {np.std(torch_times):.2f} ms")
        print(f"  CUDA:    {cuda_mean:.2f} ± {np.std(cuda_times):.2f} ms")
        print(f"  Speedup: {speedup:.2f}x")
        
        if speedup > 2.0:
            print(f"  ✅ Excellent speedup achieved!")
        elif speedup > 1.5:
            print(f"  ✅ Good speedup achieved!")
        else:
            print(f"  ⚠️  Speedup less than expected")
        
    except Exception as e:
        print(f"❌ Error testing deformable sampling: {e}")
        import traceback
        traceback.print_exc()

print("\n" + "="*80)
print("CUDA Kernel Testing Complete!")
print("="*80)

