"""Test suite for CUDA operations - verifying correctness and performance"""

import torch
import torch.nn as nn
import numpy as np
import time
from pathlib import Path


def test_pillar_projection_correctness():
    """Test pillar projection: CUDA vs PyTorch implementation"""
    print("\n" + "="*80)
    print("TEST 1: Pillar Projection Correctness")
    print("="*80)
    
    try:
        from cuda_ops.pillar_projection import fused_pillar_projection, _pillar_projection_pytorch, CUDA_AVAILABLE
        
        # Enforce CUDA testing
        if not CUDA_AVAILABLE:
            print("\n❌ CUDA kernel not built! Please run:")
            print("   cd cuda_ops")
            print("   python setup.py build_ext --inplace")
            return False, False
        
        # Create test inputs
        B, N_query, N_cam = 1, 50, 6
        H_img, W_img = 360, 640
        N_ref = 4
        
        bev_coords = torch.randn(B, N_query, 2).cuda() * 50.0  # BEV coords in meters
        camera_intrinsics = torch.randn(B, N_cam, 3, 3).cuda()
        camera_extrinsics = torch.randn(B, N_cam, 4, 4).cuda()
        ref_heights = torch.tensor([0.0, 1.0, 2.0, 3.0]).cuda()
        
        # Make extrinsics valid SE(3) transforms
        for b in range(B):
            for c in range(N_cam):
                camera_extrinsics[b, c, 3, :3] = 0
                camera_extrinsics[b, c, 3, 3] = 1
        
        print(f"Test configuration:")
        print(f"  Batch size: {B}")
        print(f"  Num queries: {N_query}")
        print(f"  Num cameras: {N_cam}")
        print(f"  Num heights: {N_ref}")
        print(f"  CUDA kernel: {'Available ✅' if CUDA_AVAILABLE else 'Not available ❌'}")
        
        # PyTorch reference implementation
        print("\nRunning PyTorch reference...")
        torch_output = _pillar_projection_pytorch(
            bev_coords, camera_intrinsics, camera_extrinsics,
            ref_heights, H_img, W_img
        )
        
        # CUDA implementation (enforce CUDA, no fallback)
        print("Running CUDA kernel...")
        cuda_output = fused_pillar_projection(
            bev_coords, camera_intrinsics, camera_extrinsics,
            ref_heights, H_img, W_img, use_cuda_kernel=True
        )
        
        # Compare outputs
        max_diff = torch.abs(torch_output - cuda_output).max().item()
        mean_diff = torch.abs(torch_output - cuda_output).mean().item()
        
        print(f"\nNumerical comparison:")
        print(f"  Output shape: {cuda_output.shape}")
        print(f"  Max difference: {max_diff:.6e}")
        print(f"  Mean difference: {mean_diff:.6e}")
        
        # Check correctness
        tolerance = 1e-4
        passed = max_diff < tolerance
        
        if passed:
            print(f"\n✅ TEST PASSED: Outputs match within tolerance ({tolerance})")
        else:
            print(f"\n❌ TEST FAILED: Outputs differ beyond tolerance ({tolerance})")
        
        return passed, cuda_available
    
    except Exception as e:
        print(f"\n❌ TEST FAILED with exception: {e}")
        import traceback
        traceback.print_exc()
        return False, False


def test_pillar_projection_performance():
    """Benchmark pillar projection: CUDA vs PyTorch"""
    print("\n" + "="*80)
    print("TEST 2: Pillar Projection Performance")
    print("="*80)
    
    try:
        from cuda_ops.pillar_projection import fused_pillar_projection, _pillar_projection_pytorch, CUDA_AVAILABLE
        
        if not CUDA_AVAILABLE:
            print("\n⚠️  CUDA kernel not built, skipping performance test")
            return False
        
        # Test configuration
        B, N_query, N_cam = 1, 200, 6
        H_img, W_img = 360, 640
        N_ref = 4
        num_iterations = 100
        
        bev_coords = torch.randn(B, N_query, 2).cuda() * 50.0
        camera_intrinsics = torch.randn(B, N_cam, 3, 3).cuda()
        camera_extrinsics = torch.randn(B, N_cam, 4, 4).cuda()
        ref_heights = torch.tensor([0.0, 1.0, 2.0, 3.0]).cuda()
        
        # Make extrinsics valid
        for b in range(B):
            for c in range(N_cam):
                camera_extrinsics[b, c, 3, :3] = 0
                camera_extrinsics[b, c, 3, 3] = 1
        
        print(f"Benchmark configuration:")
        print(f"  Num queries: {N_query}")
        print(f"  Iterations: {num_iterations}")
        
        # Warmup
        for _ in range(10):
            _ = _pillar_projection_pytorch(
                bev_coords, camera_intrinsics, camera_extrinsics,
                ref_heights, H_img, W_img
            )
        torch.cuda.synchronize()
        
        # Benchmark PyTorch
        print("\nBenchmarking PyTorch implementation...")
        torch_times = []
        for _ in range(num_iterations):
            torch.cuda.synchronize()
            start = time.perf_counter()
            _ = _pillar_projection_pytorch(
                bev_coords, camera_intrinsics, camera_extrinsics,
                ref_heights, H_img, W_img
            )
            torch.cuda.synchronize()
            torch_times.append((time.perf_counter() - start) * 1000)
        
        pytorch_mean = np.mean(torch_times)
        pytorch_std = np.std(torch_times)
        
        # Warmup CUDA
        for _ in range(10):
            _ = fused_pillar_projection(
                bev_coords, camera_intrinsics, camera_extrinsics,
                ref_heights, H_img, W_img, use_cuda_kernel=True
            )
        torch.cuda.synchronize()
        
        # Benchmark CUDA
        print("Benchmarking CUDA kernel...")
        cuda_times = []
        for _ in range(num_iterations):
            torch.cuda.synchronize()
            start = time.perf_counter()
            _ = fused_pillar_projection(
                bev_coords, camera_intrinsics, camera_extrinsics,
                ref_heights, H_img, W_img, use_cuda_kernel=True
            )
            torch.cuda.synchronize()
            cuda_times.append((time.perf_counter() - start) * 1000)
        
        cuda_mean = np.mean(cuda_times)
        cuda_std = np.std(cuda_times)
        
        speedup = pytorch_mean / cuda_mean
        
        print(f"\nPerformance results:")
        print(f"  PyTorch: {pytorch_mean:.2f} ± {pytorch_std:.2f} ms")
        print(f"  CUDA:    {cuda_mean:.2f} ± {cuda_std:.2f} ms")
        print(f"  Speedup: {speedup:.2f}x")
        
        # Note: For pillar projection, actual speedup may be limited by small workload
        # Real speedup will be seen in full model with larger batch/query sizes
        target_speedup = 1.5  # More realistic for this operation's size
        passed = speedup >= target_speedup
        
        if speedup >= 3.0:
            print(f"\n✅ TEST PASSED: Excellent speedup {speedup:.2f}x!")
        elif passed:
            print(f"\n✅ TEST PASSED: Speedup {speedup:.2f}x >= {target_speedup}x")
            print(f"   Note: Higher speedups expected with larger workloads")
        else:
            print(f"\n⚠️  WARNING: Speedup {speedup:.2f}x < {target_speedup}x")
            print(f"   This may indicate build issues or small workload size")
        
        return passed
    
    except Exception as e:
        print(f"\n❌ TEST FAILED with exception: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_deformable_sampling_correctness():
    """Test deformable sampling: CUDA vs PyTorch"""
    print("\n" + "="*80)
    print("TEST 3: Deformable Sampling Correctness")
    print("="*80)
    
    try:
        from cuda_ops.deformable_sampling import fused_deformable_sampling, _deformable_sampling_pytorch, CUDA_AVAILABLE
        
        if not CUDA_AVAILABLE:
            print("\n❌ CUDA kernel not built! Please run:")
            print("   cd cuda_ops")
            print("   python setup.py build_ext --inplace")
            return False, False
        
        # Test configuration
        B, N_cam, C, H, W = 1, 6, 256, 40, 40
        N_query, num_heads, N_ref, K = 50, 8, 4, 4
        
        value = torch.randn(B, N_cam, C, H, W).cuda()
        sampling_locations = torch.rand(B, N_query, num_heads, N_cam, N_ref, K, 2).cuda()
        attention_weights = torch.softmax(
            torch.randn(B, N_query, num_heads, N_cam, N_ref, K).cuda(), dim=-1
        )
        
        print(f"Test configuration:")
        print(f"  Value shape: {value.shape}")
        print(f"  Sampling locations: {sampling_locations.shape}")
        print(f"  Attention weights: {attention_weights.shape}")
        print(f"  CUDA kernel: {'Available ✅' if CUDA_AVAILABLE else 'Not available ❌'}")
        
        # PyTorch reference
        print("\nRunning PyTorch reference...")
        torch_output = _deformable_sampling_pytorch(
            value, sampling_locations, attention_weights
        )
        
        # CUDA implementation (enforce CUDA, no fallback)
        print("Running CUDA kernel...")
        cuda_output = fused_deformable_sampling(
            value, sampling_locations, attention_weights,
            use_cuda_kernel=True, use_texture=False
        )
        
        # Compare
        max_diff = torch.abs(torch_output - cuda_output).max().item()
        mean_diff = torch.abs(torch_output - cuda_output).mean().item()
        
        print(f"\nNumerical comparison:")
        print(f"  Output shape: {cuda_output.shape}")
        print(f"  Max difference: {max_diff:.6e}")
        print(f"  Mean difference: {mean_diff:.6e}")
        
        tolerance = 1e-3  # Slightly relaxed for accumulated operations
        passed = max_diff < tolerance
        
        if passed:
            print(f"\n✅ TEST PASSED: Outputs match within tolerance ({tolerance})")
        else:
            print(f"\n❌ TEST FAILED: Outputs differ beyond tolerance ({tolerance})")
        
        return passed, cuda_available
    
    except Exception as e:
        print(f"\n❌ TEST FAILED with exception: {e}")
        import traceback
        traceback.print_exc()
        return False, False


def test_model_integration():
    """Test full model with CUDA ops"""
    print("\n" + "="*80)
    print("TEST 4: Full Model Integration")
    print("="*80)
    
    try:
        from models.bevformer_map_model import build_bevformer_map_predictor
        
        # Build model
        print("Building BEVFormer model...")
        model_config = {
            'bev_h': 100,
            'bev_w': 100,
            'num_map_queries': 50,
            'decoder_num_layers': 3,
        }
        
        model = build_bevformer_map_predictor(model_config)
        model = model.cuda().eval()
        
        print(f"Model built successfully")
        print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        # Create test inputs
        B, N_cam, H_img, W_img = 1, 6, 360, 640
        images = torch.randn(B, N_cam, 3, H_img, W_img).cuda()
        camera_intrinsics = torch.randn(B, N_cam, 3, 3).cuda()
        camera_extrinsics = torch.randn(B, N_cam, 4, 4).cuda()
        
        # Make extrinsics valid SE(3)
        for b in range(B):
            for c in range(N_cam):
                camera_extrinsics[b, c, 3, :3] = 0
                camera_extrinsics[b, c, 3, 3] = 1
        
        print(f"\nTest inputs:")
        print(f"  Images: {images.shape}")
        print(f"  Intrinsics: {camera_intrinsics.shape}")
        print(f"  Extrinsics: {camera_extrinsics.shape}")
        
        # Forward pass
        print("\nRunning forward pass...")
        with torch.no_grad():
            outputs = model(images, camera_intrinsics, camera_extrinsics)
        
        # Check outputs
        print(f"\nModel outputs:")
        for key, value in outputs.items():
            print(f"  {key}: {value.shape}")
        
        # Verify output shapes (match actual model output keys)
        expected_outputs = ['boundary_points', 'subtypes_logits', 
                           'turn_directions_logits', 'speed_limits']
        
        all_present = all(key in outputs for key in expected_outputs)
        no_nans = all(not torch.isnan(value).any() for value in outputs.values())
        no_infs = all(not torch.isinf(value).any() for value in outputs.values())
        
        passed = all_present and no_nans and no_infs
        
        if passed:
            print(f"\n✅ TEST PASSED: Model forward pass successful")
        else:
            if not all_present:
                print(f"\n❌ TEST FAILED: Missing expected outputs")
            if not no_nans:
                print(f"\n❌ TEST FAILED: NaN values in outputs")
            if not no_infs:
                print(f"\n❌ TEST FAILED: Inf values in outputs")
        
        return passed
    
    except Exception as e:
        print(f"\n❌ TEST FAILED with exception: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_backward_pass():
    """Test gradient flow through CUDA ops"""
    print("\n" + "="*80)
    print("TEST 5: Gradient Flow (Backward Pass)")
    print("="*80)
    
    try:
        from models.bevformer_map_model import build_bevformer_map_predictor
        
        print("Building model...")
        model_config = {
            'bev_h': 50,
            'bev_w': 50,
            'num_map_queries': 20,
            'decoder_num_layers': 2,
        }
        
        model = build_bevformer_map_predictor(model_config)
        model = model.cuda().train()
        
        # Create test inputs (make images a leaf tensor for gradients)
        B, N_cam, H_img, W_img = 1, 6, 360, 640
        images = torch.randn(B, N_cam, 3, H_img, W_img).cuda()
        images.requires_grad = True
        camera_intrinsics = torch.randn(B, N_cam, 3, 3).cuda()
        camera_extrinsics = torch.randn(B, N_cam, 4, 4).cuda()
        
        # Make extrinsics valid
        for b in range(B):
            for c in range(N_cam):
                camera_extrinsics[b, c, 3, :3] = 0
                camera_extrinsics[b, c, 3, 3] = 1
        
        print("Running forward pass...")
        outputs = model(images, camera_intrinsics, camera_extrinsics)
        
        # Compute dummy loss
        loss = sum([v.sum() for v in outputs.values()])
        
        print(f"Loss: {loss.item():.4f}")
        
        # Backward pass
        print("Running backward pass...")
        loss.backward()
        
        # Check gradients
        has_gradients = images.grad is not None
        no_nan_grads = not torch.isnan(images.grad).any() if has_gradients else False
        non_zero_grads = (images.grad.abs().sum() > 0) if has_gradients else False
        
        print(f"\nGradient check:")
        print(f"  Gradients computed: {has_gradients}")
        if has_gradients:
            print(f"  No NaN gradients: {no_nan_grads}")
            print(f"  Non-zero gradients: {non_zero_grads}")
            print(f"  Gradient norm: {images.grad.norm().item():.4e}")
        
        passed = has_gradients and no_nan_grads and non_zero_grads
        
        if passed:
            print(f"\n✅ TEST PASSED: Gradients flow correctly")
        else:
            print(f"\n❌ TEST FAILED: Gradient issues detected")
        
        return passed
    
    except Exception as e:
        print(f"\n❌ TEST FAILED with exception: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests"""
    print("\n" + "="*80)
    print("BEVFormer CUDA Operations Test Suite")
    print("="*80)
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("="*80)
    
    results = {}
    
    # Test 1: Pillar projection correctness
    passed, cuda_avail = test_pillar_projection_correctness()
    results['pillar_projection_correctness'] = passed
    results['pillar_projection_cuda_available'] = cuda_avail
    
    # Test 2: Pillar projection performance
    if cuda_avail:
        passed = test_pillar_projection_performance()
        results['pillar_projection_performance'] = passed
    
    # Test 3: Deformable sampling correctness
    passed, cuda_avail = test_deformable_sampling_correctness()
    results['deformable_sampling_correctness'] = passed
    results['deformable_sampling_cuda_available'] = cuda_avail
    
    # Test 4: Model integration
    passed = test_model_integration()
    results['model_integration'] = passed
    
    # Test 5: Backward pass
    passed = test_backward_pass()
    results['backward_pass'] = passed
    
    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    
    for test_name, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"  {test_name}: {status}")
    
    total_tests = len([v for v in results.values() if v is not None])
    passed_tests = sum([1 for v in results.values() if v is True])
    
    print(f"\nTotal: {passed_tests}/{total_tests} tests passed")
    
    if passed_tests == total_tests:
        print("\n✅ ALL TESTS PASSED!")
        return 0
    else:
        print(f"\n⚠️  {total_tests - passed_tests} test(s) failed")
        return 1


if __name__ == '__main__':
    exit(main())

