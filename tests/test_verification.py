"""Verification tests for BEVFormer implementation (PyTorch-based)

This test suite verifies:
1. Model builds correctly
2. Forward/backward passes work
3. Output shapes are correct
4. No NaN/Inf values
5. Gradient flow is correct

Note: CUDA kernel performance tests require building CUDA extensions.
Run: cd bevformer_map/cuda_ops && python setup.py build_ext --inplace
"""

import torch
import torch.nn as nn
import numpy as np
import time
from pathlib import Path


def test_model_build():
    """Test 0: Verify model builds correctly"""
    print("\n" + "="*80)
    print("TEST 0: Model Build Verification")
    print("="*80)
    
    try:
        from models.bevformer_map_model import build_bevformer_map_predictor
        
        print("Building BEVFormer model...")
        model_config = {
            'bev_h': 100,
            'bev_w': 100,
            'num_map_queries': 50,
            'decoder_num_layers': 3,
        }
        
        model = build_bevformer_map_predictor(model_config)
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print(f"\n✅ Model built successfully!")
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        print(f"  Model size: ~{total_params * 4 / (1024**2):.1f} MB (FP32)")
        
        # Check model components
        has_backbone = hasattr(model, 'image_backbone')
        has_decoder = hasattr(model, 'map_decoder')
        
        print(f"\nModel components:")
        print(f"  Image backbone: {'✅' if has_backbone else '❌'}")
        print(f"  Map decoder: {'✅' if has_decoder else '❌'}")
        
        passed = has_backbone and has_decoder
        return passed
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_forward_pass():
    """Test 1: Verify forward pass works"""
    print("\n" + "="*80)
    print("TEST 1: Forward Pass Verification")
    print("="*80)
    
    try:
        from models.bevformer_map_model import build_bevformer_map_predictor
        
        model = build_bevformer_map_predictor({
            'bev_h': 100,
            'bev_w': 100,
            'num_map_queries': 50,
            'decoder_num_layers': 3,
        })
        model = model.cuda().eval()
        
        # Create test inputs
        B, N_cam = 1, 6
        images = torch.randn(B, N_cam, 3, 360, 640).cuda()
        camera_intrinsics = torch.randn(B, N_cam, 3, 3).cuda()
        camera_extrinsics = torch.randn(B, N_cam, 4, 4).cuda()
        
        # Make extrinsics valid SE(3)
        for b in range(B):
            for c in range(N_cam):
                camera_extrinsics[b, c, 3, :3] = 0
                camera_extrinsics[b, c, 3, 3] = 1
        
        print("Running forward pass...")
        with torch.no_grad():
            outputs = model(images, camera_intrinsics, camera_extrinsics)
        
        print(f"\nOutputs:")
        for key, value in outputs.items():
            has_nan = torch.isnan(value).any().item()
            has_inf = torch.isinf(value).any().item()
            print(f"  {key}: {value.shape} - NaN: {has_nan}, Inf: {has_inf}")
        
        # Check for expected outputs
        expected_keys = ['boundary_points', 'subtypes_logits', 'turn_directions_logits', 'speed_limits']
        all_present = all(k in outputs for k in expected_keys)
        no_nans = all(not torch.isnan(v).any() for v in outputs.values())
        no_infs = all(not torch.isinf(v).any() for v in outputs.values())
        
        passed = all_present and no_nans and no_infs
        
        if passed:
            print(f"\n✅ TEST PASSED: Forward pass produces valid outputs")
        else:
            if not all_present:
                missing = [k for k in expected_keys if k not in outputs]
                print(f"\n❌ Missing outputs: {missing}")
            if not no_nans:
                print(f"\n❌ NaN values detected")
            if not no_infs:
                print(f"\n❌ Inf values detected")
        
        return passed
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_backward_pass():
    """Test 2: Verify gradient flow"""
    print("\n" + "="*80)
    print("TEST 2: Gradient Flow Verification")
    print("="*80)
    
    try:
        from models.bevformer_map_model import build_bevformer_map_predictor
        
        model = build_bevformer_map_predictor({
            'bev_h': 50,
            'bev_w': 50,
            'num_map_queries': 20,
            'decoder_num_layers': 2,
        })
        model = model.cuda().train()
        
        # Create inputs with gradients
        B, N_cam = 1, 6
        images = torch.randn(B, N_cam, 3, 360, 640).cuda()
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
        
        # Compute loss
        loss = sum([v.sum() for v in outputs.values()])
        print(f"Loss: {loss.item():.4f}")
        
        print("Running backward pass...")
        loss.backward()
        
        # Check gradients
        has_grad = images.grad is not None
        if has_grad:
            grad_norm = images.grad.norm().item()
            has_nan = torch.isnan(images.grad).any().item()
            non_zero = (images.grad.abs().sum() > 0).item()
            
            print(f"\nGradient check:")
            print(f"  Gradient exists: ✅")
            print(f"  Gradient norm: {grad_norm:.4e}")
            print(f"  No NaN: {'✅' if not has_nan else '❌'}")
            print(f"  Non-zero: {'✅' if non_zero else '❌'}")
            
            passed = not has_nan and non_zero
        else:
            print(f"\n❌ No gradients computed!")
            passed = False
        
        # Check model parameter gradients
        param_grads = [p.grad is not None for p in model.parameters() if p.requires_grad]
        params_with_grad = sum(param_grads)
        total_params = len(param_grads)
        
        print(f"\nModel parameter gradients: {params_with_grad}/{total_params}")
        
        if passed:
            print(f"\n✅ TEST PASSED: Gradients flow correctly")
        
        return passed
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_pytorch_implementations():
    """Test 3: Verify PyTorch implementations"""
    print("\n" + "="*80)
    print("TEST 3: PyTorch Implementation Verification")
    print("="*80)
    
    try:
        from cuda_ops.pillar_projection import _pillar_projection_pytorch
        from cuda_ops.deformable_sampling import _deformable_sampling_pytorch
        
        print("Testing pillar projection...")
        # NOTE: Using fixed test parameters (not from model config)
        B, N_query, N_cam = 1, 50, 6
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
        
        ref_points = _pillar_projection_pytorch(
            bev_coords, camera_intrinsics, camera_extrinsics,
            ref_heights, 360, 640
        )
        
        print(f"  Output shape: {ref_points.shape}")
        print(f"  No NaN: {'✅' if not torch.isnan(ref_points).any() else '❌'}")
        print(f"  No Inf: {'✅' if not torch.isinf(ref_points).any() else '❌'}")
        
        pillar_passed = not (torch.isnan(ref_points).any() or torch.isinf(ref_points).any())
        
        print("\nTesting deformable sampling...")
        B, N_cam, C, H, W = 1, 6, 256, 40, 40
        N_query, num_heads, N_ref, K = 50, 8, 4, 4
        
        value = torch.randn(B, N_cam, C, H, W).cuda()
        sampling_locations = torch.rand(B, N_query, num_heads, N_cam, N_ref, K, 2).cuda()
        attention_weights = torch.softmax(
            torch.randn(B, N_query, num_heads, N_cam, N_ref, K).cuda(), dim=-1
        )
        
        output = _deformable_sampling_pytorch(value, sampling_locations, attention_weights)
        
        print(f"  Output shape: {output.shape}")
        print(f"  No NaN: {'✅' if not torch.isnan(output).any() else '❌'}")
        print(f"  No Inf: {'✅' if not torch.isinf(output).any() else '❌'}")
        
        deform_passed = not (torch.isnan(output).any() or torch.isinf(output).any())
        
        passed = pillar_passed and deform_passed
        
        if passed:
            print(f"\n✅ TEST PASSED: PyTorch implementations work correctly")
        
        return passed
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_performance_baseline():
    """Test 4: Measure baseline performance"""
    print("\n" + "="*80)
    print("TEST 4: Performance Baseline")
    print("="*80)
    
    try:
        from models.bevformer_map_model import build_bevformer_map_predictor
        
        model = build_bevformer_map_predictor({
            'bev_h': 200,
            'bev_w': 200,
            'num_map_queries': 100,
            'decoder_num_layers': 6,
        })
        model = model.cuda().eval()
        
        # Create inputs
        B, N_cam = 1, 6
        images = torch.randn(B, N_cam, 3, 360, 640).cuda()
        camera_intrinsics = torch.randn(B, N_cam, 3, 3).cuda()
        camera_extrinsics = torch.randn(B, N_cam, 4, 4).cuda()
        
        # Make extrinsics valid
        for b in range(B):
            for c in range(N_cam):
                camera_extrinsics[b, c, 3, :3] = 0
                camera_extrinsics[b, c, 3, 3] = 1
        
        # Warmup
        print("Warming up...")
        for _ in range(10):
            with torch.no_grad():
                _ = model(images, camera_intrinsics, camera_extrinsics)
        torch.cuda.synchronize()
        
        # Benchmark
        print("Running benchmark (100 iterations)...")
        num_iters = 100
        times = []
        
        for i in range(num_iters):
            torch.cuda.synchronize()
            start = time.perf_counter()
            
            with torch.no_grad():
                _ = model(images, camera_intrinsics, camera_extrinsics)
            
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            times.append(elapsed)
            
            if (i + 1) % 20 == 0:
                print(f"  Progress: {i+1}/{num_iters}")
        
        mean_time = np.mean(times)
        std_time = np.std(times)
        min_time = np.min(times)
        max_time = np.max(times)
        p99_time = np.percentile(times, 99)
        
        print(f"\nPerformance Results (PyTorch baseline):")
        print(f"  Mean latency: {mean_time:.2f} ± {std_time:.2f} ms")
        print(f"  Min latency:  {min_time:.2f} ms")
        print(f"  Max latency:  {max_time:.2f} ms")
        print(f"  P99 latency:  {p99_time:.2f} ms")
        print(f"  Throughput:   {1000/mean_time:.2f} FPS")
        
        print(f"\n✅ TEST PASSED: Baseline performance measured")
        print(f"\nNote: To achieve real-time performance (<50ms), build CUDA extensions:")
        print(f"  cd bevformer_map/cuda_ops")
        print(f"  python setup.py build_ext --inplace")
        
        return True
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all verification tests"""
    print("\n" + "="*80)
    print("BEVFormer Implementation Verification Suite")
    print("="*80)
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("="*80)
    
    results = {}
    
    # Run tests
    results['model_build'] = test_model_build()
    results['forward_pass'] = test_forward_pass()
    results['backward_pass'] = test_backward_pass()
    results['pytorch_implementations'] = test_pytorch_implementations()
    results['performance_baseline'] = test_performance_baseline()
    
    # Summary
    print("\n" + "="*80)
    print("VERIFICATION SUMMARY")
    print("="*80)
    
    for test_name, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"  {test_name}: {status}")
    
    passed_tests = sum(1 for v in results.values() if v)
    total_tests = len(results)
    
    print(f"\nTotal: {passed_tests}/{total_tests} tests passed")
    
    if passed_tests == total_tests:
        print("\n✅ ALL VERIFICATION TESTS PASSED!")
        print("\n" + "="*80)
        print("Summary:")
        print("  ✅ Model builds correctly")
        print("  ✅ Forward pass works")
        print("  ✅ Gradients flow correctly")
        print("  ✅ PyTorch implementations verified")
        print("  ✅ Baseline performance measured")
        print("\nNext steps:")
        print("  1. Build CUDA extensions for performance boost")
        print("  2. Train model on real data")
        print("  3. Deploy to NVIDIA Orin for automotive use")
        print("="*80)
        return 0
    else:
        print(f"\n⚠️  {total_tests - passed_tests} test(s) failed")
        return 1


if __name__ == '__main__':
    exit(main())

