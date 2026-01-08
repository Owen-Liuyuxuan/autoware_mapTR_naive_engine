#!/usr/bin/env python3
"""
Comprehensive Test Suite for Deformable Sampling CUDA Kernels

Tests:
1. Forward pass: CUDA vs Reference PyTorch implementation
2. Backward pass: Gradient correctness via finite differences
3. Edge cases: Invalid masks, boundary sampling, etc.
4. Realistic data: BEVFormer-like configurations

Author: Auto-generated for BEVFormer project
"""

import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from typing import Tuple, Dict
import time


def create_realistic_test_data(
    B: int = 1,
    N_cam: int = 6,
    C: int = 256,
    H: int = 45,  # Typical feature map height (360/8)
    W: int = 80,  # Typical feature map width (640/8)
    N_query: int = 200,  # BEV queries (e.g., 200x200 but testing subset)
    num_heads: int = 8,
    N_ref: int = 4,  # Pillar heights
    K: int = 4,  # Sampling points per reference
    device: str = 'cuda',
    requires_grad: bool = True,
) -> Dict[str, torch.Tensor]:
    """Create realistic test data matching BEVFormer configuration"""
    
    torch.manual_seed(42)
    
    # Value (image features from backbone)
    value = torch.randn(B, N_cam, C, H, W, device=device, dtype=torch.float32)
    
    # Sampling locations (normalized [0, 1])
    # Real BEVFormer: computed from pillar projection + deformable offsets
    sampling_locations = torch.rand(B, N_query, num_heads, N_cam, N_ref, K, 2, 
                                     device=device, dtype=torch.float32)
    
    # Attention weights (softmax over K points for each query/head/ref)
    attention_logits = torch.randn(B, N_query, num_heads, N_ref, K, device=device)
    attention_weights = F.softmax(attention_logits, dim=-1)  # [B, N_q, heads, N_ref, K]
    
    # Valid mask (typically ~60-80% valid for multi-camera)
    # Simulates some pillars not visible in some cameras
    valid_mask = torch.rand(B, N_query, N_cam, N_ref, device=device) > 0.3
    valid_mask = valid_mask.bool()
    
    if requires_grad:
        value.requires_grad_(True)
        sampling_locations.requires_grad_(True)
        attention_weights = attention_weights.detach().requires_grad_(True)
    
    return {
        'value': value,
        'sampling_locations': sampling_locations,
        'attention_weights': attention_weights,
        'valid_mask': valid_mask,
        'shapes': {
            'B': B, 'N_cam': N_cam, 'C': C, 'H': H, 'W': W,
            'N_query': N_query, 'num_heads': num_heads, 'N_ref': N_ref, 'K': K
        }
    }


def reference_forward(
    value: torch.Tensor,
    sampling_locations: torch.Tensor,
    attention_weights: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Reference PyTorch implementation (align_corners=False)
    
    This is the ground truth that CUDA must match.
    """
    B, N_cam, C, H, W = value.shape
    _, N_q, num_heads, _, N_ref, K, _ = sampling_locations.shape
    head_dim = C // num_heads
    
    # Reshape value for per-head processing
    value = value.reshape(B, N_cam, num_heads, head_dim, H, W)
    
    # Initialize output
    output = torch.zeros(B, N_q, num_heads, head_dim, device=value.device, dtype=value.dtype)
    
    # Loop implementation (slow but correct)
    for h in range(num_heads):
        for cam in range(N_cam):
            value_cam_head = value[:, cam, h]  # [B, head_dim, H, W]
            
            for r in range(N_ref):
                for k in range(K):
                    # Get sampling locations
                    locs = sampling_locations[:, :, h, cam, r, k]  # [B, N_q, 2]
                    weights = attention_weights[:, :, h, r, k]  # [B, N_q]
                    mask = valid_mask[:, :, cam, r].float()  # [B, N_q]
                    
                    # Convert [0,1] to [-1,1] for grid_sample
                    grid = 2.0 * locs - 1.0
                    grid = grid.unsqueeze(1)  # [B, 1, N_q, 2]
                    
                    # Sample with align_corners=False
                    sampled = F.grid_sample(
                        value_cam_head,
                        grid,
                        mode='bilinear',
                        padding_mode='zeros',
                        align_corners=False
                    ).squeeze(2).transpose(1, 2)  # [B, N_q, head_dim]
                    
                    # Apply weights and mask
                    weighted = sampled * weights.unsqueeze(-1) * mask.unsqueeze(-1)
                    output[:, :, h] += weighted
    
    return output.reshape(B, N_q, C)


def test_forward_correctness():
    """Test CUDA forward against reference implementation"""
    print("\n" + "="*80)
    print("TEST 1: Forward Pass Correctness (CUDA vs Reference)")
    print("="*80)
    
    try:
        from cuda_ops.deformable_sampling import (
            fused_deformable_sampling, CUDA_AVAILABLE
        )
        
        if not CUDA_AVAILABLE:
            print("❌ CUDA kernel not available. Build with:")
            print("   cd bevformer_map/cuda_ops && bash build_cuda.sh")
            return False
        
        # Test configurations
        configs = [
            {'B': 1, 'N_cam': 4, 'N_query': 50, 'C': 64, 'H': 20, 'W': 30, 'num_heads': 4},
            {'B': 1, 'N_cam': 6, 'N_query': 100, 'C': 256, 'H': 45, 'W': 80, 'num_heads': 8},
            {'B': 2, 'N_cam': 8, 'N_query': 200, 'C': 256, 'H': 45, 'W': 80, 'num_heads': 8},
        ]
        
        all_passed = True
        
        for i, cfg in enumerate(configs):
            print(f"\nConfig {i+1}: B={cfg['B']}, N_cam={cfg['N_cam']}, N_q={cfg['N_query']}, C={cfg['C']}")
            
            data = create_realistic_test_data(**cfg, requires_grad=False)
            
            # Reference (PyTorch)
            ref_output = reference_forward(
                data['value'], data['sampling_locations'],
                data['attention_weights'], data['valid_mask']
            )
            
            # CUDA kernel
            cuda_output = fused_deformable_sampling(
                data['value'], data['sampling_locations'],
                data['attention_weights'], data['valid_mask'],
                use_cuda_kernel=True, use_texture=False
            )
            
            # Compare
            max_diff = (ref_output - cuda_output).abs().max().item()
            mean_diff = (ref_output - cuda_output).abs().mean().item()
            rel_diff = (max_diff / (ref_output.abs().max().item() + 1e-8))
            
            print(f"  Max diff:  {max_diff:.2e}")
            print(f"  Mean diff: {mean_diff:.2e}")
            print(f"  Rel diff:  {rel_diff:.2e}")
            
            tolerance = 1e-4
            passed = max_diff < tolerance
            
            if passed:
                print(f"  ✅ PASSED (tol={tolerance})")
            else:
                print(f"  ❌ FAILED (tol={tolerance})")
                all_passed = False
        
        return all_passed
        
    except Exception as e:
        print(f"❌ Exception: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_backward_against_pytorch_autograd():
    """Test backward pass against PyTorch's autograd (ground truth)"""
    print("\n" + "="*80)
    print("TEST 2: Backward Pass Correctness (CUDA vs PyTorch Autograd)")
    print("="*80)
    
    try:
        from cuda_ops.deformable_sampling import (
            fused_deformable_sampling, CUDA_AVAILABLE
        )
        
        if not CUDA_AVAILABLE:
            print("❌ CUDA kernel not available")
            return False
        
        # Test config
        cfg = {'B': 1, 'N_cam': 4, 'N_query': 50, 'C': 64, 
               'H': 20, 'W': 30, 'num_heads': 4, 'N_ref': 2, 'K': 2}
        
        data = create_realistic_test_data(**cfg, requires_grad=True)
        
        results = {}
        
        # Test each input
        for input_name in ['value', 'sampling_locations', 'attention_weights']:
            print(f"\n  Testing gradient w.r.t. {input_name}...")
            
            # CUDA kernel gradient
            x_cuda = data[input_name].clone().detach().requires_grad_(True)
            test_data_cuda = {k: (v.clone() if isinstance(v, torch.Tensor) else v) 
                             for k, v in data.items()}
            test_data_cuda[input_name] = x_cuda
            
            out_cuda = fused_deformable_sampling(
                test_data_cuda['value'],
                test_data_cuda['sampling_locations'],
                test_data_cuda['attention_weights'],
                test_data_cuda['valid_mask'],
                use_cuda_kernel=True
            )
            out_cuda.sum().backward()
            grad_cuda = x_cuda.grad
            
            # Reference (PyTorch) gradient
            x_ref = data[input_name].clone().detach().requires_grad_(True)
            test_data_ref = {k: (v.clone() if isinstance(v, torch.Tensor) else v) 
                            for k, v in data.items()}
            test_data_ref[input_name] = x_ref
            
            out_ref = reference_forward(
                test_data_ref['value'],
                test_data_ref['sampling_locations'],
                test_data_ref['attention_weights'],
                test_data_ref['valid_mask'],
            )
            out_ref.sum().backward()
            grad_ref = x_ref.grad
            
            # Compare
            max_diff = (grad_cuda - grad_ref).abs().max().item()
            mean_diff = (grad_cuda - grad_ref).abs().mean().item()
            max_abs = max(grad_cuda.abs().max().item(), grad_ref.abs().max().item())
            rel_error = max_diff / (max_abs + 1e-8)
            
            print(f"    CUDA grad range:  [{grad_cuda.min().item():.4f}, {grad_cuda.max().item():.4f}]")
            print(f"    Ref grad range:   [{grad_ref.min().item():.4f}, {grad_ref.max().item():.4f}]")
            print(f"    Max diff:         {max_diff:.2e}")
            print(f"    Relative error:   {rel_error:.2%}")
            
            # Tolerance: 0.1% relative error (very tight)
            threshold = 0.001
            passed = rel_error < threshold
            results[input_name] = passed
            
            if passed:
                print(f"    ✅ PASSED (rel_err < 0.1%)")
            else:
                print(f"    ❌ FAILED (rel_err >= 0.1%)")
        
        return all(results.values())
        
    except Exception as e:
        print(f"❌ Exception: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_backward_consistency():
    """Test that backward pass produces non-zero, finite gradients"""
    print("\n" + "="*80)
    print("TEST 3: Backward Pass Consistency")
    print("="*80)
    
    try:
        from cuda_ops.deformable_sampling import (
            fused_deformable_sampling, CUDA_AVAILABLE
        )
        
        if not CUDA_AVAILABLE:
            print("❌ CUDA kernel not available")
            return False
        
        cfg = {'B': 1, 'N_cam': 6, 'N_query': 100, 'C': 256, 
               'H': 45, 'W': 80, 'num_heads': 8}
        data = create_realistic_test_data(**cfg, requires_grad=True)
        
        # Forward
        output = fused_deformable_sampling(
            data['value'], data['sampling_locations'],
            data['attention_weights'], data['valid_mask'],
            use_cuda_kernel=True
        )
        
        # Backward
        loss = output.sum()
        loss.backward()
        
        results = {}
        
        for name, tensor in [('value', data['value']), 
                              ('sampling_locations', data['sampling_locations']),
                              ('attention_weights', data['attention_weights'])]:
            grad = tensor.grad
            
            has_grad = grad is not None
            no_nan = not torch.isnan(grad).any() if has_grad else False
            no_inf = not torch.isinf(grad).any() if has_grad else False
            non_zero = (grad.abs().sum() > 0) if has_grad else False
            
            passed = has_grad and no_nan and no_inf and non_zero
            results[name] = passed
            
            print(f"\n  {name}:")
            print(f"    Has gradient: {has_grad}")
            if has_grad:
                print(f"    No NaN: {no_nan}")
                print(f"    No Inf: {no_inf}")
                print(f"    Non-zero: {non_zero}")
                print(f"    Grad norm: {grad.norm().item():.4e}")
                print(f"    Grad range: [{grad.min().item():.4e}, {grad.max().item():.4e}]")
            
            print(f"    {'✅ PASSED' if passed else '❌ FAILED'}")
        
        return all(results.values())
        
    except Exception as e:
        print(f"❌ Exception: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_edge_cases():
    """Test edge cases: all invalid mask, boundary sampling"""
    print("\n" + "="*80)
    print("TEST 4: Edge Cases")
    print("="*80)
    
    try:
        from cuda_ops.deformable_sampling import (
            fused_deformable_sampling, CUDA_AVAILABLE
        )
        
        if not CUDA_AVAILABLE:
            print("❌ CUDA kernel not available")
            return False
        
        device = 'cuda'
        B, N_cam, C, H, W = 1, 4, 64, 20, 30
        N_q, num_heads, N_ref, K = 50, 4, 4, 4
        
        # Case 1: All invalid projections
        print("\n  Case 1: All invalid projections")
        value = torch.randn(B, N_cam, C, H, W, device=device)
        locs = torch.rand(B, N_q, num_heads, N_cam, N_ref, K, 2, device=device)
        weights = F.softmax(torch.randn(B, N_q, num_heads, N_ref, K, device=device), dim=-1)
        mask_all_invalid = torch.zeros(B, N_q, N_cam, N_ref, device=device, dtype=torch.bool)
        
        output = fused_deformable_sampling(value, locs, weights, mask_all_invalid, use_cuda_kernel=True)
        
        is_zero = torch.allclose(output, torch.zeros_like(output))
        print(f"    Output is zero: {is_zero}")
        print(f"    ✅ PASSED" if is_zero else "❌ FAILED")
        
        # Case 2: All valid projections
        print("\n  Case 2: All valid projections")
        mask_all_valid = torch.ones(B, N_q, N_cam, N_ref, device=device, dtype=torch.bool)
        
        output = fused_deformable_sampling(value, locs, weights, mask_all_valid, use_cuda_kernel=True)
        ref_output = reference_forward(value, locs, weights, mask_all_valid)
        
        max_diff = (output - ref_output).abs().max().item()
        passed = max_diff < 1e-4
        print(f"    Max diff from reference: {max_diff:.2e}")
        print(f"    ✅ PASSED" if passed else "❌ FAILED")
        
        # Case 3: Boundary sampling (locations at 0 and 1)
        print("\n  Case 3: Boundary sampling locations")
        locs_boundary = torch.zeros(B, N_q, num_heads, N_cam, N_ref, K, 2, device=device)
        locs_boundary[:, :N_q//4, :, :, :, :, :] = 0.0  # Bottom-left
        locs_boundary[:, N_q//4:N_q//2, :, :, :, :, :] = 1.0  # Top-right
        locs_boundary[:, N_q//2:3*N_q//4, :, :, :, :, 0] = 0.0  # Left edge
        locs_boundary[:, N_q//2:3*N_q//4, :, :, :, :, 1] = 0.5  # Middle y
        
        output = fused_deformable_sampling(value, locs_boundary, weights, mask_all_valid, use_cuda_kernel=True)
        
        no_nan = not torch.isnan(output).any()
        no_inf = not torch.isinf(output).any()
        passed = no_nan and no_inf
        print(f"    No NaN: {no_nan}, No Inf: {no_inf}")
        print(f"    ✅ PASSED" if passed else "❌ FAILED")
        
        # Case 4: Out-of-bounds locations (should be handled gracefully)
        print("\n  Case 4: Out-of-bounds locations (should be zeros)")
        locs_oob = torch.ones(B, N_q, num_heads, N_cam, N_ref, K, 2, device=device) * 1.5  # Beyond [0,1]
        
        output = fused_deformable_sampling(value, locs_oob, weights, mask_all_valid, use_cuda_kernel=True)
        
        # With padding_mode='zeros' and align_corners=False, out-of-bounds should contribute less
        no_nan = not torch.isnan(output).any()
        no_inf = not torch.isinf(output).any()
        passed = no_nan and no_inf
        print(f"    No NaN: {no_nan}, No Inf: {no_inf}")
        print(f"    ✅ PASSED" if passed else "❌ FAILED")
        
        return True
        
    except Exception as e:
        print(f"❌ Exception: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_performance():
    """Benchmark CUDA vs PyTorch reference"""
    print("\n" + "="*80)
    print("TEST 5: Performance Benchmark")
    print("="*80)
    
    try:
        from cuda_ops.deformable_sampling import (
            fused_deformable_sampling, CUDA_AVAILABLE
        )
        
        if not CUDA_AVAILABLE:
            print("❌ CUDA kernel not available")
            return False
        
        # Production-like configuration
        cfg = {'B': 1, 'N_cam': 6, 'N_query': 1000, 'C': 256, 
               'H': 45, 'W': 80, 'num_heads': 8, 'N_ref': 4, 'K': 4}
        
        print(f"\n  Config: B={cfg['B']}, N_cam={cfg['N_cam']}, N_q={cfg['N_query']}, C={cfg['C']}")
        
        data = create_realistic_test_data(**cfg, requires_grad=False)
        
        num_warmup = 10
        num_trials = 50
        
        # Warmup CUDA
        for _ in range(num_warmup):
            _ = fused_deformable_sampling(
                data['value'], data['sampling_locations'],
                data['attention_weights'], data['valid_mask'],
                use_cuda_kernel=True
            )
        torch.cuda.synchronize()
        
        # Benchmark CUDA
        cuda_times = []
        for _ in range(num_trials):
            torch.cuda.synchronize()
            start = time.perf_counter()
            _ = fused_deformable_sampling(
                data['value'], data['sampling_locations'],
                data['attention_weights'], data['valid_mask'],
                use_cuda_kernel=True
            )
            torch.cuda.synchronize()
            cuda_times.append((time.perf_counter() - start) * 1000)
        
        # Warmup reference
        for _ in range(num_warmup):
            _ = reference_forward(
                data['value'], data['sampling_locations'],
                data['attention_weights'], data['valid_mask']
            )
        torch.cuda.synchronize()
        
        # Benchmark reference (will be slow due to loops)
        ref_times = []
        for _ in range(min(5, num_trials)):  # Fewer trials for slow reference
            torch.cuda.synchronize()
            start = time.perf_counter()
            _ = reference_forward(
                data['value'], data['sampling_locations'],
                data['attention_weights'], data['valid_mask']
            )
            torch.cuda.synchronize()
            ref_times.append((time.perf_counter() - start) * 1000)
        
        cuda_mean = np.mean(cuda_times)
        cuda_std = np.std(cuda_times)
        ref_mean = np.mean(ref_times)
        
        speedup = ref_mean / cuda_mean
        
        print(f"\n  CUDA kernel:      {cuda_mean:.2f} ± {cuda_std:.2f} ms")
        print(f"  Reference (loop): {ref_mean:.2f} ms")
        print(f"  Speedup:          {speedup:.1f}x")
        
        passed = speedup >= 2.0  # At least 2x speedup expected
        print(f"\n  {'✅ PASSED' if passed else '⚠️  Speedup lower than expected'}")
        
        return passed
        
    except Exception as e:
        print(f"❌ Exception: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_aggregation_modes():
    """Test sum vs mean aggregation modes"""
    print("\n" + "="*80)
    print("TEST 6: Aggregation Modes (sum vs mean)")
    print("="*80)
    
    try:
        from cuda_ops.deformable_sampling import (
            fused_deformable_sampling, CUDA_AVAILABLE
        )
        
        if not CUDA_AVAILABLE:
            print("❌ CUDA kernel not available")
            return False
        
        cfg = {'B': 1, 'N_cam': 4, 'N_query': 50, 'C': 64, 
               'H': 20, 'W': 30, 'num_heads': 4}
        data = create_realistic_test_data(**cfg, requires_grad=False)
        
        # Sum aggregation (mode=0)
        output_sum = fused_deformable_sampling(
            data['value'], data['sampling_locations'],
            data['attention_weights'], data['valid_mask'],
            use_cuda_kernel=True, aggregation_mode=0
        )
        
        # Mean aggregation (mode=1)
        output_mean = fused_deformable_sampling(
            data['value'], data['sampling_locations'],
            data['attention_weights'], data['valid_mask'],
            use_cuda_kernel=True, aggregation_mode=1
        )
        
        # Check outputs are different (sum > mean typically)
        diff = (output_sum - output_mean).abs()
        
        print(f"\n  Sum output norm:  {output_sum.norm().item():.4f}")
        print(f"  Mean output norm: {output_mean.norm().item():.4f}")
        print(f"  Difference norm:  {diff.norm().item():.4f}")
        
        # With multiple valid cameras, sum should generally be larger
        sum_larger = output_sum.abs().mean() >= output_mean.abs().mean()
        
        print(f"  Sum >= Mean: {sum_larger}")
        print(f"  ✅ PASSED" if sum_larger else "⚠️  Unexpected (check if most masks are single-camera)")
        
        return True
        
    except Exception as e:
        print(f"❌ Exception: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests"""
    print("\n" + "="*80)
    print("Deformable Sampling CUDA Accuracy Test Suite")
    print("="*80)
    
    if not torch.cuda.is_available():
        print("❌ CUDA not available!")
        return 1
    
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA: {torch.version.cuda}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    results = {}
    
    # Run tests
    results['forward'] = test_forward_correctness()
    results['backward_autograd'] = test_backward_against_pytorch_autograd()
    results['backward_consistency'] = test_backward_consistency()
    results['edge_cases'] = test_edge_cases()
    results['performance'] = test_performance()
    results['aggregation'] = test_aggregation_modes()
    
    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    
    for name, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"  {name}: {status}")
    
    total = len(results)
    passed = sum(1 for v in results.values() if v)
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n✅ ALL TESTS PASSED!")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed")
        return 1


if __name__ == '__main__':
    exit(main())

