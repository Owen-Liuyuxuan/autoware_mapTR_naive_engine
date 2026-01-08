#!/usr/bin/env python3
"""
Detailed gradient analysis for deformable sampling CUDA kernel

Investigate why finite difference tests show larger errors
"""

import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path


def create_simple_test_case():
    """Create a minimal test case for gradient debugging"""
    device = 'cuda'
    torch.manual_seed(42)
    
    B, N_cam, C, H, W = 1, 2, 8, 4, 6
    N_q, num_heads, N_ref, K = 2, 2, 1, 1
    
    value = torch.randn(B, N_cam, C, H, W, device=device, dtype=torch.float32)
    
    # Use center sampling to avoid boundary issues
    locs = torch.ones(B, N_q, num_heads, N_cam, N_ref, K, 2, device=device) * 0.5
    locs += torch.randn_like(locs) * 0.1
    locs.clamp_(0.1, 0.9)  # Stay away from boundaries
    
    weights = F.softmax(torch.randn(B, N_q, num_heads, N_ref, K, device=device), dim=-1)
    mask = torch.ones(B, N_q, N_cam, N_ref, device=device, dtype=torch.bool)
    
    return value, locs, weights, mask


def reference_forward_simple(value, locs, weights, mask):
    """Simplified reference for single ref, single K"""
    B, N_cam, C, H, W = value.shape
    _, N_q, num_heads, _, N_ref, K, _ = locs.shape
    head_dim = C // num_heads
    
    value = value.reshape(B, N_cam, num_heads, head_dim, H, W)
    output = torch.zeros(B, N_q, C, device=value.device, dtype=value.dtype)
    
    for h in range(num_heads):
        for cam in range(N_cam):
            value_cam = value[:, cam, h]  # [B, head_dim, H, W]
            
            for r in range(N_ref):
                for k in range(K):
                    loc = locs[:, :, h, cam, r, k]  # [B, N_q, 2]
                    w = weights[:, :, h, r, k]  # [B, N_q]
                    m = mask[:, :, cam, r].float()  # [B, N_q]
                    
                    grid = 2.0 * loc - 1.0
                    grid = grid.unsqueeze(1)  # [B, 1, N_q, 2]
                    
                    sampled = F.grid_sample(
                        value_cam, grid,
                        mode='bilinear',
                        padding_mode='zeros',
                        align_corners=False
                    ).squeeze(2).transpose(1, 2)  # [B, N_q, head_dim]
                    
                    weighted = sampled * w.unsqueeze(-1) * m.unsqueeze(-1)
                    output[:, :, h*head_dim:(h+1)*head_dim] += weighted
    
    return output


def test_gradient_against_pytorch():
    """Compare CUDA gradient against PyTorch autograd gradient"""
    from cuda_ops.deformable_sampling import (
        fused_deformable_sampling, CUDA_AVAILABLE
    )
    
    if not CUDA_AVAILABLE:
        print("CUDA not available")
        return
    
    print("="*60)
    print("Gradient Comparison: CUDA vs PyTorch Autograd")
    print("="*60)
    
    value, locs, weights, mask = create_simple_test_case()
    
    # Clone for CUDA test
    value_cuda = value.clone().detach().requires_grad_(True)
    locs_cuda = locs.clone().detach().requires_grad_(True)
    weights_cuda = weights.clone().detach().requires_grad_(True)
    
    # Clone for PyTorch reference test
    value_ref = value.clone().detach().requires_grad_(True)
    locs_ref = locs.clone().detach().requires_grad_(True)
    weights_ref = weights.clone().detach().requires_grad_(True)
    
    # CUDA forward + backward
    out_cuda = fused_deformable_sampling(
        value_cuda, locs_cuda, weights_cuda, mask,
        use_cuda_kernel=True
    )
    loss_cuda = out_cuda.sum()
    loss_cuda.backward()
    
    # Reference forward + backward (using PyTorch autograd)
    out_ref = reference_forward_simple(value_ref, locs_ref, weights_ref, mask)
    loss_ref = out_ref.sum()
    loss_ref.backward()
    
    # Compare outputs
    out_diff = (out_cuda - out_ref).abs().max().item()
    print(f"\nForward output max diff: {out_diff:.2e}")
    
    # Compare gradients
    print("\nGradient comparison:")
    
    for name, (grad_cuda, grad_ref) in [
        ('value', (value_cuda.grad, value_ref.grad)),
        ('locations', (locs_cuda.grad, locs_ref.grad)),
        ('weights', (weights_cuda.grad, weights_ref.grad)),
    ]:
        max_diff = (grad_cuda - grad_ref).abs().max().item()
        mean_diff = (grad_cuda - grad_ref).abs().mean().item()
        
        # Relative error
        max_abs = max(grad_cuda.abs().max().item(), grad_ref.abs().max().item())
        rel_error = max_diff / (max_abs + 1e-8)
        
        print(f"\n  {name}:")
        print(f"    CUDA grad range:  [{grad_cuda.min():.4f}, {grad_cuda.max():.4f}]")
        print(f"    Ref grad range:   [{grad_ref.min():.4f}, {grad_ref.max():.4f}]")
        print(f"    Max diff:         {max_diff:.2e}")
        print(f"    Mean diff:        {mean_diff:.2e}")
        print(f"    Relative error:   {rel_error:.2%}")
        
        if rel_error < 0.01:
            print(f"    ✅ MATCHED (<1%)")
        elif rel_error < 0.05:
            print(f"    ⚠️  Small difference (<5%)")
        else:
            print(f"    ❌ Significant difference")


def test_finite_difference_with_varying_eps():
    """Test gradient with different epsilon values"""
    from cuda_ops.deformable_sampling import (
        fused_deformable_sampling, CUDA_AVAILABLE
    )
    
    if not CUDA_AVAILABLE:
        return
    
    print("\n" + "="*60)
    print("Finite Difference Analysis with Varying Epsilon")
    print("="*60)
    
    value, locs, weights, mask = create_simple_test_case()
    
    # Get autograd gradient
    value_t = value.clone().detach().requires_grad_(True)
    out = fused_deformable_sampling(value_t, locs, weights, mask, use_cuda_kernel=True)
    loss = out.sum()
    loss.backward()
    grad_auto = value_t.grad.flatten()
    
    # Test different epsilon values
    epsilons = [1e-2, 1e-3, 1e-4, 1e-5]
    
    print("\n  Testing value gradient with different eps:")
    
    # Pick a random element
    torch.manual_seed(42)
    idx = torch.randint(0, value.numel(), (1,)).item()
    
    print(f"\n  Index: {idx}")
    print(f"  Autograd gradient: {grad_auto[idx].item():.6f}")
    
    for eps in epsilons:
        v_flat = value.flatten()
        
        # f(x + eps)
        v_plus = v_flat.clone()
        v_plus[idx] += eps
        out_plus = fused_deformable_sampling(
            v_plus.reshape(value.shape), locs, weights, mask, use_cuda_kernel=True
        ).sum().item()
        
        # f(x - eps)
        v_minus = v_flat.clone()
        v_minus[idx] -= eps
        out_minus = fused_deformable_sampling(
            v_minus.reshape(value.shape), locs, weights, mask, use_cuda_kernel=True
        ).sum().item()
        
        grad_fd = (out_plus - out_minus) / (2 * eps)
        error = abs(grad_fd - grad_auto[idx].item())
        rel_error = error / (abs(grad_auto[idx].item()) + 1e-8)
        
        print(f"  eps={eps:.0e}: fd_grad={grad_fd:.6f}, error={error:.2e}, rel_err={rel_error:.2%}")


def test_sampling_location_gradient_detailed():
    """Detailed analysis of sampling location gradient"""
    from cuda_ops.deformable_sampling import (
        fused_deformable_sampling, CUDA_AVAILABLE
    )
    
    if not CUDA_AVAILABLE:
        return
    
    print("\n" + "="*60)
    print("Sampling Location Gradient Detailed Analysis")
    print("="*60)
    
    value, locs, weights, mask = create_simple_test_case()
    
    # Test CUDA gradient
    locs_cuda = locs.clone().detach().requires_grad_(True)
    out_cuda = fused_deformable_sampling(value, locs_cuda, weights, mask, use_cuda_kernel=True)
    loss = out_cuda.sum()
    loss.backward()
    grad_cuda = locs_cuda.grad
    
    # Test reference gradient
    locs_ref = locs.clone().detach().requires_grad_(True)
    out_ref = reference_forward_simple(value, locs_ref, weights, mask)
    loss_ref = out_ref.sum()
    loss_ref.backward()
    grad_ref = locs_ref.grad
    
    print(f"\n  Location values (sample): {locs[0,0,0,0,0,0].tolist()}")
    print(f"\n  CUDA grad sample: {grad_cuda[0,0,0,0,0,0].tolist()}")
    print(f"  Ref grad sample:  {grad_ref[0,0,0,0,0,0].tolist()}")
    
    # Compare element by element
    diff = (grad_cuda - grad_ref).abs()
    max_diff_idx = diff.flatten().argmax().item()
    
    print(f"\n  Max diff location: index {max_diff_idx}")
    print(f"  Max diff value: {diff.flatten()[max_diff_idx].item():.6f}")
    
    # Check if the gradients have the same sign
    sign_match = (grad_cuda.sign() == grad_ref.sign()).float().mean()
    print(f"  Sign agreement: {sign_match*100:.1f}%")
    
    # Correlation
    corr = torch.corrcoef(torch.stack([
        grad_cuda.flatten(), 
        grad_ref.flatten()
    ]))[0,1].item()
    print(f"  Correlation: {corr:.4f}")


def main():
    if not torch.cuda.is_available():
        print("CUDA not available!")
        return
    
    print("Testing CUDA kernel gradients vs PyTorch autograd...")
    
    test_gradient_against_pytorch()
    test_finite_difference_with_varying_eps()
    test_sampling_location_gradient_detailed()
    
    print("\n" + "="*60)
    print("Analysis Complete")
    print("="*60)


if __name__ == '__main__':
    main()

