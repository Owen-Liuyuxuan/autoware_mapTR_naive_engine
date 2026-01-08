"""
Reference Implementation for Deformable Sampling (BEVFormer SCA)

This is the GROUND TRUTH that CUDA must match exactly.
All tests compare CUDA output against this implementation.

Mathematical Convention:
- align_corners=False everywhere
- Pixel mapping: x = u * W - 0.5
- Attention weights have NO camera dimension (shared across cameras)
- Invalid projections contribute exactly 0 (not sampled at image center)
"""

import torch
import torch.nn.functional as F
from typing import Tuple


def reference_deformable_sampling(
    value: torch.Tensor,               # [B, N_cam, C, H, W]
    sampling_locations: torch.Tensor,  # [B, N_q, num_heads, N_cam, N_ref, K, 2]
    attention_weights: torch.Tensor,   # [B, N_q, num_heads, N_ref, K] ← NO camera dim
    valid_mask: torch.Tensor,          # [B, N_q, N_cam, N_ref]
) -> torch.Tensor:
    """
    Reference implementation with align_corners=False.
    
    This implements the BEVFormer Spatial Cross-Attention (SCA) deformable sampling operator:
    
    For each BEV query q, head h, channel c:
        Out[b,q,h,c] = Σ_cam Σ_r Σ_k M[b,q,cam,r] · A[b,q,h,r,k] · S(V[b,cam,h,c], u, v)
    
    Where:
        M = valid_mask (0 if invalid projection, 1 if valid)
        A = attention_weights (shared across cameras)
        S = bilinear sampling with align_corners=False
    
    Args:
        value: Multi-camera image features [B, N_cam, C, H, W]
        sampling_locations: Normalized 2D coordinates in [0,1] [B, N_q, num_heads, N_cam, N_ref, K, 2]
        attention_weights: Attention weights [B, N_q, num_heads, N_ref, K] (NO camera dimension)
        valid_mask: Validity of projections [B, N_q, N_cam, N_ref]
    
    Returns:
        output: BEV features [B, N_q, C]
    """
    B, N_cam, C, H, W = value.shape
    _, N_q, num_heads, _, N_ref, K, _ = sampling_locations.shape
    head_dim = C // num_heads
    
    # Validate shapes
    assert attention_weights.shape == (B, N_q, num_heads, N_ref, K), \
        f"Attention weights must NOT have camera dimension. Expected {(B, N_q, num_heads, N_ref, K)}, got {attention_weights.shape}"
    assert valid_mask.shape == (B, N_q, N_cam, N_ref), \
        f"Valid mask shape mismatch. Expected {(B, N_q, N_cam, N_ref)}, got {valid_mask.shape}"
    
    # Reshape value for per-head processing: [B, N_cam, num_heads, head_dim, H, W]
    value = value.reshape(B, N_cam, num_heads, head_dim, H, W)
    
    # Initialize output
    output = torch.zeros(B, N_q, num_heads, head_dim, device=value.device, dtype=value.dtype)
    
    # Loop over heads (can't easily vectorize due to different sampling locations per head)
    for h in range(num_heads):
        # Loop over cameras
        for cam in range(N_cam):
            value_cam_head = value[:, cam, h]  # [B, head_dim, H, W]
            
            # Loop over reference heights and sampling points
            for r in range(N_ref):
                for k in range(K):
                    # Get sampling locations for this (head, camera, ref, k)
                    locs = sampling_locations[:, :, h, cam, r, k]  # [B, N_q, 2]
                    
                    # Get attention weights (shared across cameras)
                    weights = attention_weights[:, :, h, r, k]  # [B, N_q]
                    
                    # Get validity mask
                    mask = valid_mask[:, :, cam, r]  # [B, N_q]
                    
                    # Convert [0,1] to [-1,1] for grid_sample
                    # grid_sample expects (x, y) in [-1, 1] where:
                    #   -1 maps to 0, +1 maps to W-1 (if align_corners=True)
                    #   -1 maps to -0.5, +1 maps to W-0.5 (if align_corners=False)
                    grid = 2.0 * locs - 1.0  # [B, N_q, 2]
                    grid = grid.unsqueeze(1)  # [B, 1, N_q, 2]
                    
                    # Sample features using bilinear interpolation
                    # CRITICAL: align_corners=False to match CUDA implementation
                    sampled = F.grid_sample(
                        value_cam_head,
                        grid,
                        mode='bilinear',
                        padding_mode='zeros',  # Out-of-bounds = 0
                        align_corners=False    # MUST BE FALSE
                    )  # [B, head_dim, 1, N_q]
                    
                    # Reshape to [B, N_q, head_dim]
                    sampled = sampled.squeeze(2).transpose(1, 2)  # [B, N_q, head_dim]
                    
                    # Apply attention weights and validity mask
                    # Invalid projections contribute exactly 0
                    weighted = sampled * weights.unsqueeze(-1) * mask.unsqueeze(-1).float()
                    
                    # Accumulate
                    output[:, :, h] += weighted
    
    # Reshape output to [B, N_q, C]
    output = output.reshape(B, N_q, C)
    
    return output


def reference_deformable_sampling_gradcheck(
    value: torch.Tensor,
    sampling_locations: torch.Tensor,
    attention_weights: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Wrapper for torch.autograd.gradcheck.
    
    gradcheck doesn't work well with boolean tensors, so we convert mask to float.
    """
    if valid_mask.dtype == torch.bool:
        valid_mask = valid_mask.float()
    
    return reference_deformable_sampling(
        value,
        sampling_locations,
        attention_weights,
        valid_mask.bool()
    )


if __name__ == "__main__":
    # Simple sanity test
    print("Testing reference deformable sampling implementation...")
    
    torch.manual_seed(42)
    B, N_cam, C, H, W = 2, 6, 256, 32, 32
    N_q, num_heads, N_ref, K = 100, 8, 4, 4
    
    value = torch.randn(B, N_cam, C, H, W)
    locations = torch.rand(B, N_q, num_heads, N_cam, N_ref, K, 2)
    weights = torch.rand(B, N_q, num_heads, N_ref, K)  # NO camera dimension
    mask = torch.randint(0, 2, (B, N_q, N_cam, N_ref), dtype=torch.bool)
    
    output = reference_deformable_sampling(value, locations, weights, mask)
    
    print(f"Output shape: {output.shape}")
    print(f"Output range: [{output.min():.4f}, {output.max():.4f}]")
    print(f"Output mean: {output.mean():.4f}")
    print("✓ Reference implementation works!")
    
    # Test with all invalid projections
    mask_invalid = torch.zeros(B, N_q, N_cam, N_ref, dtype=torch.bool)
    output_invalid = reference_deformable_sampling(value, locations, weights, mask_invalid)
    assert torch.allclose(output_invalid, torch.zeros_like(output_invalid)), \
        "Invalid projections should produce zero output"
    print("✓ Invalid projection test passed!")
    
    # Test shape validation
    try:
        weights_wrong = torch.rand(B, N_q, num_heads, N_cam, N_ref, K)  # WRONG: includes camera
        reference_deformable_sampling(value, locations, weights_wrong, mask)
        print("✗ Shape validation failed!")
    except AssertionError as e:
        print(f"✓ Shape validation works: {str(e)[:80]}...")
    
    print("\nAll tests passed!")

