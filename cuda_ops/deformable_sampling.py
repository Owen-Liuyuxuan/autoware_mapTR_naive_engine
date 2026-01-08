"""Python wrapper for fused deformable sampling CUDA kernel"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import os
import sys

# Add cuda_ops directory to path for .so file imports
_cuda_ops_dir = os.path.dirname(os.path.abspath(__file__))
if _cuda_ops_dir not in sys.path:
    sys.path.insert(0, _cuda_ops_dir)

# Try to import compiled CUDA extension
try:
    # Try direct import (when .so is in cuda_ops/)
    import deformable_sampling_cuda
    CUDA_AVAILABLE = True
    print("✅ Using deformable_sampling CUDA kernel")
except ImportError:
    try:
        # Try relative import (when installed as package)
        from . import deformable_sampling_cuda
        CUDA_AVAILABLE = True
        print("✅ Using installed deformable_sampling CUDA kernel")
    except ImportError:
        CUDA_AVAILABLE = False
        print("⚠️  Warning: Fused deformable sampling CUDA kernel not available. "
              "Build with: cd bevformer_map/cuda_ops && bash build_cuda.sh")


class FusedDeformableSampling(torch.autograd.Function):
    """
    PyTorch autograd function for fused deformable sampling
    
    Combines grid sampling + attention weighting + aggregation in a single CUDA kernel
    """
    
    @staticmethod
    def forward(
        ctx,
        value: torch.Tensor,               # [B, N_cam, C, H, W]
        sampling_locations: torch.Tensor,   # [B, N_query, num_heads, N_cam, N_ref, K, 2]
        attention_weights: torch.Tensor,    # [B, N_query, num_heads, N_ref, K] ← NO camera dim!
        valid_mask: torch.Tensor,          # [B, N_query, N_cam, N_ref]
        use_texture: bool = False,
        aggregation_mode: int = 0,         # NEW: 0=sum, 1=mean
    ) -> torch.Tensor:
        """
        Forward pass using custom CUDA kernel
        
        Args:
            value: Multi-camera image features [B, N_cam, C, H, W]
            sampling_locations: Normalized 2D coords [B, N_query, num_heads, N_cam, N_ref, K, 2]
            attention_weights: Attention weights [B, N_query, num_heads, N_ref, K] (NO camera dimension)
            valid_mask: Validity of projections [B, N_query, N_cam, N_ref]
            use_texture: Whether to use texture memory (experimental)
        
        Returns:
            output: [B, N_query, C] aggregated features
        """
        # Validate attention_weights shape
        B, N_cam, C, H, W = value.shape
        _, N_q, num_heads, _, N_ref, K, _ = sampling_locations.shape
        expected_weight_shape = (B, N_q, num_heads, N_ref, K)
        assert attention_weights.shape == expected_weight_shape, \
            f"Attention weights must NOT have camera dimension. Expected {expected_weight_shape}, got {attention_weights.shape}"
        
        if not CUDA_AVAILABLE or not value.is_cuda:
            # Fallback to PyTorch implementation
            from .reference_deformable_sampling import reference_deformable_sampling
            return reference_deformable_sampling(
                value, sampling_locations, attention_weights, valid_mask, aggregation_mode
            )
        
        # Call CUDA kernel
        output = deformable_sampling_cuda.fused_deformable_sampling(
            value.contiguous(),
            sampling_locations.contiguous(),
            attention_weights.contiguous(),
            valid_mask.contiguous(),
            use_texture,
            aggregation_mode  # Pass aggregation mode
        )
        
        # Save for backward
        ctx.save_for_backward(value, sampling_locations, attention_weights, valid_mask)
        
        return output
    
    @staticmethod
    def backward(ctx, grad_output):
        """
        Backward pass using custom CUDA kernel
        """
        value, sampling_locations, attention_weights, valid_mask = ctx.saved_tensors
        
        if not CUDA_AVAILABLE or not value.is_cuda:
            # TODO: Implement PyTorch backward fallback
            raise NotImplementedError("PyTorch backward fallback not yet implemented")
        
        # Call CUDA backward kernel
        grad_value, grad_sampling_loc, grad_attn_weight = \
            deformable_sampling_cuda.fused_deformable_sampling_backward(
                grad_output.contiguous(),
                value,
                sampling_locations,
                attention_weights,
                valid_mask
            )
        
        # Return gradients for all 6 forward inputs:
        # (value, sampling_locations, attention_weights, valid_mask, use_texture, aggregation_mode)
        return grad_value, grad_sampling_loc, grad_attn_weight, None, None, None


def _deformable_sampling_pytorch(
    value: torch.Tensor,
    sampling_locations: torch.Tensor,
    attention_weights: torch.Tensor,
) -> torch.Tensor:
    """
    Pure PyTorch fallback implementation
    
    This matches the original implementation from spatial_cross_attention.py
    """
    B, N_cam, C, H, W = value.shape
    N_query, num_heads, _, N_ref, K, _ = sampling_locations.shape[1:]
    
    head_dim = C // num_heads
    
    # Reshape value for multi-head attention
    value = value.reshape(B, N_cam, num_heads, head_dim, H, W)
    
    # Expand dimensions for broadcasting
    # sampling_locations: [B, N_query, num_heads, N_cam, N_ref, K, 2]
    # attention_weights: [B, N_query, num_heads, N_cam, N_ref, K]
    
    output_list = []
    
    for head_idx in range(num_heads):
        # Extract per-head data
        value_head = value[:, :, head_idx]  # [B, N_cam, head_dim, H, W]
        locations_head = sampling_locations[:, :, head_idx]  # [B, N_query, N_cam, N_ref, K, 2]
        weights_head = attention_weights[:, :, head_idx]  # [B, N_query, N_cam, N_ref, K]
        
        # Process each query
        query_outputs = []
        
        for query_idx in range(N_query):
            locations_q = locations_head[:, query_idx]  # [B, N_cam, N_ref, K, 2]
            weights_q = weights_head[:, query_idx]  # [B, N_cam, N_ref, K]
            
            # Aggregate across cameras, heights, and sampling points
            aggregated = torch.zeros(B, head_dim, device=value.device, dtype=value.dtype)
            
            for cam_idx in range(N_cam):
                # Sample from this camera's features
                value_cam = value_head[:, cam_idx]  # [B, head_dim, H, W]
                locations_cam = locations_q[:, cam_idx]  # [B, N_ref, K, 2]
                weights_cam = weights_q[:, cam_idx]  # [B, N_ref, K]
                
                # Flatten sampling points
                B_size = value_cam.shape[0]
                locations_flat = locations_cam.reshape(B_size, N_ref * K, 2)
                
                # Convert from [0, 1] to [-1, 1] for grid_sample
                locations_grid = locations_flat * 2.0 - 1.0
                
                # Reshape for grid_sample: [B, H_out, W_out, 2] -> [B, 1, N_ref*K, 2]
                locations_grid = locations_grid.unsqueeze(1)
                
                # Sample features
                # NOTE: CUDA kernel uses align_corners=True convention (u * (W-1))
                # MUST match CUDA convention: align_corners=False
                sampled = F.grid_sample(
                    value_cam,
                    locations_grid,
                    mode='bilinear',
                    padding_mode='zeros',
                    align_corners=False  # CRITICAL: Must match CUDA and projection
                )  # [B, head_dim, 1, N_ref*K]
                
                sampled = sampled.squeeze(2)  # [B, head_dim, N_ref*K]
                sampled = sampled.reshape(B_size, head_dim, N_ref, K)
                
                # Apply attention weights
                weights_cam_expanded = weights_cam.unsqueeze(1)  # [B, 1, N_ref, K]
                weighted = sampled * weights_cam_expanded
                
                # Sum over heights and sampling points
                aggregated += weighted.sum(dim=(2, 3))  # [B, head_dim]
            
            query_outputs.append(aggregated)
        
        # Stack queries
        head_output = torch.stack(query_outputs, dim=1)  # [B, N_query, head_dim]
        output_list.append(head_output)
    
    # Concatenate heads
    output = torch.cat(output_list, dim=-1)  # [B, N_query, C]
    
    return output


def fused_deformable_sampling(
    value: torch.Tensor,
    sampling_locations: torch.Tensor,
    attention_weights: torch.Tensor,
    valid_mask: torch.Tensor,
    use_cuda_kernel: bool = True,
    use_texture: bool = False,
    aggregation_mode: int = 0,  # NEW: 0=sum, 1=mean
) -> torch.Tensor:
    """
    Main interface for fused deformable sampling
    
    Args:
        value: [B, N_cam, C, H, W] image features from multiple cameras
        sampling_locations: [B, N_query, num_heads, N_cam, N_ref, K, 2]
                           sampling locations in [0, 1] normalized coordinates
        attention_weights: [B, N_query, num_heads, N_ref, K]
                          attention weights (shared across cameras)
        valid_mask: [B, N_query, N_cam, N_ref] validity mask for projections
        use_cuda_kernel: Whether to use CUDA kernel (recommended)
        use_texture: Whether to use texture memory (experimental)
        aggregation_mode: 0=sum across cameras, 1=mean across cameras
    
    Returns:
        output: [B, N_query, C] aggregated features
    """
    if use_cuda_kernel and torch.cuda.is_available() and value.is_cuda:
        return FusedDeformableSampling.apply(
            value, sampling_locations, attention_weights, valid_mask, 
            use_texture, aggregation_mode
        )
    else:
        from .reference_deformable_sampling import reference_deformable_sampling
        return reference_deformable_sampling(
            value, sampling_locations, attention_weights, valid_mask
        )


# Multi-camera aggregation helper (used in spatial cross-attention)
def fused_multi_camera_aggregation(
    sampled_features: torch.Tensor,      # [B, num_heads, N_cam, N_query, N_ref, K, head_dim]
    attention_weights: torch.Tensor,     # [B, N_query, num_heads, N_ref, K]
    use_cuda_kernel: bool = True,
) -> torch.Tensor:
    """
    Aggregate sampled features across cameras with attention weights
    
    This can use a dedicated CUDA kernel for further optimization
    For now, implements the standard PyTorch version
    
    Args:
        sampled_features: Sampled features from deformable attention
        attention_weights: Attention weights
    
    Returns:
        output: [B, N_query, C] aggregated output
    """
    # TODO: Implement dedicated CUDA kernel for this operation
    # For now, use PyTorch
    
    B, num_heads, N_cam, N_query, N_ref, K, head_dim = sampled_features.shape
    
    # Rearrange to match attention weights
    sampled = sampled_features.permute(0, 3, 1, 2, 4, 5, 6)  # [B, N_query, num_heads, N_cam, N_ref, K, head_dim]
    
    # Expand attention weights
    weights_expanded = attention_weights.unsqueeze(3).unsqueeze(-1)  # [B, N_query, num_heads, 1, N_ref, K, 1]
    weights_expanded = weights_expanded.expand(-1, -1, -1, N_cam, -1, -1, head_dim)
    
    # Weight and sum
    weighted = sampled * weights_expanded
    output = weighted.sum(dim=(3, 4, 5))  # Sum over cameras, heights, sampling points
    
    # Reshape to [B, N_query, C]
    output = output.reshape(B, N_query, num_heads * head_dim)
    
    return output


class MultiCameraDeformableSampling(nn.Module):
    """
    PyTorch nn.Module wrapper for fused multi-camera deformable sampling
    
    This follows the MMCV MultiScaleDeformableAttention pattern,
    providing a clean module interface with proper initialization.
    
    Args:
        embed_dims: Total embedding dimensions (C)
        num_heads: Number of attention heads
        num_cameras: Number of cameras (can be dynamic in forward)
        num_ref_heights: Number of reference heights for pillar projection
        num_points: Number of sampling points per reference height
        use_cuda_kernel: Whether to use CUDA acceleration
    
    Example:
        >>> module = MultiCameraDeformableSampling(
        ...     embed_dims=256, num_heads=8, num_ref_heights=4, num_points=4
        ... )
        >>> output = module(value, sampling_locations, attention_weights, valid_mask)
    """
    
    def __init__(
        self,
        embed_dims: int = 256,
        num_heads: int = 8,
        num_cameras: Optional[int] = None,
        num_ref_heights: int = 4,
        num_points: int = 4,
        use_cuda_kernel: bool = True,
        use_texture: bool = False,
    ):
        super().__init__()
        
        if embed_dims % num_heads != 0:
            raise ValueError(
                f'embed_dims must be divisible by num_heads, '
                f'but got {embed_dims} and {num_heads}'
            )
        
        self.embed_dims = embed_dims
        self.num_heads = num_heads
        self.num_cameras = num_cameras  # Can be None for dynamic cameras
        self.num_ref_heights = num_ref_heights
        self.num_points = num_points
        self.head_dim = embed_dims // num_heads
        self.use_cuda_kernel = use_cuda_kernel
        self.use_texture = use_texture
        
        # Check if head_dim is power of 2 (more efficient in CUDA)
        if self.use_cuda_kernel and not self._is_power_of_2(self.head_dim):
            import warnings
            warnings.warn(
                f"head_dim={self.head_dim} is not a power of 2. "
                "Consider using embed_dims that results in power-of-2 head_dim "
                "for better CUDA performance."
            )
    
    @staticmethod
    def _is_power_of_2(n: int) -> bool:
        """Check if n is a power of 2"""
        if not isinstance(n, int) or n <= 0:
            return False
        return (n & (n - 1)) == 0
    
    def forward(
        self,
        value: torch.Tensor,                # [B, N_cam, C, H, W]
        sampling_locations: torch.Tensor,   # [B, N_query, num_heads, N_cam, N_ref, K, 2]
        attention_weights: torch.Tensor,    # [B, N_query, num_heads, N_ref, K]
        valid_mask: torch.Tensor,           # [B, N_query, N_cam, N_ref]
    ) -> torch.Tensor:
        """
        Forward pass of multi-camera deformable sampling
        
        Args:
            value: Multi-camera image features [B, N_cam, C, H, W]
            sampling_locations: Normalized sampling locations [B, N_query, num_heads, N_cam, N_ref, K, 2]
            attention_weights: Attention weights [B, N_query, num_heads, N_ref, K] (NO camera dimension)
            valid_mask: Validity mask [B, N_query, N_cam, N_ref]
        
        Returns:
            output: Aggregated BEV features [B, N_query, C]
        """
        # Validate shapes
        B, N_cam, C, H, W = value.shape
        _, N_query, num_heads, _, N_ref, K, _ = sampling_locations.shape
        
        assert C == self.embed_dims, \
            f"Value channels {C} doesn't match embed_dims {self.embed_dims}"
        assert num_heads == self.num_heads, \
            f"Number of heads {num_heads} doesn't match module num_heads {self.num_heads}"
        
        if self.num_cameras is not None:
            assert N_cam == self.num_cameras, \
                f"Number of cameras {N_cam} doesn't match module num_cameras {self.num_cameras}"
        
        # Call the fused kernel
        output = fused_deformable_sampling(
            value,
            sampling_locations,
            attention_weights,
            valid_mask,
            use_cuda_kernel=self.use_cuda_kernel,
            use_texture=self.use_texture
        )
        
        return output
    
    def extra_repr(self) -> str:
        """Extra representation for print"""
        return (
            f'embed_dims={self.embed_dims}, '
            f'num_heads={self.num_heads}, '
            f'head_dim={self.head_dim}, '
            f'num_cameras={self.num_cameras}, '
            f'num_ref_heights={self.num_ref_heights}, '
            f'num_points={self.num_points}, '
            f'use_cuda_kernel={self.use_cuda_kernel}'
        )

