"""MMCV Deformable Attention adapter for validation and fallback"""

import torch
import torch.nn as nn
from typing import Optional

# Try to import MMCV deformable attention
try:
    from mmcv.ops import MultiScaleDeformableAttention
    MMCV_AVAILABLE = True
except ImportError:
    MMCV_AVAILABLE = False
    print("Warning: MMCV not available. Install with: pip install mmcv-full")

# Try to import our custom CUDA ops
try:
    from cuda_ops.deformable_sampling import fused_deformable_sampling
    CUSTOM_CUDA_AVAILABLE = True
except ImportError:
    CUSTOM_CUDA_AVAILABLE = False
    fused_deformable_sampling = None


class MMCVDeformableAttentionAdapter(nn.Module):
    """
    Adapter for using MMCV's optimized deformable attention implementation
    
    MMCV provides battle-tested CUDA kernels for deformable attention
    Can be used as:
    1. Fallback when custom kernels not available
    2. Validation reference for custom implementation
    3. Production alternative if custom kernels have issues
    """
    
    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_levels: int = 1,  # BEVFormer uses single-scale
        num_points: int = 4,
    ):
        super().__init__()
        
        if not MMCV_AVAILABLE:
            raise RuntimeError(
                "MMCV not available. Install with: "
                "pip install mmcv-full -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html"
            )
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_levels = num_levels
        self.num_points = num_points
        
        # MMCV deformable attention module
        self.deform_attn = MultiScaleDeformableAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_levels=num_levels,
            num_points=num_points,
        )
    
    def forward(
        self,
        query: torch.Tensor,              # [B, N_query, C]
        reference_points: torch.Tensor,   # [B, N_query, num_levels, 2] or [B, N_query, num_levels, 4]
        value: torch.Tensor,              # [B, H*W, C] (flattened spatial)
        spatial_shapes: torch.Tensor,     # [num_levels, 2] (H, W for each level)
        level_start_index: torch.Tensor,  # [num_levels] (start index in flattened value)
    ) -> torch.Tensor:
        """
        Forward pass through MMCV deformable attention
        
        Args:
            query: Query features
            reference_points: Reference points in normalized coords
            value: Value features (flattened spatial dimensions)
            spatial_shapes: Shape of each feature level
            level_start_index: Starting index of each level in flattened value
        
        Returns:
            output: [B, N_query, C] attended features
        """
        return self.deform_attn(
            query=query,
            key=None,  # Not used in deformable attention
            value=value,
            identity=None,
            query_pos=None,
            key_padding_mask=None,
            reference_points=reference_points,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
        )


def compare_custom_vs_mmcv(
    custom_impl,
    query: torch.Tensor,
    reference_points: torch.Tensor,
    value: torch.Tensor,
    spatial_shapes: torch.Tensor,
    tolerance: float = 1e-4,
) -> bool:
    """
    Compare custom deformable attention implementation vs MMCV reference
    
    Useful for validation during development
    
    Args:
        custom_impl: Custom deformable attention module
        query, reference_points, value, spatial_shapes: Input tensors
        tolerance: Numerical tolerance
    
    Returns:
        True if outputs match within tolerance
    """
    if not MMCV_AVAILABLE:
        print("MMCV not available, skipping comparison")
        return False
    
    # MMCV implementation
    mmcv_adapter = MMCVDeformableAttentionAdapter(
        embed_dim=query.shape[-1],
        num_heads=8,
        num_levels=1,
        num_points=4,
    )
    mmcv_adapter.eval()
    
    # Prepare inputs for MMCV format
    level_start_index = torch.tensor([0], dtype=torch.long, device=query.device)
    
    with torch.no_grad():
        # Custom output
        custom_output = custom_impl(query, reference_points, value, spatial_shapes)
        
        # MMCV output
        mmcv_output = mmcv_adapter(
            query, reference_points, value, spatial_shapes, level_start_index
        )
    
    # Compare
    max_diff = torch.abs(custom_output - mmcv_output).max().item()
    mean_diff = torch.abs(custom_output - mmcv_output).mean().item()
    
    print(f"Custom vs MMCV comparison:")
    print(f"  Max difference: {max_diff:.6f}")
    print(f"  Mean difference: {mean_diff:.6f}")
    print(f"  Tolerance: {tolerance}")
    
    matches = max_diff < tolerance
    
    if matches:
        print("  ✓ Custom implementation matches MMCV reference")
    else:
        print("  ✗ Custom implementation differs from MMCV reference")
    
    return matches


class HybridDeformableAttention(nn.Module):
    """
    Hybrid deformable attention that can switch between custom and MMCV implementations
    
    Useful for:
    - Development: use MMCV as reference
    - Production: use custom for maximum performance
    - Fallback: use MMCV if custom fails
    """
    
    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_points: int = 4,
        prefer_custom: bool = True,
    ):
        super().__init__()
        
        self.prefer_custom = prefer_custom
        self.custom_available = CUSTOM_CUDA_AVAILABLE
        self.mmcv_available = MMCV_AVAILABLE
        
        # Use custom implementation if available
        if CUSTOM_CUDA_AVAILABLE:
            self.custom_impl = fused_deformable_sampling
        else:
            self.custom_impl = None
        
        # MMCV fallback
        if self.mmcv_available:
            self.mmcv_impl = MMCVDeformableAttentionAdapter(
                embed_dim=embed_dim,
                num_heads=num_heads,
                num_levels=1,
                num_points=num_points,
            )
        
        if not self.custom_available and not self.mmcv_available:
            raise RuntimeError("Neither custom nor MMCV implementation available")
    
    def forward(self, *args, **kwargs):
        """Forward with automatic fallback"""
        
        # Prefer custom if available
        if self.prefer_custom and self.custom_available:
            try:
                return self.custom_impl(*args, **kwargs)
            except Exception as e:
                print(f"Custom implementation failed: {e}")
                if self.mmcv_available:
                    print("Falling back to MMCV implementation")
                    return self.mmcv_impl(*args, **kwargs)
                else:
                    raise
        
        # Use MMCV
        elif self.mmcv_available:
            return self.mmcv_impl(*args, **kwargs)
        
        # No implementation available
        else:
            raise RuntimeError("No deformable attention implementation available")


def benchmark_mmcv_vs_custom(
    embed_dim: int = 256,
    num_queries: int = 200,
    num_points: int = 4,
    num_iterations: int = 100,
):
    """
    Benchmark custom implementation vs MMCV
    
    Helps quantify speedup achieved by custom kernels
    """
    if not MMCV_AVAILABLE:
        print("MMCV not available, cannot benchmark")
        return
    
    import time
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create dummy inputs
    query = torch.randn(1, num_queries, embed_dim, device=device)
    reference_points = torch.rand(1, num_queries, 1, 2, device=device)
    value = torch.randn(1, 40000, embed_dim, device=device)  # 200x200 BEV
    spatial_shapes = torch.tensor([[200, 200]], dtype=torch.long, device=device)
    level_start_index = torch.tensor([0], dtype=torch.long, device=device)
    
    # MMCV implementation
    mmcv_impl = MMCVDeformableAttentionAdapter(
        embed_dim=embed_dim,
        num_heads=8,
        num_levels=1,
        num_points=num_points,
    ).to(device)
    mmcv_impl.eval()
    
    # Warmup
    for _ in range(10):
        with torch.no_grad():
            _ = mmcv_impl(query, reference_points, value, spatial_shapes, level_start_index)
    
    torch.cuda.synchronize()
    
    # Benchmark MMCV
    start = time.perf_counter()
    for _ in range(num_iterations):
        with torch.no_grad():
            _ = mmcv_impl(query, reference_points, value, spatial_shapes, level_start_index)
    torch.cuda.synchronize()
    mmcv_time = (time.perf_counter() - start) / num_iterations * 1000  # ms
    
    print(f"\nDeformable Attention Benchmark:")
    print(f"  MMCV implementation: {mmcv_time:.2f} ms")
    
    # Try custom implementation
    try:
        from ..cuda_ops.deformable_sampling import fused_deformable_sampling
        
        # Warmup
        for _ in range(10):
            with torch.no_grad():
                _ = fused_deformable_sampling(value, query, reference_points, False)
        
        torch.cuda.synchronize()
        
        # Benchmark custom
        start = time.perf_counter()
        for _ in range(num_iterations):
            with torch.no_grad():
                _ = fused_deformable_sampling(value, query, reference_points, False)
        torch.cuda.synchronize()
        custom_time = (time.perf_counter() - start) / num_iterations * 1000
        
        print(f"  Custom implementation: {custom_time:.2f} ms")
        print(f"  Speedup: {mmcv_time / custom_time:.2f}x")
    
    except ImportError:
        print("  Custom implementation not available")


if __name__ == '__main__':
    # Run benchmark if executed directly
    benchmark_mmcv_vs_custom()

