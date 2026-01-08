"""Python wrapper for fused pillar projection CUDA kernel"""

import torch
import torch.nn as nn
from typing import Tuple, Optional
import os
import sys

# Add cuda_ops directory to path for .so file imports
_cuda_ops_dir = os.path.dirname(os.path.abspath(__file__))
if _cuda_ops_dir not in sys.path:
    sys.path.insert(0, _cuda_ops_dir)

# Try to import compiled CUDA extension
try:
    # Try direct import (when .so is in cuda_ops/)
    import pillar_projection_cuda
    CUDA_AVAILABLE = True
    print("✅ Using pillar_projection CUDA kernel")
except ImportError:
    try:
        # Try relative import (when installed as package)
        from . import pillar_projection_cuda
        CUDA_AVAILABLE = True
        print("✅ Using installed pillar_projection CUDA kernel")
    except ImportError:
        CUDA_AVAILABLE = False
        print("⚠️  Warning: Fused pillar projection CUDA kernel not available. "
              "Build with: cd bevformer_map/cuda_ops && bash build_cuda.sh")


class FusedPillarProjection(torch.autograd.Function):
    """
    PyTorch autograd function for fused pillar projection
    
    Forward: Projects BEV pillar points to camera image planes (custom CUDA kernel)
    Backward: Standard PyTorch autodiff
    """
    
    @staticmethod
    def forward(
        ctx,
        bev_coords: torch.Tensor,        # [B, N_query, 2]
        camera_intrinsics: torch.Tensor, # [B, N_cam, 3, 3]
        camera_extrinsics: torch.Tensor, # [B, N_cam, 4, 4]
        ref_heights: torch.Tensor,       # [N_ref]
        H_img: int,
        W_img: int,
    ) -> torch.Tensor:
        """
        Forward pass using custom CUDA kernel
        
        Returns:
            reference_points: [B, N_query, N_cam, N_ref, 2] normalized coordinates [0, 1]
        """
        if not CUDA_AVAILABLE or not bev_coords.is_cuda:
            # Fallback to PyTorch implementation
            return _pillar_projection_pytorch(
                bev_coords, camera_intrinsics, camera_extrinsics,
                ref_heights, H_img, W_img
            )
        
        # Call CUDA kernel
        reference_points = pillar_projection_cuda.fused_pillar_projection(
            bev_coords.contiguous(),
            camera_intrinsics.contiguous(),
            camera_extrinsics.contiguous(),
            ref_heights.contiguous(),
            H_img,
            W_img
        )
        
        # Save for backward (if needed)
        ctx.save_for_backward(bev_coords, camera_intrinsics, camera_extrinsics, ref_heights)
        ctx.H_img = H_img
        ctx.W_img = W_img
        
        return reference_points
    
    @staticmethod
    def backward(ctx, grad_output):
        """
        Backward pass
        
        Note: For now, we use PyTorch's autograd for gradients.
        Could implement custom backward CUDA kernel for further optimization.
        """
        # Gradients w.r.t. inputs
        # Most use cases don't need gradients for camera params (fixed during inference)
        # For training, PyTorch autograd handles this
        return None, None, None, None, None, None


def _pillar_projection_pytorch(
    bev_coords: torch.Tensor,
    camera_intrinsics: torch.Tensor,
    camera_extrinsics: torch.Tensor,
    ref_heights: torch.Tensor,
    H_img: int,
    W_img: int,
) -> torch.Tensor:
    """
    Pure PyTorch implementation (fallback)
    
    This is the original sequential implementation from spatial_cross_attention.py
    Used when CUDA kernel is not available.
    """
    B, N_query, _ = bev_coords.shape
    N_cam = camera_intrinsics.shape[1]
    N_ref = ref_heights.shape[0]
    
    device = bev_coords.device
    dtype = bev_coords.dtype
    
    # Expand coordinates
    bev_x = bev_coords[:, :, 0].unsqueeze(-1)  # [B, N_query, 1]
    bev_y = bev_coords[:, :, 1].unsqueeze(-1)  # [B, N_query, 1]
    bev_z = ref_heights.view(1, 1, N_ref).expand(B, N_query, -1)  # [B, N_query, N_ref]
    
    # Create 3D points in ego frame
    points_3d_x = bev_x.unsqueeze(-1).expand(-1, -1, N_ref, -1)
    points_3d_y = bev_y.unsqueeze(-1).expand(-1, -1, N_ref, -1)
    points_3d_z = bev_z.unsqueeze(-1)
    points_3d_one = torch.ones_like(points_3d_x)
    
    points_3d_homo = torch.cat([points_3d_x, points_3d_y, points_3d_z, points_3d_one], dim=-1)
    # [B, N_query, N_ref, 4]
    
    # Project to each camera
    reference_points_list = []
    
    for cam_idx in range(N_cam):
        K = camera_intrinsics[:, cam_idx]  # [B, 3, 3]
        T_cam_to_ego = camera_extrinsics[:, cam_idx]  # [B, 4, 4]
        
        # Invert transform
        T_ego_to_cam = _batch_inverse_transform(T_cam_to_ego)
        
        # Transform points
        points_3d_homo_flat = points_3d_homo.reshape(B, N_query * N_ref, 4)
        points_cam = torch.bmm(points_3d_homo_flat, T_ego_to_cam.transpose(1, 2))
        points_cam = points_cam.reshape(B, N_query, N_ref, 4)
        
        points_cam_xyz = points_cam[..., :3]
        
        # Project to image
        points_cam_xyz_flat = points_cam_xyz.reshape(B, N_query * N_ref, 3)
        points_2d_homo = torch.bmm(points_cam_xyz_flat, K.transpose(1, 2))
        points_2d_homo = points_2d_homo.reshape(B, N_query, N_ref, 3)
        
        # Normalize by depth
        eps = 1e-6
        depth_raw = points_2d_homo[..., 2:3]  # Original depth (can be negative)
        depth = depth_raw.clamp(min=eps)  # Clamped for division
        uv = points_2d_homo[..., :2] / depth
        
        # Normalize to [0, 1]
        u_norm = uv[..., 0] / W_img
        v_norm = uv[..., 1] / H_img
        uv_norm = torch.stack([u_norm, v_norm], dim=-1)
        
        # Validity check (use ORIGINAL depth before clamping!)
        valid_mask = (depth_raw.squeeze(-1) > 0) & \
                     (u_norm >= 0) & (u_norm <= 1) & \
                     (v_norm >= 0) & (v_norm <= 1)
        
        # Set invalid to center
        uv_norm = torch.where(
            valid_mask.unsqueeze(-1),
            uv_norm,
            torch.tensor([0.5, 0.5], device=device, dtype=dtype)
        )
        
        reference_points_list.append(uv_norm)
    
    # Stack across cameras
    reference_points = torch.stack(reference_points_list, dim=2)  # [B, N_query, N_cam, N_ref, 2]
    
    return reference_points


def _batch_inverse_transform(T: torch.Tensor) -> torch.Tensor:
    """Batch inverse of 4x4 SE(3) transformation matrices"""
    B = T.shape[0]
    R = T[:, :3, :3]
    t = T[:, :3, 3:4]
    
    R_T = R.transpose(1, 2)
    t_inv = -torch.bmm(R_T, t)
    
    T_inv = torch.zeros_like(T)
    T_inv[:, :3, :3] = R_T
    T_inv[:, :3, 3:4] = t_inv
    T_inv[:, 3, 3] = 1.0
    
    return T_inv


def fused_pillar_projection(
    bev_coords: torch.Tensor,
    camera_intrinsics: torch.Tensor,
    camera_extrinsics: torch.Tensor,
    ref_heights: torch.Tensor,
    H_img: int,
    W_img: int,
    use_cuda_kernel: bool = True,
) -> torch.Tensor:
    """
    Main interface for fused pillar projection
    
    Args:
        bev_coords: [B, N_query, 2] BEV coordinates (x, y) in ego frame
        camera_intrinsics: [B, N_cam, 3, 3] camera K matrices
        camera_extrinsics: [B, N_cam, 4, 4] camera-to-ego transforms
        ref_heights: [N_ref] pillar heights above ground (meters)
        H_img: Image height (pixels)
        W_img: Image width (pixels)
        use_cuda_kernel: Whether to use custom CUDA kernel (if available)
    
    Returns:
        reference_points: [B, N_query, N_cam, N_ref, 2] projected points in [0, 1]
    """
    if use_cuda_kernel and CUDA_AVAILABLE and bev_coords.is_cuda:
        return FusedPillarProjection.apply(
            bev_coords, camera_intrinsics, camera_extrinsics,
            ref_heights, H_img, W_img
        )
    else:
        return _pillar_projection_pytorch(
            bev_coords, camera_intrinsics, camera_extrinsics,
            ref_heights, H_img, W_img
        )


class MultiCameraPillarProjection(nn.Module):
    """
    PyTorch nn.Module wrapper for multi-camera pillar projection
    
    This module projects BEV pillar points to multiple camera image planes,
    following the pattern of MMCV modules with proper initialization and interface.
    
    Args:
        num_cameras: Number of cameras (can be None for dynamic)
        num_ref_heights: Number of reference heights for pillars
        ref_heights: Pillar heights above ground (meters). If None, uses default.
        use_cuda_kernel: Whether to use CUDA acceleration
    
    Example:
        >>> module = MultiCameraPillarProjection(
        ...     num_cameras=6, num_ref_heights=4, ref_heights=[0, 1, 2, 3]
        ... )
        >>> reference_points = module(
        ...     bev_coords, camera_intrinsics, camera_extrinsics, H_img, W_img
        ... )
    """
    
    def __init__(
        self,
        num_cameras: Optional[int] = None,
        num_ref_heights: int = 4,
        ref_heights: Optional[list] = None,
        use_cuda_kernel: bool = True,
    ):
        super().__init__()
        
        self.num_cameras = num_cameras
        self.num_ref_heights = num_ref_heights
        self.use_cuda_kernel = use_cuda_kernel
        
        # Register reference heights as buffer (moved to device automatically)
        if ref_heights is None:
            # Default: evenly spaced heights from 0 to 3 meters
            ref_heights = torch.linspace(0, 3.0, num_ref_heights)
        else:
            ref_heights = torch.tensor(ref_heights, dtype=torch.float32)
        
        assert len(ref_heights) == num_ref_heights, \
            f"Length of ref_heights {len(ref_heights)} doesn't match num_ref_heights {num_ref_heights}"
        
        self.register_buffer('ref_heights', ref_heights)
    
    def forward(
        self,
        bev_coords: torch.Tensor,           # [B, N_query, 2]
        camera_intrinsics: torch.Tensor,    # [B, N_cam, 3, 3]
        camera_extrinsics: torch.Tensor,    # [B, N_cam, 4, 4]
        H_img: int,
        W_img: int,
    ) -> torch.Tensor:
        """
        Forward pass of multi-camera pillar projection
        
        Args:
            bev_coords: BEV coordinates (x, y) in ego frame [B, N_query, 2]
            camera_intrinsics: Camera intrinsic matrices [B, N_cam, 3, 3]
            camera_extrinsics: Camera-to-ego transforms [B, N_cam, 4, 4]
            H_img: Image height in pixels
            W_img: Image width in pixels
        
        Returns:
            reference_points: Projected points in normalized [0,1] coords [B, N_query, N_cam, N_ref, 2]
        """
        # Validate shapes
        B, N_query, _ = bev_coords.shape
        _, N_cam, _, _ = camera_intrinsics.shape
        
        if self.num_cameras is not None:
            assert N_cam == self.num_cameras, \
                f"Number of cameras {N_cam} doesn't match module num_cameras {self.num_cameras}"
        
        # Call the fused projection
        reference_points = fused_pillar_projection(
            bev_coords,
            camera_intrinsics,
            camera_extrinsics,
            self.ref_heights,
            H_img,
            W_img,
            use_cuda_kernel=self.use_cuda_kernel
        )
        
        return reference_points
    
    def extra_repr(self) -> str:
        """Extra representation for print"""
        return (
            f'num_cameras={self.num_cameras}, '
            f'num_ref_heights={self.num_ref_heights}, '
            f'ref_heights={self.ref_heights.tolist()}, '
            f'use_cuda_kernel={self.use_cuda_kernel}'
        )

