"""Camera projection and coordinate transformation utilities"""

import torch
import numpy as np
from typing import Tuple


def project_points_to_camera(
    points_3d: torch.Tensor,
    camera_intrinsics: torch.Tensor,
    camera_extrinsics: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Project 3D points in ego frame to 2D camera image coordinates
    
    Args:
        points_3d: [N, 3] or [B, N, 3] points in ego frame (x, y, z)
        camera_intrinsics: [3, 3] or [B, 3, 3] camera intrinsic matrix
        camera_extrinsics: [4, 4] or [B, 4, 4] camera to ego transform
    
    Returns:
        uv: [N, 2] or [B, N, 2] image coordinates (u, v)
        valid_mask: [N] or [B, N] boolean mask for valid projections
    """
    # Add batch dimension if needed
    single_batch = points_3d.dim() == 2
    if single_batch:
        points_3d = points_3d.unsqueeze(0)
        camera_intrinsics = camera_intrinsics.unsqueeze(0)
        camera_extrinsics = camera_extrinsics.unsqueeze(0)
    
    B, N, _ = points_3d.shape
    
    # Convert to homogeneous coordinates
    ones = torch.ones(B, N, 1, device=points_3d.device, dtype=points_3d.dtype)
    points_3d_homo = torch.cat([points_3d, ones], dim=-1)  # [B, N, 4]
    
    # Transform to camera frame
    # Invert camera extrinsics (ego to camera)
    R = camera_extrinsics[:, :3, :3]  # [B, 3, 3]
    t = camera_extrinsics[:, :3, 3:4]  # [B, 3, 1]
    R_T = R.transpose(1, 2)
    t_inv = -torch.bmm(R_T, t)  # [B, 3, 1]
    
    # Apply transformation
    points_cam = torch.bmm(points_3d, R_T.transpose(1, 2)) + t_inv.transpose(1, 2)  # [B, N, 3]
    
    # Project to image plane
    points_2d_homo = torch.bmm(points_cam, camera_intrinsics.transpose(1, 2))  # [B, N, 3]
    
    # Normalize by depth
    depth = points_2d_homo[:, :, 2:3].clamp(min=1e-6)  # [B, N, 1]
    uv = points_2d_homo[:, :, :2] / depth  # [B, N, 2]
    
    # Check validity (positive depth)
    valid_mask = depth.squeeze(-1) > 0  # [B, N]
    
    if single_batch:
        uv = uv.squeeze(0)
        valid_mask = valid_mask.squeeze(0)
    
    return uv, valid_mask


def transform_points(
    points: torch.Tensor,
    transform: torch.Tensor,
) -> torch.Tensor:
    """
    Apply 4x4 transformation to 3D points
    
    Args:
        points: [N, 3] or [B, N, 3] 3D points
        transform: [4, 4] or [B, 4, 4] transformation matrix
    
    Returns:
        transformed_points: [N, 3] or [B, N, 3] transformed points
    """
    single_batch = points.dim() == 2
    if single_batch:
        points = points.unsqueeze(0)
        transform = transform.unsqueeze(0)
    
    B, N, _ = points.shape
    
    # Convert to homogeneous coordinates
    ones = torch.ones(B, N, 1, device=points.device, dtype=points.dtype)
    points_homo = torch.cat([points, ones], dim=-1)  # [B, N, 4]
    
    # Apply transformation
    transformed = torch.bmm(points_homo, transform.transpose(1, 2))  # [B, N, 4]
    transformed_points = transformed[:, :, :3]  # [B, N, 3]
    
    if single_batch:
        transformed_points = transformed_points.squeeze(0)
    
    return transformed_points


def inverse_transform(T: torch.Tensor) -> torch.Tensor:
    """
    Compute inverse of 4x4 transformation matrix
    
    For SE(3): T = [R t; 0 1], T^-1 = [R^T -R^T@t; 0 1]
    
    Args:
        T: [4, 4] or [B, 4, 4] transformation matrix
    
    Returns:
        T_inv: [4, 4] or [B, 4, 4] inverse transformation
    """
    single_batch = T.dim() == 2
    if single_batch:
        T = T.unsqueeze(0)
    
    B = T.shape[0]
    R = T[:, :3, :3]  # [B, 3, 3]
    t = T[:, :3, 3:4]  # [B, 3, 1]
    
    R_T = R.transpose(1, 2)
    t_inv = -torch.bmm(R_T, t)
    
    T_inv = torch.zeros_like(T)
    T_inv[:, :3, :3] = R_T
    T_inv[:, :3, 3:4] = t_inv
    T_inv[:, 3, 3] = 1.0
    
    if single_batch:
        T_inv = T_inv.squeeze(0)
    
    return T_inv

