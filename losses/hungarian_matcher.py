"""Hungarian Matcher for bipartite matching between predictions and ground truth"""

import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment
from typing import List, Tuple, Dict
import numpy as np


class HungarianMatcher(nn.Module):
    """
    Hungarian algorithm for bipartite matching between predicted and ground truth map elements
    
    Similar to DETR, computes a cost matrix based on classification and geometric costs,
    then finds the optimal assignment.
    """
    
    def __init__(
        self,
        cost_class: float = 1.0,
        cost_geom: float = 5.0,
        cost_turn: float = 1.0,
        cost_conf: float = 0.0,  # Disabled by default - confidence should be learned independently
    ):
        """
        Args:
            cost_class: Weight for classification cost (subtype)
            cost_geom: Weight for geometric cost (boundary points)
            cost_turn: Weight for turn direction cost
            cost_conf: Weight for confidence cost (default 0 - creates circular dependency if enabled)
        
        Note: cost_conf is disabled by default because using predicted confidence in matching
        creates a circular dependency: matching → confidence targets → learned confidence → matching.
        Matching should be based on geometry and semantics only.
        """
        super().__init__()
        self.cost_class = cost_class
        self.cost_geom = cost_geom
        self.cost_turn = cost_turn
        self.cost_conf = cost_conf
    
    @torch.no_grad()
    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """
        Perform Hungarian matching
        
        Args:
            predictions: Dict containing:
                - boundary_points: [B, num_queries, 40, 3]  # XYZ
                - subtypes_logits: [B, num_queries, num_classes]
                - turn_directions_logits: [B, num_queries, 3]
            targets: Dict containing:
                - boundary_points: [B, num_targets, 40, 3]  # XYZ
                - element_mask: [B, num_targets] valid element mask
                - subtypes: [B, num_targets] ground truth subtypes
                - turn_directions: [B, num_targets] ground truth turn directions
        
        Returns:
            List of (pred_indices, target_indices) for each batch element
            Each is a tensor of indices
        """
        batch_size, num_queries = predictions['boundary_points'].shape[:2]
        
        # Get predictions
        pred_boundaries = predictions['boundary_points']  # [B, num_queries, 40, 3]
        pred_subtypes = predictions['subtypes_logits'].softmax(-1)  # [B, num_queries, num_classes]
        pred_turns = predictions['turn_directions_logits'].softmax(-1)  # [B, num_queries, 3]
        pred_conf = predictions.get('confidence', None)  # [B, num_queries]
        
        # Get targets
        tgt_boundaries = targets['boundary_points']  # [B, num_targets, 40, 3]
        tgt_mask = targets['element_mask']  # [B, num_targets]
        tgt_subtypes = targets['subtypes']  # [B, num_targets]
        tgt_turns = targets['turn_directions']  # [B, num_targets]
        
        num_targets = tgt_boundaries.shape[1]
        
        # Process each batch separately to handle different numbers of targets per batch
        indices = []
        
        for batch_idx in range(batch_size):
            # Get data for this batch
            pred_boundaries_b = pred_boundaries[batch_idx]  # [num_queries, 40, 2]
            pred_subtypes_b = pred_subtypes[batch_idx]  # [num_queries, num_classes]
            pred_turns_b = pred_turns[batch_idx]  # [num_queries, 3]
            pred_conf_b = pred_conf[batch_idx] if pred_conf is not None else None
            
            tgt_boundaries_b = tgt_boundaries[batch_idx]  # [num_targets, 40, 2]
            tgt_mask_b = tgt_mask[batch_idx]  # [num_targets]
            tgt_subtypes_b = tgt_subtypes[batch_idx]  # [num_targets]
            tgt_turns_b = tgt_turns[batch_idx]  # [num_targets]
            
            # Get number of valid targets
            num_valid_targets = tgt_mask_b.sum().item()
            
            if num_valid_targets == 0:
                # No valid targets, return empty indices
                indices.append((
                    torch.tensor([], dtype=torch.long, device=pred_boundaries.device),
                    torch.tensor([], dtype=torch.long, device=pred_boundaries.device)
                ))
                continue
            
            # Get only valid targets
            valid_tgt_boundaries = tgt_boundaries_b[tgt_mask_b]  # [num_valid, 40, 2]
            valid_tgt_subtypes = tgt_subtypes_b[tgt_mask_b]  # [num_valid]
            valid_tgt_turns = tgt_turns_b[tgt_mask_b]  # [num_valid]
            
            # Compute costs
            # 1. Classification cost (negative log probability)
            cost_class = -pred_subtypes_b[:, valid_tgt_subtypes]  # [num_queries, num_valid]
            
            # 2. Turn direction cost
            cost_turn = -pred_turns_b[:, valid_tgt_turns]  # [num_queries, num_valid]
            
            # 3. Confidence cost (higher confidence -> lower cost)
            if pred_conf_b is not None:
                cost_conf = -pred_conf_b.unsqueeze(1).expand(-1, num_valid_targets)  # [num_queries, num_valid]
            else:
                cost_conf = 0.0
            
            # 4. Geometric cost (L1 distance)
            cost_geom = torch.cdist(
                pred_boundaries_b.flatten(1, 2),  # [num_queries, 80]
                valid_tgt_boundaries.flatten(1, 2),  # [num_valid, 80]
                p=1
            )  # [num_queries, num_valid]
            
            # Normalize geometric cost by number of points
            cost_geom = cost_geom / 40.0
            
            # Total cost
            C = (
                self.cost_geom * cost_geom +
                self.cost_class * cost_class +
                self.cost_turn * cost_turn +
                self.cost_conf * cost_conf
            )
            C = C.cpu().numpy()  # [num_queries, num_valid]
            
            # Solve assignment problem
            pred_idx, tgt_idx = linear_sum_assignment(C)
            
            # Convert to tensors
            pred_idx = torch.tensor(pred_idx, dtype=torch.long, device=pred_boundaries.device)
            tgt_idx = torch.tensor(tgt_idx, dtype=torch.long, device=pred_boundaries.device)
            
            indices.append((pred_idx, tgt_idx))
        
        return indices


def chamfer_distance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Compute Chamfer distance between two sets of points
    
    Args:
        pred: [N, K, 3] predicted points (XYZ)
        target: [N, K, 3] target points (XYZ)
    
    Returns:
        chamfer_dist: [N] Chamfer distance for each sample (using XY only)
    """
    # Use only XY coordinates for distance calculation
    pred_xy = pred[..., :2]  # [N, K, 2]
    target_xy = target[..., :2]  # [N, K, 2]
    
    # Compute pairwise distances
    dist = torch.cdist(pred_xy, target_xy, p=2) ** 2  # [N, K, K]
    
    # Chamfer distance = mean of min distances in both directions
    min_dist_pred_to_tgt = dist.min(dim=2)[0].mean(dim=1)  # [N]
    min_dist_tgt_to_pred = dist.min(dim=1)[0].mean(dim=1)  # [N]
    
    chamfer_dist = min_dist_pred_to_tgt + min_dist_tgt_to_pred
    
    return chamfer_dist


def compute_iou_from_points(
    pred_points: torch.Tensor,
    target_points: torch.Tensor,
    grid_size: int = 200,
    bev_range: float = 100.0,
) -> torch.Tensor:
    """
    Compute IoU between two sets of boundary points by rasterizing to a BEV grid
    
    This implements proper rasterization-based IoU by:
    1. Converting boundary points to pixel coordinates
    2. Rasterizing each boundary as a filled polygon
    3. Computing intersection and union
    4. Calculating IoU = intersection / union
    
    Args:
        pred_points: [N, K, 3] predicted boundary points in BEV coordinates (meters, XYZ)
        target_points: [N, K, 3] target boundary points in BEV coordinates (meters, XYZ)
        grid_size: Size of rasterization grid (e.g., 200x200)
        bev_range: BEV range in meters (e.g., [-50, 50] = 100m)
    
    Returns:
        iou: [N] IoU for each sample
    """
    N, K, D = pred_points.shape
    device = pred_points.device
    
    # Use only XY coordinates for IoU
    pred_xy = pred_points[..., :2]  # [N, K, 2]
    target_xy = target_points[..., :2]  # [N, K, 2]
    
    # Convert from BEV coordinates (meters) to pixel coordinates [0, grid_size-1]
    # BEV range: [-bev_range/2, bev_range/2] -> [0, grid_size-1]
    def coords_to_pixels(points):
        # Normalize to [0, 1]
        normalized = (points + bev_range / 2.0) / bev_range
        # Scale to pixel coordinates
        pixels = normalized * (grid_size - 1)
        return pixels.clamp(0, grid_size - 1)
    
    pred_pixels = coords_to_pixels(pred_xy)  # [N, K, 2]
    target_pixels = coords_to_pixels(target_xy)  # [N, K, 2]
    
    # Rasterize boundaries to grid
    # We'll use a simple filled polygon rasterization
    ious = []
    
    for i in range(N):
        # Create grids for pred and target
        pred_grid = torch.zeros(grid_size, grid_size, device=device, dtype=torch.float32)
        target_grid = torch.zeros(grid_size, grid_size, device=device, dtype=torch.float32)
        
        # Rasterize predicted boundary
        pred_grid = rasterize_polygon(pred_pixels[i], grid_size, pred_grid)
        
        # Rasterize target boundary
        target_grid = rasterize_polygon(target_pixels[i], grid_size, target_grid)
        
        # Compute IoU
        intersection = (pred_grid * target_grid).sum()
        union = (pred_grid + target_grid).clamp(max=1.0).sum()
        
        if union > 0:
            iou = intersection / union
        else:
            iou = torch.tensor(0.0, device=device)
        
        ious.append(iou)
    
    return torch.stack(ious)


def rasterize_polygon(points: torch.Tensor, grid_size: int, grid: torch.Tensor) -> torch.Tensor:
    """
    Rasterize a polygon defined by points onto a grid
    
    Uses a scanline algorithm to fill the polygon.
    
    Args:
        points: [K, 2] polygon vertices in pixel coordinates
        grid_size: Size of the grid
        grid: [grid_size, grid_size] grid to rasterize onto
    
    Returns:
        grid: [grid_size, grid_size] with polygon rasterized (1 inside, 0 outside)
    """
    K = points.shape[0]
    device = points.device
    
    # Draw edges (line rasterization)
    for k in range(K):
        p1 = points[k]
        p2 = points[(k + 1) % K]
        grid = draw_line(p1, p2, grid)
    
    # Fill interior using scanline algorithm
    # For each row, find intersections and fill between pairs
    for y in range(grid_size):
        # Find x coordinates where polygon boundary crosses this row
        intersections = []
        
        for k in range(K):
            p1 = points[k]
            p2 = points[(k + 1) % K]
            
            y1, y2 = p1[1], p2[1]
            x1, x2 = p1[0], p2[0]
            
            # Check if edge crosses this scanline
            if (y1 <= y < y2) or (y2 <= y < y1):
                # Compute intersection x coordinate
                if abs(y2 - y1) > 1e-6:
                    t = (y - y1) / (y2 - y1)
                    x = x1 + t * (x2 - x1)
                    intersections.append(x)
        
        # Sort intersections
        if len(intersections) >= 2:
            intersections = sorted(intersections)
            
            # Fill between pairs of intersections
            for j in range(0, len(intersections) - 1, 2):
                x_start = int(intersections[j].item())
                x_end = int(intersections[j + 1].item())
                x_start = max(0, min(x_start, grid_size - 1))
                x_end = max(0, min(x_end, grid_size - 1))
                
                if x_start <= x_end:
                    grid[y, x_start:x_end+1] = 1.0
    
    return grid


def draw_line(p1: torch.Tensor, p2: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """
    Draw a line on the grid using Bresenham's algorithm
    
    Args:
        p1: [2] start point (x, y)
        p2: [2] end point (x, y)
        grid: [H, W] grid to draw on
    
    Returns:
        grid: [H, W] with line drawn
    """
    x1, y1 = int(p1[0].item()), int(p1[1].item())
    x2, y2 = int(p2[0].item()), int(p2[1].item())
    
    grid_size = grid.shape[0]
    
    # Bresenham's line algorithm
    dx = abs(x2 - x1)
    dy = abs(y2 - y1)
    sx = 1 if x1 < x2 else -1
    sy = 1 if y1 < y2 else -1
    err = dx - dy
    
    while True:
        # Plot point if within bounds
        if 0 <= x1 < grid_size and 0 <= y1 < grid_size:
            grid[y1, x1] = 1.0
        
        if x1 == x2 and y1 == y2:
            break
        
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x1 += sx
        if e2 < dx:
            err += dx
            y1 += sy
    
    return grid


