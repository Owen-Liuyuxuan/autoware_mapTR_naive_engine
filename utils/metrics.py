"""Evaluation metrics for map reconstruction"""

import torch
import numpy as np
from typing import Dict, Tuple


def compute_chamfer_distance(
    pred_points: torch.Tensor,
    target_points: torch.Tensor,
) -> torch.Tensor:
    """
    Compute Chamfer distance between predicted and target boundary points
    
    Args:
        pred_points: [B, N, K, 3] predicted boundary points (XYZ)
        target_points: [B, M, K, 3] target boundary points (XYZ)
    
    Returns:
        chamfer_dist: [B] Chamfer distance for each batch (using XY only)
    """
    B, N, K, D = pred_points.shape
    M = target_points.shape[1]
    
    # Use only XY coordinates for distance calculation
    pred_xy = pred_points[..., :2]  # [B, N, K, 2]
    target_xy = target_points[..., :2]  # [B, M, K, 2]
    
    # Flatten points
    pred_flat = pred_xy.reshape(B, N * K, 2)  # [B, N*K, 2]
    target_flat = target_xy.reshape(B, M * K, 2)  # [B, M*K, 2]
    
    # Compute pairwise distances
    dist = torch.cdist(pred_flat, target_flat, p=2)  # [B, N*K, M*K]
    
    # Chamfer distance = mean of min distances in both directions
    min_pred_to_target = dist.min(dim=2)[0].mean(dim=1)  # [B]
    min_target_to_pred = dist.min(dim=1)[0].mean(dim=1)  # [B]
    
    chamfer_dist = (min_pred_to_target + min_target_to_pred) / 2.0
    
    return chamfer_dist


def compute_boundary_iou(
    pred_points: torch.Tensor,
    target_points: torch.Tensor,
    grid_size: int = 200,
    bev_range: float = 100.0,
) -> torch.Tensor:
    """
    Compute IoU between predicted and target boundaries by rasterizing to BEV grid
    
    This is the proper rasterization-based IoU metric.
    
    Args:
        pred_points: [B, N, K, 3] predicted boundary points in meters (XYZ)
        target_points: [B, M, K, 3] target boundary points in meters (XYZ)
        grid_size: Rasterization grid size
        bev_range: BEV range in meters
    
    Returns:
        iou: [B] mean IoU for each batch
    """
    from ..losses.hungarian_matcher import compute_iou_from_points
    
    B, N, K, D = pred_points.shape
    M = target_points.shape[1]
    
    # Use only XY for IoU computation
    pred_xy = pred_points[..., :2]  # [B, N, K, 2]
    target_xy = target_points[..., :2]  # [B, M, K, 2]
    
    ious = []
    
    for b in range(B):
        # Compute pairwise IoU between all pred and target boundaries
        iou_matrix = torch.zeros(N, M, device=pred_points.device)
        
        for i in range(N):
            for j in range(M):
                # Compute IoU between pred[i] and target[j]
                pred_i = pred_xy[b, i:i+1]  # [1, K, 2]
                target_j = target_xy[b, j:j+1]  # [1, K, 2]
                iou_matrix[i, j] = compute_iou_from_points(
                    pred_i, target_j, grid_size, bev_range
                )[0]
        
        # Take max IoU for each prediction (best match)
        if N > 0 and M > 0:
            mean_iou = iou_matrix.max(dim=1)[0].mean()
        else:
            mean_iou = torch.tensor(0.0, device=pred_points.device)
        
        ious.append(mean_iou)
    
    return torch.stack(ious)


def compute_boundary_accuracy(
    pred_points: torch.Tensor,
    target_points: torch.Tensor,
    threshold: float = 2.0,  # meters
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute precision, recall, F1 for boundary prediction
    
    A prediction is considered correct if its Chamfer distance to any target
    is below threshold.
    
    Args:
        pred_points: [B, N, K, 3] predicted boundaries (XYZ)
        target_points: [B, M, K, 3] target boundaries (XYZ)
        threshold: Distance threshold in meters
    
    Returns:
        precision: [B] precision for each batch
        recall: [B] recall for each batch
        f1: [B] F1 score for each batch
    """
    B, N, K, D = pred_points.shape
    M = target_points.shape[1]
    
    # Use only XY for distance calculation
    pred_xy = pred_points[..., :2]  # [B, N, K, 2]
    target_xy = target_points[..., :2]  # [B, M, K, 2]
    
    precision_list = []
    recall_list = []
    f1_list = []
    
    for b in range(B):
        # Compute pairwise Chamfer distances between each pred and each target
        pred_b = pred_xy[b]  # [N, K, 2]
        target_b = target_xy[b]  # [M, K, 2]
        
        # Compute distance matrix [N, M]
        dist_matrix = torch.zeros(N, M, device=pred_points.device)
        for i in range(N):
            for j in range(M):
                # Chamfer distance between pred i and target j
                dist_ij = torch.cdist(pred_b[i], target_b[j], p=2)  # [K, K]
                chamfer = (dist_ij.min(dim=1)[0].mean() + dist_ij.min(dim=0)[0].mean()) / 2.0
                dist_matrix[i, j] = chamfer
        
        # True positives: predictions matched to targets within threshold
        tp = (dist_matrix.min(dim=1)[0] < threshold).sum().float()
        
        # Precision = TP / (TP + FP) = TP / N
        precision = tp / N if N > 0 else torch.tensor(0.0, device=pred_points.device)
        
        # Recall = TP / (TP + FN) = TP / M
        recall = tp / M if M > 0 else torch.tensor(0.0, device=pred_points.device)
        
        # F1 = 2 * P * R / (P + R)
        if precision + recall > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = torch.tensor(0.0, device=pred_points.device)
        
        precision_list.append(precision)
        recall_list.append(recall)
        f1_list.append(f1)
    
    return torch.stack(precision_list), torch.stack(recall_list), torch.stack(f1_list)


def compute_semantic_accuracy(
    pred_subtypes: torch.Tensor,
    target_subtypes: torch.Tensor,
    pred_turns: torch.Tensor,
    target_turns: torch.Tensor,
    element_mask: torch.Tensor,
) -> Dict[str, float]:
    """
    Compute accuracy for semantic attributes
    
    Args:
        pred_subtypes: [B, N, num_classes] predicted subtype logits
        target_subtypes: [B, N] target subtypes
        pred_turns: [B, N, 3] predicted turn direction logits
        target_turns: [B, N] target turn directions
        element_mask: [B, N] valid element mask
    
    Returns:
        Dict with subtype_acc and turn_acc
    """
    # Get predictions
    pred_subtype_classes = pred_subtypes.argmax(dim=-1)  # [B, N]
    pred_turn_classes = pred_turns.argmax(dim=-1)  # [B, N]
    
    # Compute accuracy only on valid elements
    subtype_correct = (pred_subtype_classes == target_subtypes) & element_mask
    turn_correct = (pred_turn_classes == target_turns) & element_mask
    
    subtype_acc = subtype_correct.sum().float() / element_mask.sum().clamp(min=1)
    turn_acc = turn_correct.sum().float() / element_mask.sum().clamp(min=1)
    
    return {
        'subtype_acc': subtype_acc.item(),
        'turn_acc': turn_acc.item(),
    }


def compute_speed_limit_mae(
    pred_speeds: torch.Tensor,
    target_speeds: torch.Tensor,
    element_mask: torch.Tensor,
) -> float:
    """
    Compute MAE for speed limit prediction
    
    Args:
        pred_speeds: [B, N] predicted speed limits (normalized [0, 1])
        target_speeds: [B, N] target speed limits (normalized [0, 1])
        element_mask: [B, N] valid element mask
    
    Returns:
        mae: Mean absolute error
    """
    errors = torch.abs(pred_speeds - target_speeds) * element_mask
    mae = errors.sum() / element_mask.sum().clamp(min=1)
    
    return mae.item()

