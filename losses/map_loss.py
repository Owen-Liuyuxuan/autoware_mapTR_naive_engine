"""Map Reconstruction Loss with multiple objectives"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple

from .hungarian_matcher import HungarianMatcher


class MapReconstructionLoss(nn.Module):
    """
    Multi-task loss for map element reconstruction
    
    Combines:
    1. Boundary regression loss (Smooth L1)
    2. Subtype classification loss (Cross-entropy)
    3. Turn direction classification loss (Cross-entropy)
    4. Speed limit regression loss (L1)
    """
    
    def __init__(
        self,
        weight_geom: float = 2.0,  # Reduced from 5.0 - geometric loss is already large
        weight_subtype: float = 2.0,
        weight_turn: float = 2.0,  # Increased from 1.0 - turn accuracy is at random baseline
        weight_speed: float = 1.0,
        weight_conf: float = 1.0,
        conf_pos_weight: float = 5.0,  # Weight for positive samples in confidence BCE
        matcher_cost_class: float = 1.0,
        matcher_cost_geom: float = 5.0,
        matcher_cost_turn: float = 1.0,
        matcher_cost_conf: float = 0.0,  # Disabled - causes circular dependency
    ):
        """
        Args:
            weight_geom: Weight for geometric (boundary) loss
            weight_subtype: Weight for subtype classification loss
            weight_turn: Weight for turn direction classification loss
            weight_speed: Weight for speed limit regression loss
            matcher_cost_*: Costs for Hungarian matcher
        """
        super().__init__()
        
        self.weight_geom = weight_geom
        self.weight_subtype = weight_subtype
        self.weight_turn = weight_turn
        self.weight_speed = weight_speed
        self.weight_conf = weight_conf
        self.conf_pos_weight = conf_pos_weight
        
        # Hungarian matcher
        self.matcher = HungarianMatcher(
            cost_class=matcher_cost_class,
            cost_geom=matcher_cost_geom,
            cost_turn=matcher_cost_turn,
            cost_conf=matcher_cost_conf,
        )
    
    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Compute loss
        
        Args:
            predictions: Dict containing:
                - boundary_points: [B, num_queries, 40, 3]  # XYZ coordinates
                - subtypes_logits: [B, num_queries, num_classes]
                - turn_directions_logits: [B, num_queries, 3]
                - speed_limits: [B, num_queries]
            targets: Dict containing:
                - boundary_points: [B, num_targets, 40, 3]  # XYZ coordinates
                - boundary_mask: [B, num_targets, 40]
                - element_mask: [B, num_targets]
                - subtypes: [B, num_targets]
                - turn_directions: [B, num_targets]
                - speed_limits: [B, num_targets]
        
        Returns:
            Dict containing:
                - loss: Total loss
                - loss_geom: Geometric loss
                - loss_subtype: Subtype classification loss
                - loss_turn: Turn direction classification loss
                - loss_speed: Speed limit regression loss
        """
        # 1. Perform Hungarian matching
        indices = self.matcher(predictions, targets)
        
        # 2. Compute losses only on matched pairs
        loss_geom = self._compute_geometric_loss(predictions, targets, indices)
        loss_subtype = self._compute_subtype_loss(predictions, targets, indices)
        loss_turn = self._compute_turn_loss(predictions, targets, indices)
        loss_speed = self._compute_speed_loss(predictions, targets, indices)
        loss_conf = self._compute_confidence_loss(predictions, indices)
        
        # 3. Weighted combination
        total_loss = (
            self.weight_geom * loss_geom +
            self.weight_subtype * loss_subtype +
            self.weight_turn * loss_turn +
            self.weight_speed * loss_speed +
            self.weight_conf * loss_conf
        )
        
        return {
            'loss': total_loss,
            'loss_geom': loss_geom,
            'loss_subtype': loss_subtype,
            'loss_turn': loss_turn,
            'loss_speed': loss_speed,
            'loss_conf': loss_conf,
        }
    
    def _compute_geometric_loss(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        indices: List[Tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        """Compute boundary regression loss (Smooth L1) - works with 2D or 3D coordinates"""
        pred_boundaries = predictions['boundary_points']  # [B, num_queries, 40, 3] (XYZ)
        tgt_boundaries = targets['boundary_points']  # [B, num_targets, 40, 3] (XYZ)
        tgt_boundary_mask = targets['boundary_mask']  # [B, num_targets, 40]
        
        batch_size = pred_boundaries.shape[0]
        total_loss = 0.0
        num_matched = 0
        
        for batch_idx in range(batch_size):
            pred_idx, tgt_idx = indices[batch_idx]
            
            if len(pred_idx) == 0:
                continue
            
            # Get matched predictions and targets
            pred_matched = pred_boundaries[batch_idx, pred_idx]  # [num_matched, 40, 3]
            tgt_matched = tgt_boundaries[batch_idx, tgt_idx]  # [num_matched, 40, 3]
            mask_matched = tgt_boundary_mask[batch_idx, tgt_idx]  # [num_matched, 40]
            
            # Compute Smooth L1 loss with larger beta for spatial data
            # beta=5.0 means the transition from quadratic to linear happens at 5 meters
            # This reduces gradient explosion for points that are far from targets
            loss = F.smooth_l1_loss(pred_matched, tgt_matched, reduction='none', beta=5.0)  # [num_matched, 40, 3]
            
            # Apply mask and average
            loss = (loss * mask_matched.unsqueeze(-1)).sum() / (mask_matched.sum() + 1e-6)
            
            total_loss += loss
            num_matched += len(pred_idx)
        
        # Average over batch
        if num_matched > 0:
            total_loss = total_loss / batch_size
        
        return total_loss
    
    def _compute_subtype_loss(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        indices: List[Tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        """Compute subtype classification loss (Cross-entropy)"""
        pred_logits = predictions['subtypes_logits']  # [B, num_queries, num_classes]
        tgt_subtypes = targets['subtypes']  # [B, num_targets]
        
        batch_size = pred_logits.shape[0]
        total_loss = 0.0
        num_matched = 0
        
        for batch_idx in range(batch_size):
            pred_idx, tgt_idx = indices[batch_idx]
            
            if len(pred_idx) == 0:
                continue
            
            # Get matched predictions and targets
            pred_matched = pred_logits[batch_idx, pred_idx]  # [num_matched, num_classes]
            tgt_matched = tgt_subtypes[batch_idx, tgt_idx]  # [num_matched]
            
            # Compute cross-entropy loss
            loss = F.cross_entropy(pred_matched, tgt_matched)
            
            total_loss += loss
            num_matched += len(pred_idx)
        
        # Average over batch
        if num_matched > 0:
            total_loss = total_loss / batch_size
        
        return total_loss
    
    def _compute_turn_loss(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        indices: List[Tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        """Compute turn direction classification loss (Cross-entropy)"""
        pred_logits = predictions['turn_directions_logits']  # [B, num_queries, 3]
        tgt_turns = targets['turn_directions']  # [B, num_targets]
        
        batch_size = pred_logits.shape[0]
        total_loss = 0.0
        num_matched = 0
        
        for batch_idx in range(batch_size):
            pred_idx, tgt_idx = indices[batch_idx]
            
            if len(pred_idx) == 0:
                continue
            
            # Get matched predictions and targets
            pred_matched = pred_logits[batch_idx, pred_idx]  # [num_matched, 3]
            tgt_matched = tgt_turns[batch_idx, tgt_idx]  # [num_matched]
            
            # Compute cross-entropy loss
            loss = F.cross_entropy(pred_matched, tgt_matched)
            
            total_loss += loss
            num_matched += len(pred_idx)
        
        # Average over batch
        if num_matched > 0:
            total_loss = total_loss / batch_size
        
        return total_loss
    
    def _compute_speed_loss(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        indices: List[Tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        """Compute speed limit regression loss (L1)"""
        pred_speeds = predictions['speed_limits']  # [B, num_queries]
        tgt_speeds = targets['speed_limits']  # [B, num_targets]
        
        batch_size = pred_speeds.shape[0]
        total_loss = 0.0
        num_matched = 0
        
        for batch_idx in range(batch_size):
            pred_idx, tgt_idx = indices[batch_idx]
            
            if len(pred_idx) == 0:
                continue
            
            # Get matched predictions and targets
            pred_matched = pred_speeds[batch_idx, pred_idx]  # [num_matched]
            tgt_matched = tgt_speeds[batch_idx, tgt_idx]  # [num_matched]
            
            # Compute L1 loss
            loss = F.l1_loss(pred_matched, tgt_matched)
            
            total_loss += loss
            num_matched += len(pred_idx)
        
        # Average over batch
        if num_matched > 0:
            total_loss = total_loss / batch_size
        
        return total_loss

    def _compute_confidence_loss(
        self,
        predictions: Dict[str, torch.Tensor],
        indices: List[Tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        """
        Binary confidence loss over all queries (positives matched, negatives otherwise).
        
        Uses pos_weight to address class imbalance where typically ~20% are positives
        and ~80% are negatives. Without pos_weight, the model learns to predict low
        confidence everywhere.
        
        Optionally masks out "invisible" queries (those that don't project validly to
        any camera at any decoder layer) since these queries cannot learn meaningful
        features from images.
        """
        if 'confidence_logits' not in predictions:
            # Fallback for old checkpoints without logits
            if 'confidence' not in predictions:
                return torch.tensor(0.0, device=predictions['boundary_points'].device)
            pred_conf = predictions['confidence']
            B, num_queries = pred_conf.shape
            target_conf = torch.zeros_like(pred_conf)
            for b in range(B):
                pred_idx, _ = indices[b]
                if len(pred_idx) > 0:
                    target_conf[b, pred_idx] = 1.0
            loss = F.binary_cross_entropy(pred_conf, target_conf, reduction='mean')
            return loss
        
        # Use logits with pos_weight for class-balanced BCE
        pred_logits = predictions['confidence_logits']  # [B, num_queries]
        B, num_queries = pred_logits.shape
        target_conf = torch.zeros_like(pred_logits)
        
        for b in range(B):
            pred_idx, _ = indices[b]
            if len(pred_idx) > 0:
                target_conf[b, pred_idx] = 1.0
        
        # Get query valid mask if available (masks out invisible queries)
        query_valid_mask = predictions.get('query_valid_mask', None)  # [B, num_queries] or None
        
        # pos_weight gives more weight to positive samples to balance the loss
        # This encourages the model to predict higher confidence for matched queries
        pos_weight = torch.tensor([self.conf_pos_weight], device=pred_logits.device)
        
        if query_valid_mask is not None:
            # Compute loss only for visible queries (those that project to at least one camera)
            # This prevents the model from being penalized for low confidence on invisible queries
            # which cannot learn meaningful features from images anyway
            loss_unreduced = F.binary_cross_entropy_with_logits(
                pred_logits, target_conf, 
                pos_weight=pos_weight,
                reduction='none'
            )  # [B, num_queries]
            
            # Apply mask: only compute loss for visible queries
            query_valid_mask = query_valid_mask.float()
            loss = (loss_unreduced * query_valid_mask).sum() / (query_valid_mask.sum() + 1e-6)
        else:
            # Fall back to mean reduction if no mask available
            loss = F.binary_cross_entropy_with_logits(
                pred_logits, target_conf, 
                pos_weight=pos_weight,
                reduction='mean'
            )
        return loss

