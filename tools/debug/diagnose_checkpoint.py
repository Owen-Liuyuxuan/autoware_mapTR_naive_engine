"""Diagnostic tools for analyzing model checkpoints"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple
from scipy.stats import entropy


def analyze_predictions(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    num_samples: int = 50,
) -> Dict:
    """
    Check if predictions are reasonable or degenerate
    
    Args:
        model: BEVFormer model
        dataloader: Data loader
        device: Device
        num_samples: Number of samples to analyze
    
    Returns:
        Dict with prediction statistics
    """
    model.eval()
    
    all_boundary_points = []
    all_subtype_logits = []
    all_turn_logits = []
    all_speed_limits = []
    
    with torch.no_grad():
        for idx, batch in enumerate(dataloader):
            if idx >= num_samples:
                break
            
            images = batch['images'].to(device)
            camera_intrinsics = batch['camera_intrinsics'].to(device)
            camera_extrinsics = batch['camera_extrinsics'].to(device)
            
            predictions = model(images, camera_intrinsics, camera_extrinsics)
            
            all_boundary_points.append(predictions['boundary_points'].cpu())
            all_subtype_logits.append(predictions['subtypes_logits'].cpu())
            all_turn_logits.append(predictions['turn_directions_logits'].cpu())
            all_speed_limits.append(predictions['speed_limits'].cpu())
    
    # Concatenate all predictions
    boundary_points = torch.cat(all_boundary_points, dim=0)  # [N, num_queries, 40, 3]
    subtype_logits = torch.cat(all_subtype_logits, dim=0)    # [N, num_queries, num_classes]
    turn_logits = torch.cat(all_turn_logits, dim=0)          # [N, num_queries, 3]
    speed_limits = torch.cat(all_speed_limits, dim=0)        # [N, num_queries]
    
    # Analyze boundary points
    boundary_stats = {
        'mean': boundary_points.mean(dim=(0, 1, 2)).tolist(),  # [3] - XYZ
        'std': boundary_points.std(dim=(0, 1, 2)).tolist(),
        'min': boundary_points.min().item(),
        'max': boundary_points.max().item(),
        'range_x': (boundary_points[..., 0].min().item(), boundary_points[..., 0].max().item()),
        'range_y': (boundary_points[..., 1].min().item(), boundary_points[..., 1].max().item()),
        'range_z': (boundary_points[..., 2].min().item(), boundary_points[..., 2].max().item()),
    }
    
    # Check for degenerate predictions (all points at same location)
    boundary_variance = boundary_points.var(dim=2).mean().item()  # Variance across 40 points
    boundary_stats['point_variance'] = boundary_variance
    boundary_stats['is_degenerate'] = boundary_variance < 0.01
    
    # Analyze subtype logits
    subtype_probs = torch.softmax(subtype_logits, dim=-1)
    subtype_entropy = entropy(subtype_probs.numpy(), axis=-1).mean()
    subtype_stats = {
        'entropy': float(subtype_entropy),
        'max_prob_mean': subtype_probs.max(dim=-1)[0].mean().item(),
        'is_confident': subtype_probs.max(dim=-1)[0].mean().item() > 0.8,
        'is_uniform': subtype_entropy > 2.0,  # High entropy = uniform distribution
    }
    
    # Analyze turn direction logits
    turn_probs = torch.softmax(turn_logits, dim=-1)
    turn_entropy = entropy(turn_probs.numpy(), axis=-1).mean()
    turn_stats = {
        'entropy': float(turn_entropy),
        'max_prob_mean': turn_probs.max(dim=-1)[0].mean().item(),
        'is_confident': turn_probs.max(dim=-1)[0].mean().item() > 0.8,
    }
    
    # Analyze speed limits
    speed_stats = {
        'mean': speed_limits.mean().item(),
        'std': speed_limits.std().item(),
        'min': speed_limits.min().item(),
        'max': speed_limits.max().item(),
    }
    
    # Analyze query utilization
    # A query is "active" if its predictions are significantly different from others
    query_variance = boundary_points.var(dim=0).mean(dim=(1, 2))  # [num_queries]
    active_queries = (query_variance > 0.1).sum().item()
    total_queries = query_variance.shape[0]
    
    query_stats = {
        'total_queries': total_queries,
        'active_queries': active_queries,
        'utilization': active_queries / total_queries,
        'variance_per_query': query_variance.tolist(),
    }
    
    return {
        'boundary_points': boundary_stats,
        'subtypes': subtype_stats,
        'turn_directions': turn_stats,
        'speed_limits': speed_stats,
        'query_utilization': query_stats,
    }


def analyze_loss_components(
    model: nn.Module,
    criterion: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    num_samples: int = 50,
) -> Dict:
    """
    Compute detailed loss statistics
    
    Args:
        model: BEVFormer model
        criterion: Loss function
        dataloader: Data loader
        device: Device
        num_samples: Number of samples to analyze
    
    Returns:
        Dict with loss statistics
    """
    model.eval()
    
    loss_components = {
        'loss_geom': [],
        'loss_subtype': [],
        'loss_turn': [],
        'loss_speed': [],
        'loss': [],
    }
    
    with torch.no_grad():
        for idx, batch in enumerate(dataloader):
            if idx >= num_samples:
                break
            
            images = batch['images'].to(device)
            camera_intrinsics = batch['camera_intrinsics'].to(device)
            camera_extrinsics = batch['camera_extrinsics'].to(device)
            map_elements = {k: v.to(device) for k, v in batch['map_elements'].items()}
            
            predictions = model(images, camera_intrinsics, camera_extrinsics)
            losses = criterion(predictions, map_elements)
            
            for key in loss_components.keys():
                loss_components[key].append(losses[key].item())
    
    # Compute statistics
    stats = {}
    for key, values in loss_components.items():
        values_array = np.array(values)
        stats[key] = {
            'mean': float(values_array.mean()),
            'std': float(values_array.std()),
            'min': float(values_array.min()),
            'max': float(values_array.max()),
            'median': float(np.median(values_array)),
        }
    
    # Compute loss ratios
    total_loss_mean = stats['loss']['mean']
    loss_ratios = {}
    for key in ['loss_geom', 'loss_subtype', 'loss_turn', 'loss_speed']:
        loss_ratios[key] = stats[key]['mean'] / total_loss_mean if total_loss_mean > 0 else 0.0
    
    stats['loss_ratios'] = loss_ratios
    
    return stats


def check_gradient_flow(
    model: nn.Module,
    criterion: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
) -> Dict:
    """
    Verify gradients flow to all parameters
    
    Args:
        model: BEVFormer model
        criterion: Loss function
        dataloader: Data loader
        device: Device
    
    Returns:
        Dict with gradient flow information
    """
    model.train()  # Enable training mode for gradient computation
    
    # Clear CUDA cache
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    
    # Get one batch (use only first sample to save memory)
    batch = next(iter(dataloader))
    
    # Use only first sample
    images = batch['images'][:1].to(device)
    camera_intrinsics = batch['camera_intrinsics'][:1].to(device)
    camera_extrinsics = batch['camera_extrinsics'][:1].to(device)
    map_elements = {k: v[:1].to(device) for k, v in batch['map_elements'].items()}
    
    # Forward pass
    model.zero_grad()
    predictions = model(images, camera_intrinsics, camera_extrinsics)
    losses = criterion(predictions, map_elements)
    loss = losses['loss']
    
    # Backward pass
    loss.backward()
    
    # Clear intermediate tensors
    del predictions, losses, loss, images, camera_intrinsics, camera_extrinsics, map_elements
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    
    # Analyze gradients
    gradient_stats = {}
    zero_grad_params = []
    param_stats = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        
        param_norm = param.norm().item()
        
        if param.grad is None:
            zero_grad_params.append(name)
            grad_norm = 0.0
            update_ratio = 0.0
        else:
            grad_norm = param.grad.norm().item()
            update_ratio = grad_norm / param_norm if param_norm > 0 else 0.0
        
        param_stats.append({
            'name': name,
            'param_norm': param_norm,
            'grad_norm': grad_norm,
            'update_ratio': update_ratio,
            'shape': list(param.shape),
            'numel': param.numel(),
        })
    
    # Group by module
    module_stats = {}
    for stat in param_stats:
        module_name = stat['name'].split('.')[0]
        if module_name not in module_stats:
            module_stats[module_name] = {
                'total_params': 0,
                'total_grad_norm': 0.0,
                'total_param_norm': 0.0,
                'num_tensors': 0,
            }
        
        module_stats[module_name]['total_params'] += stat['numel']
        module_stats[module_name]['total_grad_norm'] += stat['grad_norm'] ** 2
        module_stats[module_name]['total_param_norm'] += stat['param_norm'] ** 2
        module_stats[module_name]['num_tensors'] += 1
    
    # Compute module-level statistics
    for module_name in module_stats:
        module_stats[module_name]['total_grad_norm'] = module_stats[module_name]['total_grad_norm'] ** 0.5
        module_stats[module_name]['total_param_norm'] = module_stats[module_name]['total_param_norm'] ** 0.5
        param_norm = module_stats[module_name]['total_param_norm']
        grad_norm = module_stats[module_name]['total_grad_norm']
        module_stats[module_name]['update_ratio'] = grad_norm / param_norm if param_norm > 0 else 0.0
    
    gradient_stats = {
        'zero_grad_params': zero_grad_params,
        'num_zero_grad_params': len(zero_grad_params),
        'total_params': len(param_stats),
        'param_stats': param_stats,
        'module_stats': module_stats,
    }
    
    model.eval()  # Return to eval mode
    
    return gradient_stats


def analyze_matching(
    model: nn.Module,
    criterion: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    num_samples: int = 50,
) -> Dict:
    """
    Analyze Hungarian matcher behavior
    
    Args:
        model: BEVFormer model
        criterion: Loss function with matcher
        dataloader: Data loader
        device: Device
        num_samples: Number of samples to analyze
    
    Returns:
        Dict with matching statistics
    """
    model.eval()
    
    num_matched_per_sample = []
    query_match_counts = None
    
    with torch.no_grad():
        for idx, batch in enumerate(dataloader):
            if idx >= num_samples:
                break
            
            images = batch['images'].to(device)
            camera_intrinsics = batch['camera_intrinsics'].to(device)
            camera_extrinsics = batch['camera_extrinsics'].to(device)
            map_elements = {k: v.to(device) for k, v in batch['map_elements'].items()}
            
            predictions = model(images, camera_intrinsics, camera_extrinsics)
            
            # Get matching indices
            indices = criterion.matcher(predictions, map_elements)
            
            # Count matches per sample
            for batch_idx, (pred_idx, target_idx) in enumerate(indices):
                num_matched = len(pred_idx)
                num_matched_per_sample.append(num_matched)
                
                # Track which queries are matched
                if query_match_counts is None:
                    num_queries = predictions['boundary_points'].shape[1]
                    query_match_counts = torch.zeros(num_queries, dtype=torch.long)
                
                for qi in pred_idx:
                    query_match_counts[qi.item()] += 1
    
    # Compute statistics
    num_matched_array = np.array(num_matched_per_sample)
    matching_stats = {
        'matches_per_sample': {
            'mean': float(num_matched_array.mean()),
            'std': float(num_matched_array.std()),
            'min': int(num_matched_array.min()),
            'max': int(num_matched_array.max()),
        },
        'query_utilization': {
            'total_queries': int(query_match_counts.shape[0]),
            'matched_queries': int((query_match_counts > 0).sum().item()),
            'never_matched_queries': int((query_match_counts == 0).sum().item()),
            'match_counts': query_match_counts.tolist(),
        },
    }
    
    return matching_stats

