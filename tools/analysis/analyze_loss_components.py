#!/usr/bin/env python3
"""


Loss Component Analysis Tool

Analyzes individual loss components during training to identify:
1. Which loss terms dominate
2. Gradient flow to different modules
3. Hungarian matcher effectiveness
4. Loss balance issues

Usage (from bevformer_map/ directory):
    python tools/analysis/analyze_loss_components.py --data_path /path/to/data.json --checkpoint /path/to/checkpoint.pth
"""

import sys
import os
# Add working directory (bevformer_map/) to path when running as script
sys.path.insert(0, os.getcwd())

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import argparse
from pathlib import Path
from collections import defaultdict
from torch.utils.data import DataLoader

from data.dataset import BEVMapDataset, collate_fn
from data.transforms import BEVMapTransforms
from models.bevformer_map_model import BEVFormerMapPredictor
from losses.map_loss import MapReconstructionLoss


def analyze_loss_components(loss_fn, predictions, targets):
    """
    Break down loss into individual components
    
    Returns:
        dict with individual loss values
    """
    # Get matched indices
    matched_indices = loss_fn.matcher(predictions, targets)
    
    # Compute individual losses
    loss_dict = {}
    
    # Geometric loss
    geom_loss = 0
    subtype_loss = 0
    turn_loss = 0
    speed_loss = 0
    
    batch_size = predictions['boundary_points'].shape[0]
    
    for b in range(batch_size):
        pred_indices, gt_indices = matched_indices[b]
        
        if len(pred_indices) == 0:
            continue
        
        # Boundary loss
        pred_boundaries = predictions['boundary_points'][b, pred_indices]  # [N_match, 40, 2]
        gt_boundaries = targets['boundary_points'][b, gt_indices]  # [N_match, 40, 2]
        geom_loss += nn.functional.smooth_l1_loss(pred_boundaries, gt_boundaries, reduction='mean')
        
        # Subtype loss
        pred_subtypes = predictions['subtype_logits'][b, pred_indices]  # [N_match, num_classes]
        gt_subtypes = targets['subtypes'][b, gt_indices]  # [N_match]
        subtype_loss += nn.functional.cross_entropy(pred_subtypes, gt_subtypes, reduction='mean')
        
        # Turn direction loss
        pred_turns = predictions['turn_logits'][b, pred_indices]  # [N_match, 3]
        gt_turns = targets['turn_directions'][b, gt_indices]  # [N_match]
        turn_loss += nn.functional.cross_entropy(pred_turns, gt_turns, reduction='mean')
        
        # Speed limit loss
        pred_speeds = predictions['speed_limits'][b, pred_indices]  # [N_match]
        gt_speeds = targets['speed_limits'][b, gt_indices]  # [N_match]
        speed_loss += nn.functional.l1_loss(pred_speeds, gt_speeds, reduction='mean')
    
    # Average over batch
    geom_loss /= batch_size
    subtype_loss /= batch_size
    turn_loss /= batch_size
    speed_loss /= batch_size
    
    loss_dict['geometric'] = geom_loss.item()
    loss_dict['subtype'] = subtype_loss.item()
    loss_dict['turn'] = turn_loss.item()
    loss_dict['speed'] = speed_loss.item()
    
    # Weighted total
    loss_dict['total'] = (
        geom_loss * loss_fn.weight_geom +
        subtype_loss * loss_fn.weight_subtype +
        turn_loss * loss_fn.weight_turn +
        speed_loss * loss_fn.weight_speed
    ).item()
    
    return loss_dict, matched_indices


def analyze_hungarian_matcher(matched_indices, predictions, targets):
    """Analyze Hungarian matcher statistics"""
    stats = {
        'num_predictions': [],
        'num_targets': [],
        'num_matched': [],
        'match_rate': []
    }
    
    batch_size = predictions['boundary_points'].shape[0]
    
    for b in range(batch_size):
        pred_indices, gt_indices = matched_indices[b]
        
        # Count valid predictions and targets
        pred_mask = predictions['element_mask'][b] > 0.5
        gt_mask = targets['element_mask'][b]
        
        num_pred = pred_mask.sum().item()
        num_gt = gt_mask.sum().item()
        num_matched = len(pred_indices)
        
        stats['num_predictions'].append(num_pred)
        stats['num_targets'].append(num_gt)
        stats['num_matched'].append(num_matched)
        
        if num_gt > 0:
            stats['match_rate'].append(num_matched / num_gt)
        else:
            stats['match_rate'].append(0.0)
    
    # Compute averages
    return {
        'avg_predictions': np.mean(stats['num_predictions']),
        'avg_targets': np.mean(stats['num_targets']),
        'avg_matched': np.mean(stats['num_matched']),
        'avg_match_rate': np.mean(stats['match_rate'])
    }


def compute_gradient_norms(model):
    """Compute gradient norms for different modules"""
    grad_norms = {}
    
    for name, module in model.named_children():
        total_norm = 0.0
        num_params = 0
        
        for param in module.parameters():
            if param.grad is not None:
                param_norm = param.grad.data.norm(2).item()
                total_norm += param_norm ** 2
                num_params += 1
        
        if num_params > 0:
            total_norm = total_norm ** 0.5
            grad_norms[name] = total_norm
    
    return grad_norms


def visualize_loss_breakdown(loss_history, save_path):
    """Visualize loss component breakdown over iterations"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot individual losses
    ax = axes[0, 0]
    for key in ['geometric', 'subtype', 'turn', 'speed']:
        values = [loss[key] for loss in loss_history]
        ax.plot(values, label=key.capitalize())
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Loss Value')
    ax.set_title('Individual Loss Components')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot total loss
    ax = axes[0, 1]
    total_losses = [loss['total'] for loss in loss_history]
    ax.plot(total_losses, 'k-', linewidth=2)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Total Loss')
    ax.set_title('Total Weighted Loss')
    ax.grid(True, alpha=0.3)
    
    # Plot loss proportions
    ax = axes[1, 0]
    keys = ['geometric', 'subtype', 'turn', 'speed']
    avg_losses = {k: np.mean([loss[k] for loss in loss_history]) for k in keys}
    ax.bar(keys, [avg_losses[k] for k in keys])
    ax.set_ylabel('Average Loss Value')
    ax.set_title('Average Loss Component Values')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Plot weighted contributions
    ax = axes[1, 1]
    weights = {'geometric': 5.0, 'subtype': 2.0, 'turn': 1.0, 'speed': 1.0}
    weighted_losses = {k: avg_losses[k] * weights[k] for k in keys}
    ax.bar(keys, [weighted_losses[k] for k in keys])
    ax.set_ylabel('Weighted Loss Contribution')
    ax.set_title('Weighted Loss Contributions to Total')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def visualize_matcher_stats(matcher_history, save_path):
    """Visualize Hungarian matcher statistics"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot number of predictions
    ax = axes[0, 0]
    values = [stats['avg_predictions'] for stats in matcher_history]
    ax.plot(values, 'b-')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Number of Predictions')
    ax.set_title('Average Predictions per Sample')
    ax.grid(True, alpha=0.3)
    
    # Plot number of targets
    ax = axes[0, 1]
    values = [stats['avg_targets'] for stats in matcher_history]
    ax.plot(values, 'g-')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Number of Targets')
    ax.set_title('Average GT Elements per Sample')
    ax.grid(True, alpha=0.3)
    
    # Plot number matched
    ax = axes[1, 0]
    values = [stats['avg_matched'] for stats in matcher_history]
    ax.plot(values, 'r-')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Number Matched')
    ax.set_title('Average Matched Elements per Sample')
    ax.grid(True, alpha=0.3)
    
    # Plot match rate
    ax = axes[1, 1]
    values = [stats['avg_match_rate'] for stats in matcher_history]
    ax.plot(values, 'purple')
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Match Rate')
    ax.set_title('Average Match Rate (Matched / GT)')
    ax.axhline(y=1.0, color='k', linestyle='--', alpha=0.3, label='Perfect Match')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def main():
    parser = argparse.ArgumentParser(description='Analyze loss components')
    parser.add_argument('--data_path', type=str,
                        default='/media/ukenryu/external_ssd/map_extract_learn/extracted_data.json',
                        help='Path to extracted_data.json')
    parser.add_argument('--checkpoint', type=str, default=None, help='Model checkpoint (optional)')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--num_batches', type=int, default=20, help='Number of batches to analyze')
    parser.add_argument('--output_dir', type=str, default='debug_output', help='Output directory')
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    print("="*80)
    print("Loss Component Analysis")
    print("="*80)
    
    # Load dataset
    print(f"\n1. Loading dataset...")
    dataset = BEVMapDataset(
        data_json_path=args.data_path,
        transform=BEVMapTransforms(training=True),
        training=True
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0
    )
    
    print(f"   Dataset: {len(dataset)} samples")
    print(f"   Batch size: {args.batch_size}")
    
    # Initialize model
    print(f"\n2. Initializing model...")
    
    if args.checkpoint:
        print(f"   Loading checkpoint: {args.checkpoint}")
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        
        # Extract config from checkpoint
        if 'model_config' in checkpoint:
            config = checkpoint['model_config']
            print(f"   Using config from checkpoint:")
            for k, v in config.items():
                print(f"     {k}: {v}")
        else:
            # Fallback to args
            print(f"   Warning: No model_config in checkpoint, using defaults")
            args_dict = checkpoint.get('args', {})
            config = {
                'backbone': args_dict.get('backbone', 'resnet18'),
                'pretrained_backbone': args_dict.get('pretrained', True),
                'bev_h': args_dict.get('bev_h', 200),
                'bev_w': args_dict.get('bev_w', 200),
                'bev_range': (-args_dict.get('bev_range', 50.0), args_dict.get('bev_range', 50.0)),
                'embed_dim': args_dict.get('embed_dim', 256),
                'num_map_queries': args_dict.get('num_queries', 100),
                'decoder_num_layers': args_dict.get('decoder_layers', 6),
            }
        
        model = BEVFormerMapPredictor(**config)
        # Filter out deprecated spatial_cross_attention keys
        state_dict = {k: v for k, v in checkpoint['model_state_dict'].items() 
                      if 'spatial_cross_attention' not in k}
        model.load_state_dict(state_dict, strict=False)
        
        # Also extract loss weights from checkpoint if available
        loss_weights = {
            'weight_geom': checkpoint.get('args', {}).get('weight_geom', 5.0),
            'weight_subtype': checkpoint.get('args', {}).get('weight_subtype', 2.0),
            'weight_turn': checkpoint.get('args', {}).get('weight_turn', 1.0),
            'weight_speed': checkpoint.get('args', {}).get('weight_speed', 1.0),
            'weight_confidence': checkpoint.get('args', {}).get('weight_confidence', 2.0),
        }
    else:
        print(f"   No checkpoint provided, using default config")
        model = BEVFormerMapPredictor(
            backbone='resnet18',
            pretrained_backbone=True,
            bev_h=200,
            bev_w=200,
            bev_range=(-50.0, 50.0),
            embed_dim=256,
            num_map_queries=100
        )
        loss_weights = {
            'weight_geom': 5.0,
            'weight_subtype': 2.0,
            'weight_turn': 1.0,
            'weight_speed': 1.0,
            'weight_confidence': 2.0,
        }
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.train()  # Set to train mode to compute gradients
    
    # Initialize loss function with weights from checkpoint
    print(f"   Using loss weights: {loss_weights}")
    loss_fn = MapReconstructionLoss(**loss_weights)
    
    # Initialize optimizer for gradient computation
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    
    # Analyze batches
    print(f"\n3. Analyzing {args.num_batches} batches...")
    loss_history = []
    matcher_history = []
    grad_norm_history = []
    
    for batch_idx, batch in enumerate(dataloader):
        if batch_idx >= args.num_batches:
            break
        
        print(f"   Batch {batch_idx + 1}/{args.num_batches}...", end=' ')
        
        # Move to device
        images = batch['images'].to(device)
        camera_intrinsics = batch['camera_intrinsics'].to(device)
        camera_extrinsics = batch['camera_extrinsics'].to(device)
        targets = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                  for k, v in batch['map_elements'].items()}
        
        # Forward pass
        optimizer.zero_grad()
        predictions = model(images, camera_intrinsics, camera_extrinsics)
        
        # Compute loss components
        loss_dict, matched_indices = analyze_loss_components(loss_fn, predictions, targets)
        loss_history.append(loss_dict)
        
        # Analyze matcher
        matcher_stats = analyze_hungarian_matcher(matched_indices, predictions, targets)
        matcher_history.append(matcher_stats)
        
        # Compute gradients
        total_loss = torch.tensor(loss_dict['total'], requires_grad=True, device=device)
        total_loss.backward()
        
        # Compute gradient norms
        grad_norms = compute_gradient_norms(model)
        grad_norm_history.append(grad_norms)
        
        print(f"Loss: {loss_dict['total']:.2f}, Matched: {matcher_stats['avg_matched']:.1f}/{matcher_stats['avg_targets']:.1f}")
    
    # Generate visualizations
    print(f"\n4. Generating visualizations...")
    visualize_loss_breakdown(loss_history, output_dir / 'loss_breakdown.png')
    visualize_matcher_stats(matcher_history, output_dir / 'matcher_stats.png')
    
    # Print summary statistics
    print(f"\n{'='*80}")
    print("Analysis Summary")
    print("="*80)
    
    print("\nAverage Loss Components:")
    avg_losses = {k: np.mean([loss[k] for loss in loss_history]) for k in loss_history[0].keys()}
    for key, value in avg_losses.items():
        print(f"  {key:12s}: {value:8.4f}")
    
    print("\nLoss Component Ratios (relative to geometric):")
    geom_loss = avg_losses['geometric']
    for key in ['subtype', 'turn', 'speed']:
        ratio = avg_losses[key] / geom_loss if geom_loss > 0 else 0
        print(f"  {key:12s}: {ratio:8.4f}x")
    
    print("\nWeighted Contributions to Total Loss:")
    weights = {'geometric': 5.0, 'subtype': 2.0, 'turn': 1.0, 'speed': 1.0}
    total_weighted = sum(avg_losses[k] * weights[k] for k in weights.keys())
    for key in weights.keys():
        contribution = (avg_losses[key] * weights[key]) / total_weighted * 100
        print(f"  {key:12s}: {contribution:6.2f}%")
    
    print("\nHungarian Matcher Statistics:")
    avg_matcher = {k: np.mean([stats[k] for stats in matcher_history]) for k in matcher_history[0].keys()}
    print(f"  Avg predictions: {avg_matcher['avg_predictions']:.2f}")
    print(f"  Avg GT elements: {avg_matcher['avg_targets']:.2f}")
    print(f"  Avg matched:     {avg_matcher['avg_matched']:.2f}")
    print(f"  Avg match rate:  {avg_matcher['avg_match_rate']:.2%}")
    
    print("\nGradient Norms (average):")
    avg_grad_norms = {}
    for key in grad_norm_history[0].keys():
        avg_grad_norms[key] = np.mean([gn[key] for gn in grad_norm_history])
    for key, value in sorted(avg_grad_norms.items(), key=lambda x: x[1], reverse=True):
        print(f"  {key:30s}: {value:10.6f}")
    
    print(f"\n{'='*80}")
    print(f"Output directory: {output_dir.absolute()}")
    print("="*80)
    
    # Diagnostic recommendations
    print("\nDiagnostic Recommendations:")
    
    if avg_losses['geometric'] > 100:
        print("  ⚠️  Geometric loss is very high (>100). Consider:")
        print("      - Reducing geometric loss weight")
        print("      - Checking coordinate system alignment")
        print("      - Verifying GT map elements are in correct frame")
    
    if avg_matcher['avg_match_rate'] < 0.5:
        print("  ⚠️  Match rate is low (<50%). Consider:")
        print("      - Checking if predictions are in reasonable locations")
        print("      - Adjusting matcher cost weights")
        print("      - Verifying model is producing valid outputs")
    
    if avg_grad_norms.get('backbone', 0) < 0.001:
        print("  ⚠️  Backbone gradients are very small. Consider:")
        print("      - Checking if backbone is frozen")
        print("      - Increasing learning rate")
        print("      - Verifying gradient flow through SCA")


if __name__ == '__main__':
    main()

