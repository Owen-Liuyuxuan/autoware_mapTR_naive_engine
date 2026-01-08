"""Analyze gradient contributions from different loss components

Usage (from bevformer_map/ directory):
    python tools/analysis/analyze_gradient_contributions.py --checkpoint /path/to/checkpoint.pth --data_path /path/to/data.json
"""

import sys
import os
# Add working directory (bevformer_map/) to path when running as script
sys.path.insert(0, os.getcwd())

import torch
import torch.nn as nn
import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple
from tqdm import tqdm

from models.bevformer_map_model import build_bevformer_map_predictor
from data.dataset import BEVMapDataset, collate_fn
from data.transforms import BEVMapTransforms
from losses.map_loss import MapReconstructionLoss


def analyze_gradient_contributions(
    model: nn.Module,
    criterion: MapReconstructionLoss,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    num_batches: int = 10,
) -> Dict:
    """
    Compute gradient magnitudes for each loss component separately
    
    Args:
        model: BEVFormer model
        criterion: Loss function
        dataloader: Data loader
        device: Device to run on
        num_batches: Number of batches to analyze
    
    Returns:
        Dict with gradient analysis results
    """
    model.eval()  # Use eval mode for consistent analysis
    
    loss_names = ['loss_geom', 'loss_subtype', 'loss_turn', 'loss_speed']
    
    # Storage for results
    results = {
        'loss_values': {name: [] for name in loss_names},
        'total_grad_norms': {name: [] for name in loss_names},
        'module_grad_norms': {name: {} for name in loss_names},
    }
    
    # Module groups for analysis
    module_groups = {
        'image_backbone': [],
        'map_decoder': [],
    }
    
    # Categorize parameters by module
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        for group_name in module_groups.keys():
            if name.startswith(group_name):
                module_groups[group_name].append((name, param))
                break
    
    print(f"Analyzing gradient contributions over {num_batches} batches...")
    print(f"Module parameter counts:")
    for group_name, params in module_groups.items():
        total_params = sum(p.numel() for _, p in params)
        print(f"  {group_name}: {len(params)} tensors, {total_params:,} parameters")
    
    # Analyze each batch
    batch_iter = iter(dataloader)
    for batch_idx in tqdm(range(min(num_batches, len(dataloader))), desc="Analyzing batches"):
        try:
            batch = next(batch_iter)
        except StopIteration:
            break
        
        # Move to device
        images = batch['images'].to(device)
        camera_intrinsics = batch['camera_intrinsics'].to(device)
        camera_extrinsics = batch['camera_extrinsics'].to(device)
        map_elements = {k: v.to(device) for k, v in batch['map_elements'].items()}
        
        # Forward pass
        with torch.no_grad():
            predictions = model(images, camera_intrinsics, camera_extrinsics)
        
        # Compute all losses
        with torch.no_grad():
            losses = criterion(predictions, targets=map_elements)
        
        # Analyze each loss component
        for loss_name in loss_names:
            # Zero all gradients
            model.zero_grad()
            
            # Re-compute forward (need gradients this time)
            predictions = model(images, camera_intrinsics, camera_extrinsics)
            
            # Compute only this loss component
            losses_grad = criterion(predictions, targets=map_elements)
            loss_component = losses_grad[loss_name]
            
            # Backward pass
            loss_component.backward()
            
            # Record loss value
            results['loss_values'][loss_name].append(loss_component.item())
            
            # Compute total gradient norm
            total_grad_norm = 0.0
            for param in model.parameters():
                if param.grad is not None:
                    total_grad_norm += param.grad.norm().item() ** 2
            total_grad_norm = total_grad_norm ** 0.5
            results['total_grad_norms'][loss_name].append(total_grad_norm)
            
            # Compute per-module gradient norms
            for group_name, params in module_groups.items():
                group_grad_norm = 0.0
                for _, param in params:
                    if param.grad is not None:
                        group_grad_norm += param.grad.norm().item() ** 2
                group_grad_norm = group_grad_norm ** 0.5
                
                if group_name not in results['module_grad_norms'][loss_name]:
                    results['module_grad_norms'][loss_name][group_name] = []
                results['module_grad_norms'][loss_name][group_name].append(group_grad_norm)
    
    # Compute statistics
    summary = {
        'loss_values': {},
        'total_grad_norms': {},
        'module_grad_norms': {},
        'grad_ratios': {},
    }
    
    for loss_name in loss_names:
        # Loss statistics
        loss_vals = results['loss_values'][loss_name]
        summary['loss_values'][loss_name] = {
            'mean': sum(loss_vals) / len(loss_vals),
            'std': (sum((x - sum(loss_vals) / len(loss_vals)) ** 2 for x in loss_vals) / len(loss_vals)) ** 0.5,
            'min': min(loss_vals),
            'max': max(loss_vals),
        }
        
        # Total gradient norm statistics
        grad_norms = results['total_grad_norms'][loss_name]
        summary['total_grad_norms'][loss_name] = {
            'mean': sum(grad_norms) / len(grad_norms),
            'std': (sum((x - sum(grad_norms) / len(grad_norms)) ** 2 for x in grad_norms) / len(grad_norms)) ** 0.5,
            'min': min(grad_norms),
            'max': max(grad_norms),
        }
        
        # Per-module gradient norms
        summary['module_grad_norms'][loss_name] = {}
        for group_name, grad_norms in results['module_grad_norms'][loss_name].items():
            summary['module_grad_norms'][loss_name][group_name] = {
                'mean': sum(grad_norms) / len(grad_norms),
                'std': (sum((x - sum(grad_norms) / len(grad_norms)) ** 2 for x in grad_norms) / len(grad_norms)) ** 0.5,
            }
    
    # Compute gradient ratios (for loss weight tuning)
    total_grads = {name: summary['total_grad_norms'][name]['mean'] for name in loss_names}
    max_grad = max(total_grads.values())
    summary['grad_ratios'] = {name: total_grads[name] / max_grad if max_grad > 0 else 0.0 
                               for name in loss_names}
    
    return summary


def print_analysis(summary: Dict):
    """Print gradient analysis results"""
    print("\n" + "=" * 80)
    print("GRADIENT CONTRIBUTION ANALYSIS")
    print("=" * 80)
    
    # Loss values
    print("\n1. Loss Component Values:")
    print("-" * 80)
    for loss_name, stats in summary['loss_values'].items():
        print(f"{loss_name:20s}: {stats['mean']:8.4f} ± {stats['std']:6.4f} "
              f"(min={stats['min']:6.4f}, max={stats['max']:6.4f})")
    
    # Total gradient norms
    print("\n2. Total Gradient Norms (across all parameters):")
    print("-" * 80)
    for loss_name, stats in summary['total_grad_norms'].items():
        print(f"{loss_name:20s}: {stats['mean']:8.4f} ± {stats['std']:6.4f}")
    
    # Gradient ratios
    print("\n3. Gradient Ratios (normalized to largest):")
    print("-" * 80)
    for loss_name, ratio in summary['grad_ratios'].items():
        bar = "█" * int(ratio * 40)
        print(f"{loss_name:20s}: {ratio:6.4f} {bar}")
    
    # Per-module gradients
    print("\n4. Per-Module Gradient Norms:")
    print("-" * 80)
    module_names = list(summary['module_grad_norms'][list(summary['module_grad_norms'].keys())[0]].keys())
    
    # Header
    print(f"{'Module':<25s}", end="")
    for loss_name in summary['module_grad_norms'].keys():
        short_name = loss_name.replace('loss_', '')
        print(f"{short_name:>12s}", end="")
    print()
    print("-" * 80)
    
    # Rows
    for module_name in module_names:
        print(f"{module_name:<25s}", end="")
        for loss_name in summary['module_grad_norms'].keys():
            grad_norm = summary['module_grad_norms'][loss_name][module_name]['mean']
            print(f"{grad_norm:12.4f}", end="")
        print()
    
    # Recommendations
    print("\n5. Recommendations:")
    print("-" * 80)
    
    # Check for dead losses
    grad_ratios = summary['grad_ratios']
    for loss_name, ratio in grad_ratios.items():
        if ratio < 0.01:
            print(f"⚠️  {loss_name} has very small gradients (ratio={ratio:.4f})")
            print(f"   → Consider increasing weight for {loss_name}")
    
    # Check for dominant losses
    for loss_name, ratio in grad_ratios.items():
        if ratio > 0.9:
            print(f"⚠️  {loss_name} dominates gradients (ratio={ratio:.4f})")
            print(f"   → Consider decreasing weight for {loss_name}")
    
    # Check for balanced gradients
    ratios_list = list(grad_ratios.values())
    if max(ratios_list) / min(ratios_list) < 3.0:
        print("✅ Gradient contributions are relatively balanced")
    else:
        print(f"⚠️  Large gradient imbalance: {max(ratios_list)/min(ratios_list):.2f}x difference")
        print("   → Consider adjusting loss weights")
    
    # Check backbone gradients
    for loss_name in summary['module_grad_norms'].keys():
        backbone_grad = summary['module_grad_norms'][loss_name]['image_backbone']['mean']
        decoder_grad = summary['module_grad_norms'][loss_name]['map_decoder']['mean']
        if backbone_grad < decoder_grad * 0.01:
            print(f"⚠️  {loss_name}: backbone gradients very small compared to decoder")
            print(f"   → Backbone may not be learning from {loss_name}")


def main():
    parser = argparse.ArgumentParser(description='Analyze gradient contributions from loss components')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--data', type=str, required=True,
                        help='Path to data JSON')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size for analysis')
    parser.add_argument('--num_batches', type=int, default=10,
                        help='Number of batches to analyze')
    parser.add_argument('--output', type=str, default=None,
                        help='Output JSON file for results')
    
    args = parser.parse_args()
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load checkpoint
    print(f"Loading checkpoint from {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    # Build model
    model_config = checkpoint['model_config']
    # Remove deprecated config keys
    for key in ['decoder_type', 'sca_aggregation_mode', 'sca_input_img_h', 
                'sca_input_img_w', 'sca_num_heads', 'sca_num_points', 'sca_num_ref_heights']:
        model_config.pop(key, None)
    model = build_bevformer_map_predictor(model_config)
    # Filter out deprecated spatial_cross_attention keys
    state_dict = {k: v for k, v in checkpoint['model_state_dict'].items() 
                  if 'spatial_cross_attention' not in k}
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device)
    print("Model loaded successfully")
    
    # Load dataset
    dataset = BEVMapDataset(
        data_json_path=args.data,
        transform=BEVMapTransforms(training=False, image_size=(360, 640)),
        max_map_elements=model_config.get('num_map_queries', 256),
        training=False,
    )
    
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,  # Single worker for deterministic analysis
        collate_fn=collate_fn,
    )
    
    print(f"Dataset: {len(dataset)} samples")
    
    # Create loss criterion
    criterion = MapReconstructionLoss()
    
    # Analyze gradients
    summary = analyze_gradient_contributions(
        model, criterion, dataloader, device, args.num_batches
    )
    
    # Print results
    print_analysis(summary)
    
    # Save results
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"\nResults saved to {args.output}")


if __name__ == '__main__':
    main()

