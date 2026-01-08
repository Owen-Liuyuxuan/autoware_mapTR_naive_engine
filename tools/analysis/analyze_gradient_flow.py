#!/usr/bin/env python3
"""


Analyze gradient flow through the model to identify instability issues.

Usage (from bevformer_map/ directory):
    python tools/analysis/analyze_gradient_flow.py --checkpoint /path/to/checkpoint.pth --data_path /path/to/data.json
"""

import sys
import os
# Add working directory (bevformer_map/) to path when running as script
sys.path.insert(0, os.getcwd())

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import json

from data.dataset import BEVMapDataset, collate_fn
from data.transforms import BEVMapTransforms
from models.bevformer_map_model import BEVFormerMapPredictor
from losses.map_loss import MapReconstructionLoss


def load_model_from_checkpoint(checkpoint_path):
    """Load model from checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    
    if 'model_config' in checkpoint:
        config = checkpoint['model_config']
        # Remove deprecated config keys if present
        config.pop('decoder_type', None)
        config.pop('sca_aggregation_mode', None)
        config.pop('sca_input_img_h', None)
        config.pop('sca_input_img_w', None)
        config.pop('sca_num_heads', None)
        config.pop('sca_num_points', None)
        config.pop('sca_num_ref_heights', None)
    else:
        args = checkpoint.get('args', {})
        config = {
            'backbone': args.get('backbone', 'resnet50'),
            'pretrained_backbone': args.get('pretrained', False),
            'bev_h': args.get('bev_h', 200),
            'bev_w': args.get('bev_w', 200),
            'bev_range': (-args.get('bev_range', 50.0), args.get('bev_range', 50.0)),
            'embed_dim': args.get('embed_dim', 256),
            'num_map_queries': args.get('num_queries', 100),
            'decoder_num_layers': args.get('decoder_layers', 6),
            'num_cameras': args.get('num_cameras', 11),
        }
    
    model = BEVFormerMapPredictor(**config)
    # Filter out deprecated spatial_cross_attention keys
    state_dict = {k: v for k, v in checkpoint['model_state_dict'].items() 
                  if 'spatial_cross_attention' not in k}
    model.load_state_dict(state_dict, strict=False)
    
    return model, config


def analyze_gradients(model, sample, device):
    """Analyze gradients through forward and backward pass"""
    model.train()  # Enable gradient computation
    
    # Prepare batch
    batch = collate_fn([sample])
    images = batch['images'].to(device)
    camera_intrinsics = batch['camera_intrinsics'].to(device)
    camera_extrinsics = batch['camera_extrinsics'].to(device)
    targets = {k: v.to(device) for k, v in batch['map_elements'].items()}
    
    # Forward pass
    predictions = model(images, camera_intrinsics, camera_extrinsics)
    
    # Compute loss
    criterion = MapReconstructionLoss(
        weight_geom=5.0,
        weight_subtype=2.0,
        weight_turn=1.0,
        weight_speed=1.0,
        weight_conf=1.0,
    ).to(device)
    
    losses = criterion(predictions, targets)
    total_loss = losses['loss']
    
    # Backward pass
    total_loss.backward()
    
    # Collect gradient statistics
    grad_stats = {}
    
    for name, param in model.named_parameters():
        if param.grad is not None:
            grad = param.grad.detach().cpu().numpy()
            
            grad_stats[name] = {
                'shape': list(param.shape),
                'mean': float(np.mean(grad)),
                'std': float(np.std(grad)),
                'min': float(np.min(grad)),
                'max': float(np.max(grad)),
                'norm': float(np.linalg.norm(grad)),
                'num_nan': int(np.isnan(grad).sum()),
                'num_inf': int(np.isinf(grad).sum()),
                'num_zero': int((grad == 0).sum()),
                'percent_zero': float(100.0 * (grad == 0).sum() / grad.size),
            }
    
    # Collect activation statistics
    activation_stats = {}
    
    def register_hooks(module, prefix=''):
        for name, child in module.named_children():
            full_name = f"{prefix}.{name}" if prefix else name
            
            def hook(module, input, output, name=full_name):
                if isinstance(output, torch.Tensor):
                    out = output.detach().cpu().numpy()
                    activation_stats[name] = {
                        'shape': list(output.shape),
                        'mean': float(np.mean(out)),
                        'std': float(np.std(out)),
                        'min': float(np.min(out)),
                        'max': float(np.max(out)),
                        'num_nan': int(np.isnan(out).sum()),
                        'num_inf': int(np.isinf(out).sum()),
                    }
            
            child.register_forward_hook(hook)
            register_hooks(child, full_name)
    
    # Re-run forward to collect activations
    model.zero_grad()
    register_hooks(model)
    
    with torch.no_grad():
        _ = model(images, camera_intrinsics, camera_extrinsics)
    
    return {
        'loss': float(total_loss.item()),
        'loss_components': {k: float(v.item()) for k, v in losses.items()},
        'gradients': grad_stats,
        'activations': activation_stats,
    }


def diagnose_issues(results):
    """Diagnose gradient flow issues"""
    issues = []
    
    # Check for exploding gradients
    for name, stats in results['gradients'].items():
        if stats['num_nan'] > 0:
            issues.append(f"NaN gradients in {name}")
        if stats['num_inf'] > 0:
            issues.append(f"Inf gradients in {name}")
        if abs(stats['max']) > 1e5:
            issues.append(f"Exploding gradient in {name}: max={stats['max']:.2e}")
        if stats['norm'] > 1e6:
            issues.append(f"Very large gradient norm in {name}: {stats['norm']:.2e}")
    
    # Check for vanishing gradients
    for name, stats in results['gradients'].items():
        if stats['norm'] < 1e-10 and 'bias' not in name:
            issues.append(f"Vanishing gradient in {name}: norm={stats['norm']:.2e}")
    
    # Check for exploding activations
    for name, stats in results['activations'].items():
        if stats['num_nan'] > 0:
            issues.append(f"NaN activations in {name}")
        if stats['num_inf'] > 0:
            issues.append(f"Inf activations in {name}")
        if abs(stats['max']) > 1e6:
            issues.append(f"Exploding activation in {name}: max={stats['max']:.2e}")
    
    return issues


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Analyze gradient flow')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--sample_idx', type=int, default=0)
    parser.add_argument('--output', type=str, default='gradient_analysis.json')
    args = parser.parse_args()
    
    print("="*80)
    print("Gradient Flow Analysis")
    print("="*80)
    
    # Load model
    print(f"\n1. Loading model from {args.checkpoint}...")
    model, config = load_model_from_checkpoint(args.checkpoint)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    # Load dataset
    print(f"2. Loading dataset...")
    dataset = BEVMapDataset(
        data_json_path=args.data_path,
        transform=BEVMapTransforms(training=True),
        training=True
    )
    sample = dataset[args.sample_idx]
    
    # Analyze gradients
    print(f"3. Running forward and backward pass...")
    results = analyze_gradients(model, sample, device)
    
    # Diagnose issues
    print(f"\n4. Diagnosing issues...")
    issues = diagnose_issues(results)
    
    # Save results
    results['issues'] = issues
    results['config'] = config
    
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Print summary
    print(f"\n{'='*80}")
    print("SUMMARY")
    print("="*80)
    
    print(f"\nLoss: {results['loss']:.6f}")
    print(f"\nLoss Components:")
    for k, v in results['loss_components'].items():
        print(f"  {k}: {v:.6f}")
    
    print(f"\nGradient Statistics (Top 10 by norm):")
    grad_items = sorted(results['gradients'].items(), key=lambda x: x[1]['norm'], reverse=True)[:10]
    for name, stats in grad_items:
        print(f"  {name}:")
        print(f"    norm: {stats['norm']:.2e}, range: [{stats['min']:.2e}, {stats['max']:.2e}]")
        if stats['num_nan'] > 0 or stats['num_inf'] > 0:
            print(f"    ⚠️  NaN: {stats['num_nan']}, Inf: {stats['num_inf']}")
    
    print(f"\nActivation Statistics (Top 10 by magnitude):")
    act_items = sorted(
        results['activations'].items(), 
        key=lambda x: max(abs(x[1]['min']), abs(x[1]['max'])), 
        reverse=True
    )[:10]
    for name, stats in act_items:
        print(f"  {name}:")
        print(f"    mean: {stats['mean']:.2e}, std: {stats['std']:.2e}")
        print(f"    range: [{stats['min']:.2e}, {stats['max']:.2e}]")
        if stats['num_nan'] > 0 or stats['num_inf'] > 0:
            print(f"    ⚠️  NaN: {stats['num_nan']}, Inf: {stats['num_inf']}")
    
    if issues:
        print(f"\n{'='*80}")
        print(f"⚠️  ISSUES DETECTED ({len(issues)}):")
        print("="*80)
        for issue in issues[:20]:  # Show first 20
            print(f"  - {issue}")
        if len(issues) > 20:
            print(f"  ... and {len(issues) - 20} more")
    else:
        print(f"\n✅ No major gradient flow issues detected")
    
    print(f"\n{'='*80}")
    print(f"Full results saved to: {args.output}")
    print("="*80)


if __name__ == '__main__':
    main()

