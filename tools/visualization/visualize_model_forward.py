#!/usr/bin/env python3
"""
Model Forward Pass Visualization with Debug Instrumentation

Instruments the BEVFormer model to save intermediate outputs and visualize:
1. Reference points evolution through decoder layers
2. BEV query positions
3. Predicted boundaries

Usage (from bevformer_map/ directory):
    python tools/visualization/visualize_model_forward.py --data_path /path/to/data.json --checkpoint /path/to/checkpoint.pth
"""

import sys
import os
# Add working directory (bevformer_map/) to path when running as script
sys.path.insert(0, os.getcwd())

import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
import argparse
from pathlib import Path

from data.dataset import BEVMapDataset, collate_fn
from models.bevformer_map_model import BEVFormerMapPredictor
from data.transforms import BEVMapTransforms


def add_debug_hooks(model):
    """Add hooks to capture intermediate outputs"""
    debug_outputs = {}
    
    def save_output(name):
        def hook(module, input, output):
            # Handle different output types
            if isinstance(output, dict):
                # For dict outputs (like map_decoder), store the dict itself
                debug_outputs[name] = {k: v.detach().cpu() if isinstance(v, torch.Tensor) else v 
                                      for k, v in output.items()}
            elif isinstance(output, tuple):
                debug_outputs[name] = output[0].detach().cpu()
            else:
                debug_outputs[name] = output.detach().cpu()
        return hook
    
    # Hook into map decoder
    if hasattr(model, 'map_decoder'):
        model.map_decoder.register_forward_hook(save_output('decoder_output'))
    
    return debug_outputs


def visualize_bev_predictions(predictions, gt_boundaries, bev_range, save_path, num_queries_to_show=20):
    """Visualize predicted and ground truth boundaries in BEV
    
    Args:
        predictions: dict with boundary_points, confidence
        gt_boundaries: list of ground truth boundaries
        bev_range: tuple of (min, max) in meters
        save_path: output path
        num_queries_to_show: number of top-confidence predictions to show
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    # Extract predictions
    boundary_points = predictions['boundary_points'][0].numpy()  # [N_queries, 40, 3]
    confidence = predictions['confidence'][0].numpy()  # [N_queries]
    
    # Sort by confidence
    sorted_idx = np.argsort(-confidence)
    top_idx = sorted_idx[:num_queries_to_show]
    
    # Plot 1: All predictions with confidence coloring
    ax = axes[0]
    
    # Plot GT
    for boundary in gt_boundaries:
        if len(boundary) > 0:
            ax.plot(boundary[:, 0], boundary[:, 1], 'g-', linewidth=3, alpha=0.8)
    
    # Plot predictions colored by confidence
    for idx in top_idx:
        bp = boundary_points[idx]  # [40, 3]
        conf = confidence[idx]
        color = plt.cm.RdYlGn(conf)
        ax.plot(bp[:, 0], bp[:, 1], '-', color=color, linewidth=1.5, alpha=0.7)
    
    ax.set_xlim(bev_range[0], bev_range[1])
    ax.set_ylim(bev_range[0], bev_range[1])
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_title(f'Top {num_queries_to_show} Predictions (green=GT)')
    ax.set_xlabel('X (forward, m)')
    ax.set_ylabel('Y (left, m)')
    ax.plot(0, 0, 'k*', markersize=15)
    
    # Add colorbar
    sm = plt.cm.ScalarMappable(cmap=plt.cm.RdYlGn, norm=plt.Normalize(0, 1))
    plt.colorbar(sm, ax=ax, label='Confidence')
    
    # Plot 2: Confidence histogram
    ax = axes[1]
    ax.hist(confidence, bins=50, edgecolor='black', alpha=0.7)
    ax.axvline(0.5, color='red', linestyle='--', label='0.5 threshold')
    ax.set_xlabel('Confidence')
    ax.set_ylabel('Count')
    ax.set_title(f'Confidence Distribution (mean={confidence.mean():.3f})')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def visualize_reference_points(debug_info, bev_range, save_path):
    """Visualize reference point evolution through decoder layers"""
    if 'reference_points_per_layer' not in debug_info:
        print("No reference point evolution data available")
        return
    
    ref_points_per_layer = debug_info['reference_points_per_layer']
    num_layers = len(ref_points_per_layer)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for layer_idx in range(min(num_layers, 6)):
        ax = axes[layer_idx]
        ref_points = ref_points_per_layer[layer_idx][0].numpy()  # [N_queries, 2] normalized
        
        # Convert from normalized to BEV coordinates
        bev_min, bev_max = bev_range
        bev_size = bev_max - bev_min
        ref_points_bev = ref_points * bev_size + bev_min
        
        ax.scatter(ref_points_bev[:, 0], ref_points_bev[:, 1], s=10, alpha=0.5)
        ax.set_xlim(bev_range[0], bev_range[1])
        ax.set_ylim(bev_range[0], bev_range[1])
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_title(f'Layer {layer_idx + 1} Reference Points')
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.plot(0, 0, 'k*', markersize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def main():
    parser = argparse.ArgumentParser(description='Visualize model forward pass with debug outputs')
    parser.add_argument('--data_path', type=str,
                        default='/media/ukenryu/external_ssd/map_extract_learn/extracted_data.json',
                        help='Path to extracted_data.json')
    parser.add_argument('--sample_idx', type=int, default=0, help='Sample index')
    parser.add_argument('--checkpoint', type=str, default=None, help='Model checkpoint path')
    parser.add_argument('--output_dir', type=str, default='debug_output', help='Output directory')
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    print("="*80)
    print("Model Forward Pass Visualization")
    print("="*80)
    
    # Load dataset
    print(f"\n1. Loading dataset...")
    dataset = BEVMapDataset(
        data_json_path=args.data_path,
        transform=BEVMapTransforms(training=False),
        training=False
    )
    
    sample = dataset[args.sample_idx]
    
    # Extract GT
    gt_boundary_points = sample['map_elements']['boundary_points'].numpy()
    gt_element_mask = sample['map_elements']['element_mask'].numpy()
    gt_boundaries = [gt_boundary_points[i] for i in range(len(gt_element_mask)) if gt_element_mask[i]]
    
    print(f"   Sample {args.sample_idx}: {len(gt_boundaries)} GT elements")
    
    # Initialize model
    print(f"\n2. Initializing model...")
    
    if args.checkpoint:
        print(f"   Loading checkpoint: {args.checkpoint}")
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        
        # Extract config from checkpoint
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
            print(f"   Using config from checkpoint:")
            for k, v in config.items():
                print(f"     {k}: {v}")
        else:
            # Fallback to defaults
            print(f"   Warning: No model_config in checkpoint, using defaults")
            args_dict = checkpoint.get('args', {})
            config = {
                'backbone': args_dict.get('backbone', 'resnet18'),
                'pretrained_backbone': args_dict.get('pretrained', False),
                'bev_h': args_dict.get('bev_h', 200),
                'bev_w': args_dict.get('bev_w', 200),
                'bev_range': (-args_dict.get('bev_range', 50.0), args_dict.get('bev_range', 50.0)),
                'embed_dim': args_dict.get('embed_dim', 256),
                'num_map_queries': args_dict.get('num_queries', 100),
                'decoder_num_layers': args_dict.get('decoder_layers', 6),
                'num_cameras': args_dict.get('num_cameras', 11),
            }
        
        model = BEVFormerMapPredictor(**config)
        # Filter out deprecated spatial_cross_attention keys
        state_dict = {k: v for k, v in checkpoint['model_state_dict'].items() 
                      if 'spatial_cross_attention' not in k}
        model.load_state_dict(state_dict, strict=False)
    else:
        print(f"   No checkpoint provided, using default config")
        model = BEVFormerMapPredictor(
            backbone='resnet18',
            pretrained_backbone=False,
            bev_h=200,
            bev_w=200,
            bev_range=(-50.0, 50.0),
            embed_dim=256,
            num_map_queries=100,
            num_cameras=11,
        )
    
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    # Add debug hooks
    debug_outputs = add_debug_hooks(model)
    
    # Prepare batch
    batch = collate_fn([sample])
    images = batch['images'].to(device)
    camera_intrinsics = batch['camera_intrinsics'].to(device)
    camera_extrinsics = batch['camera_extrinsics'].to(device)
    
    # Run forward pass
    print(f"\n3. Running forward pass with debug instrumentation...")
    with torch.no_grad():
        # Run full forward with debug
        image_features = model.image_backbone(images)
        predictions, decoder_debug = model.map_decoder(
            image_features=image_features,
            camera_intrinsics=camera_intrinsics,
            camera_extrinsics=camera_extrinsics,
            return_debug=True,
        )
        
        # Move predictions to CPU
        predictions = {k: v.cpu() for k, v in predictions.items()}
        
        print(f"   Captured debug info keys: {list(decoder_debug.keys())}")
    
    print(f"\n4. Generating visualizations...")
    
    # Get BEV range from model
    bev_range = model.bev_range if hasattr(model, 'bev_range') else (-50, 50)
    
    # Visualization 1: BEV predictions vs GT
    visualize_bev_predictions(
        predictions, gt_boundaries, bev_range,
        output_dir / f'sample_{args.sample_idx}_predictions.png'
    )
    
    # Visualization 2: Reference point evolution
    visualize_reference_points(
        decoder_debug, bev_range,
        output_dir / f'sample_{args.sample_idx}_ref_points_evolution.png'
    )
    
    print(f"\n{'='*80}")
    print("Visualization complete!")
    print(f"Output directory: {output_dir.absolute()}")
    print("="*80)


if __name__ == '__main__':
    main()
