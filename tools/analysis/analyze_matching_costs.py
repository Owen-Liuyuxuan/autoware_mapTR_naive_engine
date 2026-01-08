#!/usr/bin/env python3
"""
Deep analysis of matching costs and confidence distribution

Usage (from bevformer_map/ directory):
    python tools/analysis/analyze_matching_costs.py --checkpoint /path/to/checkpoint.pth --data_path /path/to/data.json
"""

import sys
import os
# Add working directory (bevformer_map/) to path when running as script
sys.path.insert(0, os.getcwd())

import torch
import numpy as np
import matplotlib.pyplot as plt
import argparse
from collections import defaultdict

from data.dataset import BEVMapDataset, collate_fn
from data.transforms import BEVMapTransforms
from models.bevformer_map_model import BEVFormerMapPredictor
from losses.hungarian_matcher import HungarianMatcher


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
        config = {
            'backbone': 'resnet18',
            'pretrained_backbone': True,
            'bev_h': 200, 'bev_w': 200,
            'bev_range': (-50.0, 50.0),
            'embed_dim': 256,
            'num_map_queries': 256,
            'decoder_num_layers': 6,
            'num_cameras': 11,
        }
    
    model = BEVFormerMapPredictor(**config)
    # Filter out deprecated spatial_cross_attention keys
    state_dict = {k: v for k, v in checkpoint['model_state_dict'].items() 
                  if 'spatial_cross_attention' not in k}
    model.load_state_dict(state_dict, strict=False)
    return model, config


def analyze_matching_costs(model, dataset, device, sample_idx=0):
    """Analyze matching costs in detail"""
    model.eval()
    
    # Load sample
    sample = dataset[sample_idx]
    batch = collate_fn([sample])
    
    images = batch['images'].to(device)
    camera_intrinsics = batch['camera_intrinsics'].to(device)
    camera_extrinsics = batch['camera_extrinsics'].to(device)
    targets = {k: v.to(device) for k, v in batch['map_elements'].items()}
    
    with torch.no_grad():
        predictions = model(images, camera_intrinsics, camera_extrinsics)
    
    # Get prediction data
    pred_boundaries = predictions['boundary_points']  # [B, num_queries, 40, 3]
    pred_subtypes = predictions['subtypes_logits'].softmax(-1)
    pred_turns = predictions['turn_directions_logits'].softmax(-1)
    pred_conf = predictions['confidence']
    
    # Get target data
    tgt_boundaries = targets['boundary_points']
    tgt_mask = targets['element_mask']
    tgt_subtypes = targets['subtypes']
    tgt_turns = targets['turn_directions']
    
    # For batch 0
    b = 0
    pred_boundaries_b = pred_boundaries[b]
    pred_subtypes_b = pred_subtypes[b]
    pred_turns_b = pred_turns[b]
    pred_conf_b = pred_conf[b]
    
    valid_mask = tgt_mask[b]
    num_valid = valid_mask.sum().item()
    valid_tgt_boundaries = tgt_boundaries[b][valid_mask]
    valid_tgt_subtypes = tgt_subtypes[b][valid_mask]
    valid_tgt_turns = tgt_turns[b][valid_mask]
    
    num_queries = pred_boundaries_b.shape[0]
    
    print(f"Num queries: {num_queries}")
    print(f"Num valid GT: {num_valid}")
    
    # Compute individual costs
    # 1. Classification cost
    cost_class = -pred_subtypes_b[:, valid_tgt_subtypes]  # [num_queries, num_valid]
    
    # 2. Turn cost
    cost_turn = -pred_turns_b[:, valid_tgt_turns]  # [num_queries, num_valid]
    
    # 3. Confidence cost
    cost_conf = -pred_conf_b.unsqueeze(1).expand(-1, num_valid)
    
    # 4. Geometric cost
    cost_geom = torch.cdist(
        pred_boundaries_b.flatten(1, 2),
        valid_tgt_boundaries.flatten(1, 2),
        p=1
    ) / 40.0
    
    # Current matcher weights
    w_geom, w_class, w_turn, w_conf = 5.0, 1.0, 1.0, 1.0
    
    # Total cost with different configurations
    total_with_conf = (w_geom * cost_geom + w_class * cost_class + 
                       w_turn * cost_turn + w_conf * cost_conf)
    total_without_conf = w_geom * cost_geom + w_class * cost_class + w_turn * cost_turn
    
    # Run matching with and without conf
    from scipy.optimize import linear_sum_assignment
    
    pred_idx_with, tgt_idx_with = linear_sum_assignment(total_with_conf.cpu().numpy())
    pred_idx_without, tgt_idx_without = linear_sum_assignment(total_without_conf.cpu().numpy())
    
    # Check if matching changes
    matching_differs = not np.array_equal(pred_idx_with, pred_idx_without)
    
    print(f"\nMatching differs with/without conf cost: {matching_differs}")
    
    # Analyze matched vs unmatched confidence
    matched_mask = np.zeros(num_queries, dtype=bool)
    matched_mask[pred_idx_with] = True
    
    matched_conf = pred_conf_b[matched_mask].cpu().numpy()
    unmatched_conf = pred_conf_b[~matched_mask].cpu().numpy()
    
    print(f"\nConfidence Distribution:")
    print(f"  Matched: mean={matched_conf.mean():.4f}, std={matched_conf.std():.4f}")
    print(f"  Unmatched: mean={unmatched_conf.mean():.4f}, std={unmatched_conf.std():.4f}")
    
    # Analyze cost components for matched pairs
    matched_costs = {
        'geom': cost_geom[pred_idx_with, tgt_idx_with].cpu().numpy(),
        'class': cost_class[pred_idx_with, tgt_idx_with].cpu().numpy(),
        'turn': cost_turn[pred_idx_with, tgt_idx_with].cpu().numpy(),
        'conf': cost_conf[pred_idx_with, tgt_idx_with].cpu().numpy(),
    }
    
    print(f"\nCost Components for Matched Pairs:")
    for name, costs in matched_costs.items():
        print(f"  {name}: mean={costs.mean():.4f}, std={costs.std():.4f}, "
              f"min={costs.min():.4f}, max={costs.max():.4f}")
    
    # Weighted contributions
    print(f"\nWeighted Contributions to Total Cost:")
    print(f"  Geometry ({w_geom}x): {(w_geom * matched_costs['geom']).mean():.4f}")
    print(f"  Class ({w_class}x): {(w_class * matched_costs['class']).mean():.4f}")
    print(f"  Turn ({w_turn}x): {(w_turn * matched_costs['turn']).mean():.4f}")
    print(f"  Conf ({w_conf}x): {(w_conf * matched_costs['conf']).mean():.4f}")
    
    return {
        'pred_conf': pred_conf_b.cpu().numpy(),
        'matched_mask': matched_mask,
        'cost_geom': cost_geom.cpu().numpy(),
        'cost_class': cost_class.cpu().numpy(),
        'cost_turn': cost_turn.cpu().numpy(),
        'cost_conf': cost_conf.cpu().numpy(),
        'pred_idx': pred_idx_with,
        'tgt_idx': tgt_idx_with,
    }


def visualize_costs(data, output_dir):
    """Create visualizations"""
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    pred_conf = data['pred_conf']
    matched_mask = data['matched_mask']
    
    # 1. Confidence by query index
    ax = axes[0, 0]
    colors = ['green' if m else 'red' for m in matched_mask]
    ax.scatter(range(len(pred_conf)), pred_conf, c=colors, alpha=0.5, s=20)
    ax.axhline(pred_conf[matched_mask].mean(), color='green', linestyle='--', 
               label=f'Matched mean: {pred_conf[matched_mask].mean():.3f}')
    ax.axhline(pred_conf[~matched_mask].mean(), color='red', linestyle='--',
               label=f'Unmatched mean: {pred_conf[~matched_mask].mean():.3f}')
    ax.set_xlabel('Query Index')
    ax.set_ylabel('Confidence')
    ax.set_title('Confidence by Query (Green=Matched, Red=Unmatched)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. Geometry cost distribution
    ax = axes[0, 1]
    geom_matched = data['cost_geom'][data['pred_idx'], data['tgt_idx']]
    ax.hist(geom_matched, bins=30, alpha=0.7, color='blue', edgecolor='black')
    ax.axvline(geom_matched.mean(), color='red', linestyle='--', 
               label=f'Mean: {geom_matched.mean():.2f}')
    ax.set_xlabel('Geometry Cost (L1/40)')
    ax.set_ylabel('Count')
    ax.set_title('Geometry Cost for Matched Pairs')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Confidence cost vs geometry cost (for matched pairs)
    ax = axes[0, 2]
    conf_matched = data['cost_conf'][data['pred_idx'], data['tgt_idx']]
    ax.scatter(geom_matched, -conf_matched, alpha=0.5)  # Negate to show actual confidence
    ax.set_xlabel('Geometry Cost')
    ax.set_ylabel('Confidence (higher = better)')
    ax.set_title('Geometry vs Confidence for Matched Pairs')
    ax.grid(True, alpha=0.3)
    
    # 4. Cost matrix heatmap (subset)
    ax = axes[1, 0]
    # Show cost for first 20 queries and first 10 targets
    cost_subset = data['cost_geom'][:20, :min(10, data['cost_geom'].shape[1])]
    im = ax.imshow(cost_subset, aspect='auto', cmap='viridis')
    ax.set_xlabel('Target Index')
    ax.set_ylabel('Query Index')
    ax.set_title('Geometry Cost Matrix (subset)')
    plt.colorbar(im, ax=ax)
    
    # 5. Confidence histogram comparison
    ax = axes[1, 1]
    ax.hist(pred_conf[matched_mask], bins=30, alpha=0.7, color='green', 
            label='Matched', density=True)
    ax.hist(pred_conf[~matched_mask], bins=30, alpha=0.7, color='red',
            label='Unmatched', density=True)
    ax.set_xlabel('Confidence')
    ax.set_ylabel('Density')
    ax.set_title('Confidence Distribution: Matched vs Unmatched')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 6. Recommendations
    ax = axes[1, 2]
    ax.axis('off')
    
    text = f"""
MATCHING COST ANALYSIS
======================

Current State:
  Matched confidence:   {pred_conf[matched_mask].mean():.4f}
  Unmatched confidence: {pred_conf[~matched_mask].mean():.4f}
  Gap:                  {pred_conf[matched_mask].mean() - pred_conf[~matched_mask].mean():.4f}

Problem Analysis:
  • Confidence is nearly uniform (~0.1-0.2 for all)
  • Model cannot distinguish matched from unmatched
  • Using confidence in matching creates circular dependency

RECOMMENDATIONS:
================

1. REMOVE cost_conf from matcher
   - Matching should be geometry + class only
   - Confidence learned independently
   
2. INCREASE pos_weight in confidence BCE
   - Current positive ratio: ~20%
   - Recommend pos_weight = 5.0 (already set)
   
3. Consider FOCAL LOSS for confidence
   - Reduces easy negative dominance
   - gamma=2.0 is typical
   
4. Verify geometry cost is meaningful
   - Mean geom cost: {geom_matched.mean():.2f}
   - If too high, predictions may be poor quality
"""
    ax.text(0.05, 0.95, text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(output_dir / 'matching_cost_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nSaved: {output_dir / 'matching_cost_analysis.png'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--sample_idx', type=int, default=0)
    parser.add_argument('--output_dir', type=str, default='matching_analysis')
    args = parser.parse_args()
    
    print("="*80)
    print("Matching Cost Analysis")
    print("="*80)
    
    model, config = load_model_from_checkpoint(args.checkpoint)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    dataset = BEVMapDataset(
        data_json_path=args.data_path,
        transform=BEVMapTransforms(training=False),
        training=False
    )
    
    data = analyze_matching_costs(model, dataset, device, args.sample_idx)
    visualize_costs(data, args.output_dir)
    
    print("\n" + "="*80)
    print("RECOMMENDATION: Remove cost_conf from Hungarian matcher")
    print("Matching should be based on geometry and class only.")
    print("="*80)


if __name__ == '__main__':
    main()

