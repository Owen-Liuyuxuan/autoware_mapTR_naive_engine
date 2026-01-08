#!/usr/bin/env python3
"""
Investigate confidence scores and Hungarian matching behavior

Usage (from bevformer_map/ directory):
    python tools/analysis/analyze_confidence.py --checkpoint /path/to/checkpoint.pth --data_path /path/to/data.json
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
        config = {
            'backbone': 'resnet18',
            'pretrained_backbone': True,
            'bev_h': 200,
            'bev_w': 200,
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


def analyze_matching(model, dataset, device, num_samples=10):
    """Analyze matching and confidence statistics"""
    model.eval()
    
    criterion = MapReconstructionLoss(
        weight_geom=5.0,
        weight_subtype=2.0,
        weight_turn=1.0,
        weight_speed=1.0,
        weight_conf=1.0,
    ).to(device)
    
    all_stats = defaultdict(list)
    
    for sample_idx in range(min(num_samples, len(dataset))):
        print(f"\nSample {sample_idx}/{num_samples}")
        print("-" * 40)
        
        sample = dataset[sample_idx]
        batch = collate_fn([sample])
        
        images = batch['images'].to(device)
        camera_intrinsics = batch['camera_intrinsics'].to(device)
        camera_extrinsics = batch['camera_extrinsics'].to(device)
        targets = {k: v.to(device) for k, v in batch['map_elements'].items()}
        
        with torch.no_grad():
            predictions = model(images, camera_intrinsics, camera_extrinsics)
        
        # Get matching indices
        indices = criterion.matcher(predictions, targets)
        
        # Extract statistics
        pred_idx, tgt_idx = indices[0]
        num_queries = predictions['confidence'].shape[1]
        num_gt = targets['element_mask'][0].sum().item()
        num_matched = len(pred_idx)
        
        print(f"  Num queries: {num_queries}")
        print(f"  Num GT elements: {num_gt}")
        print(f"  Num matched: {num_matched}")
        
        # Confidence analysis
        confidence = predictions['confidence'][0].cpu().numpy()
        
        # Matched vs unmatched
        matched_mask = np.zeros(num_queries, dtype=bool)
        matched_mask[pred_idx.cpu().numpy()] = True
        
        matched_conf = confidence[matched_mask]
        unmatched_conf = confidence[~matched_mask]
        
        print(f"\n  Matched query confidence (should be HIGH):")
        print(f"    mean: {matched_conf.mean():.4f}")
        print(f"    std: {matched_conf.std():.4f}")
        print(f"    min: {matched_conf.min():.4f}")
        print(f"    max: {matched_conf.max():.4f}")
        
        print(f"\n  Unmatched query confidence (should be LOW):")
        print(f"    mean: {unmatched_conf.mean():.4f}")
        print(f"    std: {unmatched_conf.std():.4f}")
        print(f"    min: {unmatched_conf.min():.4f}")
        print(f"    max: {unmatched_conf.max():.4f}")
        
        # What the target confidence should be
        target_conf = np.zeros(num_queries)
        target_conf[pred_idx.cpu().numpy()] = 1.0
        
        # BCE loss components
        eps = 1e-7
        bce_per_query = -(target_conf * np.log(confidence + eps) + 
                         (1 - target_conf) * np.log(1 - confidence + eps))
        
        matched_bce = bce_per_query[matched_mask].mean() if matched_mask.sum() > 0 else 0
        unmatched_bce = bce_per_query[~matched_mask].mean() if (~matched_mask).sum() > 0 else 0
        
        print(f"\n  BCE loss per query:")
        print(f"    Matched queries: {matched_bce:.4f}")
        print(f"    Unmatched queries: {unmatched_bce:.4f}")
        
        # Store for aggregation
        all_stats['matched_conf'].extend(matched_conf.tolist())
        all_stats['unmatched_conf'].extend(unmatched_conf.tolist())
        all_stats['num_gt'].append(num_gt)
        all_stats['num_matched'].append(num_matched)
        all_stats['match_ratio'].append(num_matched / num_gt if num_gt > 0 else 0)
        all_stats['positive_ratio'].append(num_matched / num_queries)
        
        # Check geometry quality of matched pairs
        if num_matched > 0:
            pred_boundaries = predictions['boundary_points'][0, pred_idx].cpu().numpy()
            tgt_boundaries = targets['boundary_points'][0, tgt_idx].cpu().numpy()
            
            # Compute per-element distance
            distances = np.sqrt(((pred_boundaries - tgt_boundaries) ** 2).sum(axis=-1).mean(axis=-1))
            
            print(f"\n  Matched pair geometry distances (m):")
            print(f"    mean: {distances.mean():.2f}")
            print(f"    std: {distances.std():.2f}")
            print(f"    min: {distances.min():.2f}")
            print(f"    max: {distances.max():.2f}")
            
            all_stats['geom_distances'].extend(distances.tolist())
    
    return all_stats


def visualize_results(stats, output_dir):
    """Create visualizations"""
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. Confidence distribution: matched vs unmatched
    ax = axes[0, 0]
    if len(stats['matched_conf']) > 0:
        ax.hist(stats['matched_conf'], bins=50, alpha=0.7, label=f'Matched (n={len(stats["matched_conf"])})', color='green')
    if len(stats['unmatched_conf']) > 0:
        ax.hist(stats['unmatched_conf'], bins=50, alpha=0.7, label=f'Unmatched (n={len(stats["unmatched_conf"])})', color='red')
    ax.axvline(0.5, color='black', linestyle='--', label='Decision boundary')
    ax.set_xlabel('Confidence Score')
    ax.set_ylabel('Count')
    ax.set_title('Confidence Distribution: Matched vs Unmatched')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 2. Confidence overlap problem
    ax = axes[0, 1]
    matched_mean = np.mean(stats['matched_conf']) if len(stats['matched_conf']) > 0 else 0
    unmatched_mean = np.mean(stats['unmatched_conf']) if len(stats['unmatched_conf']) > 0 else 0
    matched_std = np.std(stats['matched_conf']) if len(stats['matched_conf']) > 0 else 0
    unmatched_std = np.std(stats['unmatched_conf']) if len(stats['unmatched_conf']) > 0 else 0
    
    ax.bar(['Matched\n(should be ~1.0)', 'Unmatched\n(should be ~0.0)'], 
           [matched_mean, unmatched_mean],
           yerr=[matched_std, unmatched_std],
           color=['green', 'red'], alpha=0.7, capsize=5)
    ax.axhline(1.0, color='green', linestyle='--', alpha=0.5, label='Target for matched')
    ax.axhline(0.0, color='red', linestyle='--', alpha=0.5, label='Target for unmatched')
    ax.set_ylabel('Confidence Score')
    ax.set_title('Mean Confidence by Match Status')
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Positive/negative ratio
    ax = axes[0, 2]
    positive_ratios = stats['positive_ratio']
    ax.bar(range(len(positive_ratios)), positive_ratios, color='blue', alpha=0.7)
    ax.axhline(np.mean(positive_ratios), color='red', linestyle='--', 
               label=f'Mean: {np.mean(positive_ratios):.3f}')
    ax.set_xlabel('Sample Index')
    ax.set_ylabel('Positive Ratio (matched/total)')
    ax.set_title('Class Imbalance: Positive Query Ratio')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 4. Geometry distances
    ax = axes[1, 0]
    if len(stats['geom_distances']) > 0:
        ax.hist(stats['geom_distances'], bins=50, color='purple', alpha=0.7)
        ax.axvline(np.mean(stats['geom_distances']), color='red', linestyle='--',
                   label=f'Mean: {np.mean(stats["geom_distances"]):.2f}m')
        ax.set_xlabel('Distance (m)')
        ax.set_ylabel('Count')
        ax.set_title('Matched Pair Geometry Distance')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # 5. Match ratio
    ax = axes[1, 1]
    match_ratios = stats['match_ratio']
    ax.bar(range(len(match_ratios)), match_ratios, color='orange', alpha=0.7)
    ax.axhline(np.mean(match_ratios), color='red', linestyle='--',
               label=f'Mean: {np.mean(match_ratios):.3f}')
    ax.set_xlabel('Sample Index')
    ax.set_ylabel('Match Ratio (matched/GT)')
    ax.set_title('Matching Success Rate')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 6. Summary statistics
    ax = axes[1, 2]
    ax.axis('off')
    
    summary_text = f"""
CONFIDENCE ANALYSIS SUMMARY
===========================

Matched Queries (True Positives):
  Count: {len(stats['matched_conf'])}
  Mean confidence: {np.mean(stats['matched_conf']):.4f}
  Should be: ~1.0

Unmatched Queries (True Negatives):
  Count: {len(stats['unmatched_conf'])}
  Mean confidence: {np.mean(stats['unmatched_conf']):.4f}
  Should be: ~0.0

PROBLEM DIAGNOSIS:
  Confidence gap: {np.mean(stats['matched_conf']) - np.mean(stats['unmatched_conf']):.4f}
  (Should be close to 1.0, got {np.mean(stats['matched_conf']) - np.mean(stats['unmatched_conf']):.4f})
  
  Positive ratio: {np.mean(stats['positive_ratio']):.4f}
  (Very imbalanced: ~{int(1/np.mean(stats['positive_ratio']))}:1 negative to positive)

LIKELY ISSUES:
  1. Class imbalance: Too many negatives dominate BCE loss
  2. Model predicts ~uniform confidence for all queries
  3. Confidence head may not have enough signal to learn
"""
    ax.text(0.05, 0.95, summary_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(output_dir / 'confidence_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nSaved: {output_dir / 'confidence_analysis.png'}")


def main():
    parser = argparse.ArgumentParser(description='Investigate confidence and matching')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--num_samples', type=int, default=10)
    parser.add_argument('--output_dir', type=str, default='confidence_analysis')
    args = parser.parse_args()
    
    print("="*80)
    print("Confidence and Matching Analysis")
    print("="*80)
    
    # Load model
    print(f"\n1. Loading model from {args.checkpoint}...")
    model, config = load_model_from_checkpoint(args.checkpoint)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()
    
    print(f"   Num queries: {config.get('num_map_queries', 256)}")
    
    # Load dataset
    print(f"\n2. Loading dataset...")
    dataset = BEVMapDataset(
        data_json_path=args.data_path,
        transform=BEVMapTransforms(training=False),
        training=False
    )
    
    # Analyze
    print(f"\n3. Analyzing {args.num_samples} samples...")
    stats = analyze_matching(model, dataset, device, args.num_samples)
    
    # Visualize
    print(f"\n4. Creating visualizations...")
    visualize_results(stats, args.output_dir)
    
    # Print final summary
    print("\n" + "="*80)
    print("FINAL SUMMARY")
    print("="*80)
    
    matched_mean = np.mean(stats['matched_conf'])
    unmatched_mean = np.mean(stats['unmatched_conf'])
    pos_ratio = np.mean(stats['positive_ratio'])
    
    print(f"\nMatched confidence: {matched_mean:.4f} (should be ~1.0)")
    print(f"Unmatched confidence: {unmatched_mean:.4f} (should be ~0.0)")
    print(f"Confidence gap: {matched_mean - unmatched_mean:.4f}")
    print(f"Positive ratio: {pos_ratio:.4f} ({pos_ratio*100:.1f}% positive)")
    
    print("\n" + "-"*40)
    print("ROOT CAUSE ANALYSIS:")
    print("-"*40)
    
    if matched_mean - unmatched_mean < 0.3:
        print("\n❌ LOW CONFIDENCE GAP: Model cannot distinguish matched from unmatched")
        print("   Possible causes:")
        print("   1. Severe class imbalance (~{:.0f}:1 negatives to positives)".format(1/pos_ratio))
        print("   2. BCE loss dominated by easy negatives")
        print("   3. Confidence head not receiving good gradients from decoder")
        
    if pos_ratio < 0.3:
        print(f"\n⚠️  SEVERE CLASS IMBALANCE: Only {pos_ratio*100:.1f}% positive samples")
        print("   Solutions:")
        print("   1. Use focal loss instead of BCE for confidence")
        print("   2. Use positive weight in BCE: pos_weight={:.1f}".format(1/pos_ratio))
        print("   3. Sample more GT elements or fewer queries")
    
    print("\n" + "="*80)


if __name__ == '__main__':
    main()

