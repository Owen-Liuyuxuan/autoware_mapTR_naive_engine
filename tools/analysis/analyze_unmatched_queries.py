#!/usr/bin/env python3
"""
Analyze high-confidence unmatched queries

This script investigates:
1. Whether high-confidence unmatched queries are duplicates of matched ones
2. Spatial proximity analysis of unmatched queries to matched queries

Usage (from bevformer_map/ directory):
    python tools/analysis/analyze_unmatched_queries.py --checkpoint /path/to/checkpoint.pth --data_path /path/to/data.json
"""

import sys
import os
# Add working directory (bevformer_map/) to path when running as script
sys.path.insert(0, os.getcwd())

import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
import argparse
from collections import defaultdict
from scipy.spatial.distance import cdist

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


def analyze_sample(model, batch, device, criterion):
    """Analyze a single sample with debug output"""
    images = batch['images'].to(device)
    camera_intrinsics = batch['camera_intrinsics'].to(device)
    camera_extrinsics = batch['camera_extrinsics'].to(device)
    targets = {k: v.to(device) for k, v in batch['map_elements'].items()}
    
    with torch.no_grad():
        # Get image features
        image_features = model.image_backbone(images)
        
        # Run decoder with debug to get reference points
        predictions, debug_info = model.map_decoder(
            image_features=image_features,
            camera_intrinsics=camera_intrinsics,
            camera_extrinsics=camera_extrinsics,
            return_debug=True,
        )
    
    # Get matching indices
    indices = criterion.matcher(predictions, targets)
    pred_idx, tgt_idx = indices[0]
    
    # Get BEV coordinates from final reference points
    bev_coords = debug_info['final_reference_points_bev'][0].cpu().numpy()  # [N_query, 2]
    
    # Extract predictions
    confidence = predictions['confidence'][0].cpu().numpy()
    boundary_points = predictions['boundary_points'][0].cpu().numpy()  # [N_query, 40, 3]
    
    # Create masks
    num_queries = len(confidence)
    matched_mask = np.zeros(num_queries, dtype=bool)
    matched_mask[pred_idx.cpu().numpy()] = True
    
    # GT info
    gt_boundaries = targets['boundary_points'][0, tgt_idx].cpu().numpy()  # [N_matched, 40, 3]
    
    return {
        'confidence': confidence,
        'matched_mask': matched_mask,
        'pred_idx': pred_idx.cpu().numpy(),
        'tgt_idx': tgt_idx.cpu().numpy(),
        'bev_coords': bev_coords,
        'boundary_points': boundary_points,
        'gt_boundaries': gt_boundaries,
        'num_gt': targets['element_mask'][0].sum().item(),
    }


def analyze_confidence_distribution(all_results, output_dir):
    """Analyze confidence distribution for matched vs unmatched"""
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # Aggregate all samples
    all_confidence = []
    all_matched = []
    
    for result in all_results:
        all_confidence.extend(result['confidence'].tolist())
        all_matched.extend(result['matched_mask'].tolist())
    
    all_confidence = np.array(all_confidence)
    all_matched = np.array(all_matched)
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # 1. Confidence histogram
    ax = axes[0]
    ax.hist(all_confidence, bins=50, edgecolor='black', alpha=0.7)
    ax.set_xlabel('Confidence')
    ax.set_ylabel('Count')
    ax.set_title('Overall Confidence Distribution')
    ax.grid(True, alpha=0.3)
    
    # 2. Matched vs Unmatched confidence
    ax = axes[1]
    matched_conf = all_confidence[all_matched]
    unmatched_conf = all_confidence[~all_matched]
    
    ax.hist(matched_conf, bins=30, alpha=0.6, label=f'Matched (n={len(matched_conf)})', color='green')
    ax.hist(unmatched_conf, bins=30, alpha=0.6, label=f'Unmatched (n={len(unmatched_conf)})', color='red')
    ax.set_xlabel('Confidence')
    ax.set_ylabel('Count')
    ax.set_title('Confidence: Matched vs Unmatched')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. Summary statistics
    ax = axes[2]
    ax.axis('off')
    
    summary_text = f"""
CONFIDENCE ANALYSIS
===================

Total queries analyzed: {len(all_confidence)}

MATCHED QUERIES:
  Count: {all_matched.sum()} ({100*all_matched.mean():.1f}%)
  Mean confidence: {matched_conf.mean():.4f}
  
UNMATCHED QUERIES:
  Count: {(~all_matched).sum()} ({100*(~all_matched).mean():.1f}%)
  Mean confidence: {unmatched_conf.mean():.4f}
  
HIGH-CONFIDENCE UNMATCHED (>0.5):
  Count: {((all_confidence > 0.5) & (~all_matched)).sum()}
"""
    ax.text(0.05, 0.95, summary_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(output_dir / 'confidence_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_dir / 'confidence_analysis.png'}")
    
    return {
        'matched_conf_mean': matched_conf.mean(),
        'unmatched_conf_mean': unmatched_conf.mean(),
    }


def analyze_high_confidence_unmatched(all_results, output_dir, conf_threshold=0.5):
    """Analyze high-confidence unmatched queries - are they duplicates?"""
    output_dir = Path(output_dir)
    
    all_high_conf_analysis = []
    
    for sample_idx, result in enumerate(all_results):
        confidence = result['confidence']
        matched_mask = result['matched_mask']
        bev_coords = result['bev_coords']
        boundary_points = result['boundary_points']
        pred_idx = result['pred_idx']
        gt_boundaries = result['gt_boundaries']
        
        # High-confidence unmatched queries
        high_conf_unmatched = (confidence > conf_threshold) & (~matched_mask)
        high_conf_unmatched_idx = np.where(high_conf_unmatched)[0]
        
        if len(high_conf_unmatched_idx) == 0:
            continue
        
        # For each high-conf unmatched query, find nearest matched query
        matched_coords = bev_coords[matched_mask]
        unmatched_coords = bev_coords[high_conf_unmatched]
        
        if len(matched_coords) == 0:
            continue
        
        # Distance to nearest matched query
        dist_matrix = cdist(unmatched_coords, matched_coords)
        nearest_matched_dist = dist_matrix.min(axis=1)
        nearest_matched_idx = dist_matrix.argmin(axis=1)
        
        # Boundary similarity to matched queries
        unmatched_boundaries = boundary_points[high_conf_unmatched_idx]  # [N_unmatched, 40, 3]
        matched_boundaries = boundary_points[matched_mask]  # [N_matched, 40, 3]
        
        for i, uidx in enumerate(high_conf_unmatched_idx):
            nearest_midx = nearest_matched_idx[i]
            
            # Boundary distance
            ub = unmatched_boundaries[i]  # [40, 3]
            mb = matched_boundaries[nearest_midx]  # [40, 3]
            boundary_dist = np.sqrt(((ub - mb) ** 2).sum(axis=-1).mean())
            
            all_high_conf_analysis.append({
                'sample_idx': sample_idx,
                'query_idx': uidx,
                'confidence': confidence[uidx],
                'bev_coord': bev_coords[uidx],
                'nearest_matched_dist': nearest_matched_dist[i],
                'boundary_similarity_dist': boundary_dist,
            })
    
    if len(all_high_conf_analysis) == 0:
        print("No high-confidence unmatched queries found!")
        return {}
    
    # Convert to arrays
    nearest_dists = np.array([a['nearest_matched_dist'] for a in all_high_conf_analysis])
    boundary_dists = np.array([a['boundary_similarity_dist'] for a in all_high_conf_analysis])
    confidences = np.array([a['confidence'] for a in all_high_conf_analysis])
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # 1. Distance to nearest matched query
    ax = axes[0, 0]
    ax.hist(nearest_dists, bins=30, edgecolor='black', alpha=0.7)
    ax.axvline(5, color='red', linestyle='--', label='5m threshold')
    ax.set_xlabel('Distance to Nearest Matched Query (m)')
    ax.set_ylabel('Count')
    ax.set_title(f'High-Conf Unmatched ({len(nearest_dists)} queries)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    close_count = (nearest_dists < 5).sum()
    ax.text(0.95, 0.95, f'<5m: {close_count} ({100*close_count/len(nearest_dists):.1f}%)',
            transform=ax.transAxes, ha='right', va='top', fontsize=10,
            bbox=dict(facecolor='yellow', alpha=0.5))
    
    # 2. Boundary similarity distance
    ax = axes[0, 1]
    ax.hist(boundary_dists, bins=30, edgecolor='black', alpha=0.7, color='orange')
    ax.axvline(3, color='red', linestyle='--', label='3m threshold (duplicate)')
    ax.set_xlabel('Boundary Distance to Nearest Matched (m)')
    ax.set_ylabel('Count')
    ax.set_title('Boundary Similarity')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    duplicate_count = (boundary_dists < 3).sum()
    ax.text(0.95, 0.95, f'<3m (duplicates): {duplicate_count} ({100*duplicate_count/len(boundary_dists):.1f}%)',
            transform=ax.transAxes, ha='right', va='top', fontsize=10,
            bbox=dict(facecolor='red', alpha=0.3))
    
    # 3. Scatter: boundary dist vs anchor dist
    ax = axes[1, 0]
    ax.scatter(nearest_dists, boundary_dists, c=confidences, cmap='RdYlGn', alpha=0.6)
    ax.plot([0, max(nearest_dists.max(), boundary_dists.max())], 
            [0, max(nearest_dists.max(), boundary_dists.max())], 'k--', alpha=0.3)
    ax.set_xlabel('Anchor Distance to Nearest Matched (m)')
    ax.set_ylabel('Boundary Distance to Nearest Matched (m)')
    ax.set_title('Anchor vs Boundary Similarity')
    ax.grid(True, alpha=0.3)
    
    # 4. Summary
    ax = axes[1, 1]
    ax.axis('off')
    
    summary_text = f"""
HIGH-CONFIDENCE UNMATCHED QUERY ANALYSIS
========================================
(Confidence threshold: {conf_threshold})

Total high-conf unmatched: {len(all_high_conf_analysis)}

SPATIAL PROXIMITY TO MATCHED QUERIES:
  Mean distance: {nearest_dists.mean():.2f}m
  <5m (potential duplicates): {(nearest_dists < 5).sum()} ({100*(nearest_dists < 5).mean():.1f}%)
  <10m: {(nearest_dists < 10).sum()} ({100*(nearest_dists < 10).mean():.1f}%)

BOUNDARY SIMILARITY:
  Mean boundary dist: {boundary_dists.mean():.2f}m
  <3m (likely duplicates): {(boundary_dists < 3).sum()} ({100*(boundary_dists < 3).mean():.1f}%)
  <5m: {(boundary_dists < 5).sum()} ({100*(boundary_dists < 5).mean():.1f}%)

DIAGNOSIS:
"""
    
    if (boundary_dists < 3).mean() > 0.3:
        summary_text += "  Many duplicates! Consider NMS or auxiliary loss.\n"
    if (nearest_dists < 5).mean() > 0.5:
        summary_text += "  Queries clustered near matched ones.\n"
    
    ax.text(0.05, 0.95, summary_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(output_dir / 'high_conf_unmatched_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_dir / 'high_conf_unmatched_analysis.png'}")
    
    return {
        'num_high_conf_unmatched': len(all_high_conf_analysis),
        'duplicate_ratio': (boundary_dists < 3).mean(),
        'close_to_matched_ratio': (nearest_dists < 5).mean(),
    }


def visualize_bev_queries(all_results, output_dir, sample_idx=0):
    """Visualize queries in BEV for a single sample"""
    output_dir = Path(output_dir)
    
    result = all_results[sample_idx]
    bev_coords = result['bev_coords']
    confidence = result['confidence']
    matched_mask = result['matched_mask']
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 1. Matched vs Unmatched
    ax = axes[0]
    unmatched = ~matched_mask
    ax.scatter(bev_coords[unmatched, 0], bev_coords[unmatched, 1], 
               c='red', s=20, alpha=0.5, label='Unmatched')
    ax.scatter(bev_coords[matched_mask, 0], bev_coords[matched_mask, 1], 
               c='green', s=50, alpha=0.8, label='Matched')
    ax.set_xlim(-50, 50)
    ax.set_ylim(-50, 50)
    ax.set_aspect('equal')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title(f'Sample {sample_idx}: Matched vs Unmatched')
    ax.legend()
    ax.plot(0, 0, 'k*', markersize=15)
    ax.grid(True, alpha=0.3)
    
    # 2. Confidence
    ax = axes[1]
    scatter = ax.scatter(bev_coords[:, 0], bev_coords[:, 1], 
                         c=confidence, cmap='RdYlGn', s=30, alpha=0.7,
                         vmin=0, vmax=1)
    plt.colorbar(scatter, ax=ax, label='Confidence')
    ax.set_xlim(-50, 50)
    ax.set_ylim(-50, 50)
    ax.set_aspect('equal')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title('Confidence by Position')
    ax.plot(0, 0, 'k*', markersize=15)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / f'bev_queries_sample_{sample_idx}.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_dir / f'bev_queries_sample_{sample_idx}.png'}")


def main():
    parser = argparse.ArgumentParser(description='Analyze unmatched queries')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--num_samples', type=int, default=10)
    parser.add_argument('--output_dir', type=str, default='unmatched_analysis')
    parser.add_argument('--conf_threshold', type=float, default=0.5,
                        help='Confidence threshold for high-conf unmatched analysis')
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    print("="*80)
    print("Unmatched Query Analysis")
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
    
    # Initialize criterion for matching
    criterion = MapReconstructionLoss(
        weight_geom=5.0,
        weight_subtype=2.0,
        weight_turn=1.0,
        weight_speed=1.0,
        weight_conf=1.0,
    ).to(device)
    
    # Analyze samples
    print(f"\n3. Analyzing {args.num_samples} samples...")
    all_results = []
    
    for sample_idx in range(min(args.num_samples, len(dataset))):
        print(f"   Sample {sample_idx+1}/{args.num_samples}", end='\r')
        
        sample = dataset[sample_idx]
        batch = collate_fn([sample])
        
        result = analyze_sample(model, batch, device, criterion)
        all_results.append(result)
    
    print()
    
    # Confidence analysis
    print(f"\n4. Analyzing confidence distribution...")
    conf_stats = analyze_confidence_distribution(all_results, output_dir)
    
    # High-confidence unmatched analysis
    print(f"\n5. Analyzing high-confidence unmatched queries...")
    unmatched_stats = analyze_high_confidence_unmatched(all_results, output_dir, args.conf_threshold)
    
    # BEV visualization for first sample
    print(f"\n6. Creating BEV visualizations...")
    visualize_bev_queries(all_results, output_dir, sample_idx=0)
    if len(all_results) > 1:
        visualize_bev_queries(all_results, output_dir, sample_idx=len(all_results)//2)
    
    # Final summary
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    
    print(f"\nConfidence:")
    print(f"  Matched conf mean: {conf_stats['matched_conf_mean']:.4f}")
    print(f"  Unmatched conf mean: {conf_stats['unmatched_conf_mean']:.4f}")
    
    if unmatched_stats:
        print(f"\nHigh-Confidence Unmatched (>{args.conf_threshold}):")
        print(f"  Count: {unmatched_stats['num_high_conf_unmatched']}")
        print(f"  Likely duplicates (<3m boundary dist): {100*unmatched_stats['duplicate_ratio']:.1f}%")
        print(f"  Close to matched (<5m): {100*unmatched_stats['close_to_matched_ratio']:.1f}%")
    
    print(f"\nOutput saved to: {output_dir.absolute()}")


if __name__ == '__main__':
    main()
