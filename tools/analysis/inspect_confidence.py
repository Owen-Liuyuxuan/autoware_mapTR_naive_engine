#!/usr/bin/env python3
"""
Inspect Confidence and Classification Issues in Trained Checkpoints

This script loads a checkpoint and performs detailed analysis:
1. Confidence distribution across all queries
2. Subtype logits and probabilities (top-k, entropy)
3. Matched vs unmatched query statistics
4. Per-sample predictions with threshold sweeps
5. Loss component ratios and matcher costs

Usage (from bevformer_map/ directory):
    python tools/analysis/inspect_confidence.py --checkpoint /path/to/checkpoint.pth --data_path /path/to/data.json
"""

import sys
import os
# Add working directory (bevformer_map/) to path when running as script
sys.path.insert(0, os.getcwd())

import torch
import numpy as np
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt

from data.dataset import BEVMapDataset, collate_fn
from models.bevformer_map_model import BEVFormerMapPredictor
from losses.hungarian_matcher import HungarianMatcher
from data.transforms import BEVMapTransforms


def load_model_from_checkpoint(checkpoint_path):
    """Load model with correct configuration from checkpoint"""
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
        # Fallback
        args = checkpoint['args']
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
    state_dict = checkpoint['model_state_dict']
    state_dict = {k: v for k, v in state_dict.items() if 'spatial_cross_attention' not in k}
    model.load_state_dict(state_dict, strict=False)
    
    return model, config, checkpoint


def analyze_confidence_distribution(predictions, output_dir):
    """Analyze confidence score distribution"""
    print("\n" + "="*80)
    print("CONFIDENCE DISTRIBUTION ANALYSIS")
    print("="*80)
    
    confidence = predictions['confidence'].cpu().numpy()  # [num_queries]
    
    print(f"Shape: {confidence.shape}")
    print(f"Min:   {confidence.min():.6f}")
    print(f"Max:   {confidence.max():.6f}")
    print(f"Mean:  {confidence.mean():.6f}")
    print(f"Std:   {confidence.std():.6f}")
    print(f"Median: {np.median(confidence):.6f}")
    
    # Percentiles
    percentiles = [0, 10, 25, 50, 75, 90, 95, 99, 100]
    print(f"\nPercentiles:")
    for p in percentiles:
        val = np.percentile(confidence, p)
        print(f"  {p:3d}%: {val:.6f}")
    
    # Threshold counts
    thresholds = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    print(f"\nQueries above threshold:")
    for thresh in thresholds:
        count = (confidence > thresh).sum()
        pct = 100 * count / len(confidence)
        print(f"  > {thresh:.2f}: {count:4d} / {len(confidence)} ({pct:5.1f}%)")
    
    # Plot histogram
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    ax.hist(confidence, bins=50, edgecolor='black', alpha=0.7)
    ax.axvline(confidence.mean(), color='r', linestyle='--', label=f'Mean: {confidence.mean():.3f}')
    ax.axvline(np.median(confidence), color='g', linestyle='--', label=f'Median: {np.median(confidence):.3f}')
    ax.set_xlabel('Confidence Score')
    ax.set_ylabel('Number of Queries')
    ax.set_title('Confidence Distribution Across All Queries')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    save_path = output_dir / 'confidence_histogram.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nSaved: {save_path}")


def analyze_subtype_predictions(predictions, output_dir):
    """Analyze subtype classification logits and probabilities"""
    print("\n" + "="*80)
    print("SUBTYPE CLASSIFICATION ANALYSIS")
    print("="*80)
    
    logits = predictions['subtypes_logits'].cpu().numpy()  # [num_queries, num_classes]
    probs = np.exp(logits) / np.exp(logits).sum(axis=-1, keepdims=True)  # Softmax
    
    num_queries, num_classes = logits.shape
    print(f"Shape: {logits.shape}")
    print(f"Num classes: {num_classes}")
    
    # Analyze logit magnitudes
    print(f"\nLogit statistics:")
    print(f"  Min:  {logits.min():.3f}")
    print(f"  Max:  {logits.max():.3f}")
    print(f"  Mean: {logits.mean():.3f}")
    print(f"  Std:  {logits.std():.3f}")
    
    # Analyze probabilities
    max_probs = probs.max(axis=-1)
    pred_classes = probs.argmax(axis=-1)
    
    print(f"\nProbability statistics:")
    print(f"  Max prob - Min:    {max_probs.min():.6f}")
    print(f"  Max prob - Max:    {max_probs.max():.6f}")
    print(f"  Max prob - Mean:   {max_probs.mean():.6f}")
    print(f"  Max prob - Median: {np.median(max_probs):.6f}")
    
    # Entropy analysis
    entropy = -(probs * np.log(probs + 1e-10)).sum(axis=-1)
    print(f"\nEntropy statistics:")
    print(f"  Min:    {entropy.min():.6f}")
    print(f"  Max:    {entropy.max():.6f}")
    print(f"  Mean:   {entropy.mean():.6f}")
    print(f"  Median: {np.median(entropy):.6f}")
    
    # Class distribution
    print(f"\nPredicted class distribution:")
    unique, counts = np.unique(pred_classes, return_counts=True)
    for cls, count in zip(unique, counts):
        pct = 100 * count / num_queries
        print(f"  Class {cls:2d}: {count:4d} / {num_queries} ({pct:5.1f}%)")
    
    # Top-k probabilities for a few queries
    print(f"\nTop-3 probabilities for first 5 queries:")
    for q in range(min(5, num_queries)):
        top_k_indices = np.argsort(probs[q])[::-1][:3]
        top_k_probs = probs[q, top_k_indices]
        print(f"  Query {q}: classes {top_k_indices} -> probs {top_k_probs}")
    
    # Plot distributions
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Max probability histogram
    axes[0, 0].hist(max_probs, bins=50, edgecolor='black', alpha=0.7)
    axes[0, 0].set_xlabel('Max Probability')
    axes[0, 0].set_ylabel('Number of Queries')
    axes[0, 0].set_title('Max Subtype Probability Distribution')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Entropy histogram
    axes[0, 1].hist(entropy, bins=50, edgecolor='black', alpha=0.7)
    axes[0, 1].set_xlabel('Entropy')
    axes[0, 1].set_ylabel('Number of Queries')
    axes[0, 1].set_title('Subtype Prediction Entropy')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Class distribution
    axes[1, 0].bar(unique, counts)
    axes[1, 0].set_xlabel('Class Index')
    axes[1, 0].set_ylabel('Number of Predictions')
    axes[1, 0].set_title('Predicted Class Distribution')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Logit magnitude histogram
    axes[1, 1].hist(logits.flatten(), bins=50, edgecolor='black', alpha=0.7)
    axes[1, 1].set_xlabel('Logit Value')
    axes[1, 1].set_ylabel('Count')
    axes[1, 1].set_title('Subtype Logit Magnitude Distribution')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = output_dir / 'subtype_analysis.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nSaved: {save_path}")


def analyze_matching_behavior(predictions, targets, matcher, output_dir):
    """Analyze Hungarian matching behavior"""
    print("\n" + "="*80)
    print("HUNGARIAN MATCHING ANALYSIS")
    print("="*80)
    
    indices = matcher(predictions, targets)
    pred_idx, tgt_idx = indices[0]  # First batch
    
    num_queries = predictions['boundary_points'].shape[1]
    num_targets = targets['element_mask'].sum().item()
    num_matched = len(pred_idx)
    
    print(f"Total queries: {num_queries}")
    print(f"Valid targets: {num_targets}")
    print(f"Matched pairs: {num_matched}")
    print(f"Match rate: {100*num_matched/num_queries:.1f}%")
    print(f"Unmatched queries: {num_queries - num_matched}")
    
    # Analyze confidence of matched vs unmatched
    confidence = predictions['confidence'][0].cpu().numpy()
    matched_mask = np.zeros(num_queries, dtype=bool)
    matched_mask[pred_idx.cpu().numpy()] = True
    
    conf_matched = confidence[matched_mask]
    conf_unmatched = confidence[~matched_mask]
    
    print(f"\nConfidence of MATCHED queries:")
    print(f"  Mean: {conf_matched.mean():.6f}")
    print(f"  Std:  {conf_matched.std():.6f}")
    print(f"  Min:  {conf_matched.min():.6f}")
    print(f"  Max:  {conf_matched.max():.6f}")
    
    print(f"\nConfidence of UNMATCHED queries:")
    print(f"  Mean: {conf_unmatched.mean():.6f}")
    print(f"  Std:  {conf_unmatched.std():.6f}")
    print(f"  Min:  {conf_unmatched.min():.6f}")
    print(f"  Max:  {conf_unmatched.max():.6f}")
    
    print(f"\nSeparation: {abs(conf_matched.mean() - conf_unmatched.mean()):.6f}")
    if abs(conf_matched.mean() - conf_unmatched.mean()) < 0.1:
        print("⚠️  WARNING: Low separation between matched/unmatched confidences!")
    
    # Plot comparison
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    ax.hist(conf_matched, bins=30, alpha=0.5, label=f'Matched ({len(conf_matched)})', edgecolor='black')
    ax.hist(conf_unmatched, bins=30, alpha=0.5, label=f'Unmatched ({len(conf_unmatched)})', edgecolor='black')
    ax.axvline(conf_matched.mean(), color='blue', linestyle='--', alpha=0.7)
    ax.axvline(conf_unmatched.mean(), color='orange', linestyle='--', alpha=0.7)
    ax.set_xlabel('Confidence Score')
    ax.set_ylabel('Number of Queries')
    ax.set_title('Confidence: Matched vs Unmatched Queries')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    save_path = output_dir / 'confidence_matched_vs_unmatched.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nSaved: {save_path}")


def analyze_sample_with_thresholds(model, dataset, sample_idx, thresholds, device, output_dir):
    """Analyze how many predictions survive at different confidence thresholds"""
    print("\n" + "="*80)
    print(f"PER-SAMPLE ANALYSIS (Sample {sample_idx})")
    print("="*80)
    
    sample = dataset[sample_idx]
    batch = collate_fn([sample])
    
    images = batch['images'].to(device)
    camera_intrinsics = batch['camera_intrinsics'].to(device)
    camera_extrinsics = batch['camera_extrinsics'].to(device)
    
    with torch.no_grad():
        predictions = model(images, camera_intrinsics, camera_extrinsics)
    
    confidence = predictions['confidence'][0].cpu().numpy()
    boundary_points = predictions['boundary_points'][0].cpu().numpy()
    subtypes_logits = predictions['subtypes_logits'][0].cpu().numpy()
    
    # Ground truth info
    gt_mask = sample['map_elements']['element_mask'].numpy()
    num_gt = gt_mask.sum()
    
    print(f"Ground truth elements: {num_gt}")
    print(f"\nPredictions at different confidence thresholds:")
    
    threshold_counts = []
    for thresh in thresholds:
        above_thresh = (confidence > thresh).sum()
        pct = 100 * above_thresh / len(confidence)
        print(f"  > {thresh:.2f}: {above_thresh:4d} / {len(confidence)} ({pct:5.1f}%)")
        threshold_counts.append(above_thresh)
    
    # Plot threshold sweep
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    ax.plot(thresholds, threshold_counts, 'o-', linewidth=2, markersize=8)
    ax.axhline(num_gt, color='r', linestyle='--', label=f'GT elements: {num_gt}', linewidth=2)
    ax.set_xlabel('Confidence Threshold')
    ax.set_ylabel('Number of Predictions')
    ax.set_title(f'Predictions vs Confidence Threshold (Sample {sample_idx})')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    save_path = output_dir / f'sample_{sample_idx}_threshold_sweep.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nSaved: {save_path}")
    
    # Analyze subtype predictions for high-confidence queries
    print(f"\nSubtype analysis for queries with confidence > 0.1:")
    high_conf_mask = confidence > 0.1
    if high_conf_mask.sum() > 0:
        high_conf_logits = subtypes_logits[high_conf_mask]
        high_conf_probs = np.exp(high_conf_logits) / np.exp(high_conf_logits).sum(axis=-1, keepdims=True)
        max_probs = high_conf_probs.max(axis=-1)
        pred_classes = high_conf_probs.argmax(axis=-1)
        
        print(f"  Count: {high_conf_mask.sum()}")
        print(f"  Mean max prob: {max_probs.mean():.6f}")
        print(f"  Class distribution: {np.unique(pred_classes, return_counts=True)}")
    else:
        print(f"  No queries with confidence > 0.1!")


def main():
    parser = argparse.ArgumentParser(description='Inspect confidence issues in checkpoint')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to checkpoint')
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to extracted data JSON')
    parser.add_argument('--sample_idx', type=int, default=0,
                        help='Sample index to analyze in detail')
    parser.add_argument('--output_dir', type=str, default='confidence_inspection',
                        help='Output directory for plots')
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    print("="*80)
    print("CONFIDENCE INSPECTION TOOL")
    print("="*80)
    
    # Load model
    print(f"\n1. Loading model from {args.checkpoint}...")
    model, config, checkpoint = load_model_from_checkpoint(args.checkpoint)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()
    
    print(f"\nModel configuration:")
    for key, val in config.items():
        print(f"  {key}: {val}")
    
    # Model info
    print(f"\nModel type: DirectCrossAttentionDecoder")
    
    # Load dataset
    print(f"\n2. Loading dataset from {args.data_path}...")
    dataset = BEVMapDataset(
        data_json_path=args.data_path,
        transform=BEVMapTransforms(training=False),
        training=False
    )
    print(f"   Dataset size: {len(dataset)}")
    
    # Get a sample
    print(f"\n3. Running inference on sample {args.sample_idx}...")
    sample = dataset[args.sample_idx]
    batch = collate_fn([sample])
    
    images = batch['images'].to(device)
    camera_intrinsics = batch['camera_intrinsics'].to(device)
    camera_extrinsics = batch['camera_extrinsics'].to(device)
    targets = {k: v.to(device) for k, v in batch['map_elements'].items()}
    
    with torch.no_grad():
        predictions = model(images, camera_intrinsics, camera_extrinsics)
    
    # Run analyses
    analyze_confidence_distribution(predictions, output_dir)
    analyze_subtype_predictions(predictions, output_dir)
    
    # Analyze matching
    print(f"\n4. Analyzing Hungarian matching...")
    matcher = HungarianMatcher(
        cost_class=checkpoint['args'].get('matcher_cost_class', 1.0),
        cost_geom=checkpoint['args'].get('matcher_cost_geom', 5.0),
        cost_turn=checkpoint['args'].get('matcher_cost_turn', 1.0),
        cost_conf=checkpoint['args'].get('matcher_cost_conf', 2.0),
    )
    analyze_matching_behavior(predictions, targets, matcher, output_dir)
    
    # Threshold sweep
    print(f"\n5. Performing threshold sweep...")
    thresholds = [0.01, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    analyze_sample_with_thresholds(model, dataset, args.sample_idx, thresholds, device, output_dir)
    
    # Summary report
    print("\n" + "="*80)
    print("SUMMARY REPORT")
    print("="*80)
    
    confidence = predictions['confidence'][0].cpu().numpy()
    subtypes_logits = predictions['subtypes_logits'][0].cpu().numpy()
    probs = np.exp(subtypes_logits) / np.exp(subtypes_logits).sum(axis=-1, keepdims=True)
    
    report = {
        'checkpoint': str(args.checkpoint),
        'epoch': checkpoint['epoch'],
        'num_queries': config['num_map_queries'],
        'confidence': {
            'min': float(confidence.min()),
            'max': float(confidence.max()),
            'mean': float(confidence.mean()),
            'median': float(np.median(confidence)),
            'std': float(confidence.std()),
            'above_0.1': int((confidence > 0.1).sum()),
            'above_0.3': int((confidence > 0.3).sum()),
            'above_0.5': int((confidence > 0.5).sum()),
        },
        'subtypes': {
            'mean_max_prob': float(probs.max(axis=-1).mean()),
            'mean_entropy': float((-(probs * np.log(probs + 1e-10)).sum(axis=-1)).mean()),
        },
        'model_params': {
            'bev_range': config['bev_range'],
            'embed_dim': config['embed_dim'],
            'num_cameras': config.get('num_cameras', 11),
        }
    }
    
    report_path = output_dir / 'inspection_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\nReport saved to: {report_path}")
    print(f"Visualizations saved to: {output_dir}")
    print("="*80)


if __name__ == '__main__':
    main()

