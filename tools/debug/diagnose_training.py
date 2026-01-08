"""Comprehensive training diagnosis tool

Usage (from bevformer_map/ directory):
    python tools/debug/diagnose_training.py --checkpoint /path/to/checkpoint.pth --data_path /path/to/data.json
"""

import sys
import os
# Add working directory (bevformer_map/) to path when running as script
sys.path.insert(0, os.getcwd())

import torch
import argparse
import json
from pathlib import Path
from datetime import datetime

from models.bevformer_map_model import build_bevformer_map_predictor
from data.dataset import BEVMapDataset, collate_fn
from data.transforms import BEVMapTransforms
from losses.map_loss import MapReconstructionLoss

from diagnose_checkpoint import (
    analyze_predictions,
    analyze_loss_components,
    check_gradient_flow,
    analyze_matching,
)
from monitor_optimization import compute_optimization_metrics, check_optimization_health


def generate_markdown_report(
    checkpoint_path: str,
    checkpoint: dict,
    prediction_analysis: dict,
    loss_analysis: dict,
    gradient_analysis: dict,
    matching_analysis: dict,
    optimization_metrics: dict,
) -> str:
    """Generate markdown diagnostic report"""
    
    report = []
    report.append("# Training Diagnosis Report")
    report.append(f"\n**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append(f"\n**Checkpoint**: `{checkpoint_path}`")
    report.append("\n---\n")
    
    # 1. Training Progress
    report.append("## 1. Training Progress")
    report.append(f"\n- **Epoch**: {checkpoint.get('epoch', 'N/A')}")
    report.append(f"- **Global Step**: {checkpoint.get('global_step', 'N/A')}")
    report.append(f"- **Best Val Loss**: {checkpoint.get('best_val_loss', 'N/A'):.4f}")
    
    if 'args' in checkpoint:
        args = checkpoint['args']
        report.append(f"- **Learning Rate**: {args.get('lr', 'N/A')}")
        report.append(f"- **Batch Size**: {args.get('batch_size', 'N/A')}")
        report.append(f"- **Num Queries**: {args.get('num_queries', 'N/A')}")
    
    # 2. Prediction Quality
    report.append("\n## 2. Prediction Quality Analysis")
    
    # Boundary points
    boundary_stats = prediction_analysis['boundary_points']
    report.append("\n### Boundary Points")
    report.append(f"- **Mean XYZ**: [{boundary_stats['mean'][0]:.2f}, {boundary_stats['mean'][1]:.2f}, {boundary_stats['mean'][2]:.2f}]")
    report.append(f"- **Std XYZ**: [{boundary_stats['std'][0]:.2f}, {boundary_stats['std'][1]:.2f}, {boundary_stats['std'][2]:.2f}]")
    report.append(f"- **X Range**: [{boundary_stats['range_x'][0]:.2f}, {boundary_stats['range_x'][1]:.2f}] meters")
    report.append(f"- **Y Range**: [{boundary_stats['range_y'][0]:.2f}, {boundary_stats['range_y'][1]:.2f}] meters")
    report.append(f"- **Z Range**: [{boundary_stats['range_z'][0]:.2f}, {boundary_stats['range_z'][1]:.2f}] meters")
    report.append(f"- **Point Variance**: {boundary_stats['point_variance']:.4f}")
    
    if boundary_stats['is_degenerate']:
        report.append("\n⚠️ **WARNING**: Predictions appear degenerate (all points at similar locations)")
    else:
        report.append("\n✅ Predictions show spatial diversity")
    
    # Subtypes
    subtype_stats = prediction_analysis['subtypes']
    report.append("\n### Subtype Classification")
    report.append(f"- **Entropy**: {subtype_stats['entropy']:.3f}")
    report.append(f"- **Mean Max Probability**: {subtype_stats['max_prob_mean']:.3f}")
    
    if subtype_stats['is_uniform']:
        report.append("\n⚠️ **WARNING**: Subtype predictions are too uniform (high entropy)")
    elif subtype_stats['is_confident']:
        report.append("\n✅ Subtype predictions are confident")
    else:
        report.append("\n⚠️ Subtype predictions have moderate confidence")
    
    # Turn directions
    turn_stats = prediction_analysis['turn_directions']
    report.append("\n### Turn Direction Classification")
    report.append(f"- **Entropy**: {turn_stats['entropy']:.3f}")
    report.append(f"- **Mean Max Probability**: {turn_stats['max_prob_mean']:.3f}")
    
    if turn_stats['is_confident']:
        report.append("\n✅ Turn direction predictions are confident")
    
    # Speed limits
    speed_stats = prediction_analysis['speed_limits']
    report.append("\n### Speed Limits")
    report.append(f"- **Mean**: {speed_stats['mean']:.3f}")
    report.append(f"- **Std**: {speed_stats['std']:.3f}")
    report.append(f"- **Range**: [{speed_stats['min']:.3f}, {speed_stats['max']:.3f}]")
    
    # Query utilization
    query_stats = prediction_analysis['query_utilization']
    report.append("\n### Query Utilization")
    report.append(f"- **Total Queries**: {query_stats['total_queries']}")
    report.append(f"- **Active Queries**: {query_stats['active_queries']}")
    report.append(f"- **Utilization**: {query_stats['utilization']:.1%}")
    
    if query_stats['utilization'] < 0.5:
        report.append(f"\n⚠️ **WARNING**: Low query utilization ({query_stats['utilization']:.1%}) - consider reducing num_queries")
    elif query_stats['utilization'] > 0.9:
        report.append(f"\n⚠️ **WARNING**: Very high query utilization ({query_stats['utilization']:.1%}) - may need more queries")
    else:
        report.append("\n✅ Query utilization is reasonable")
    
    # 3. Loss Component Analysis
    report.append("\n## 3. Loss Component Analysis")
    report.append("\n| Component | Mean | Std | Min | Max | Ratio |")
    report.append("|-----------|------|-----|-----|-----|-------|")
    
    for key in ['loss_geom', 'loss_subtype', 'loss_turn', 'loss_speed']:
        stats = loss_analysis[key]
        ratio = loss_analysis['loss_ratios'][key]
        report.append(f"| {key} | {stats['mean']:.4f} | {stats['std']:.4f} | {stats['min']:.4f} | {stats['max']:.4f} | {ratio:.3f} |")
    
    # Check for imbalanced losses
    ratios = loss_analysis['loss_ratios']
    max_ratio = max(ratios.values())
    min_ratio = min(ratios.values())
    
    if max_ratio / min_ratio > 10.0:
        report.append(f"\n⚠️ **WARNING**: Large loss imbalance ({max_ratio/min_ratio:.1f}x) - consider adjusting loss weights")
    else:
        report.append("\n✅ Loss components are relatively balanced")
    
    # 4. Gradient Flow
    report.append("\n## 4. Gradient Flow Analysis")
    
    if gradient_analysis['num_zero_grad_params'] > 0:
        report.append(f"\n⚠️ **WARNING**: {gradient_analysis['num_zero_grad_params']} parameters have no gradients")
    else:
        report.append("\n✅ All parameters receive gradients")
    
    report.append("\n### Per-Module Gradient Statistics")
    report.append("\n| Module | Grad Norm | Param Norm | Update Ratio |")
    report.append("|--------|-----------|------------|--------------|")
    
    for module_name, stats in gradient_analysis['module_stats'].items():
        report.append(f"| {module_name} | {stats['total_grad_norm']:.4e} | {stats['total_param_norm']:.4e} | {stats['update_ratio']:.4e} |")
    
    # 5. Hungarian Matching
    report.append("\n## 5. Hungarian Matching Analysis")
    
    match_stats = matching_analysis['matches_per_sample']
    report.append(f"\n- **Mean Matches per Sample**: {match_stats['mean']:.1f} ± {match_stats['std']:.1f}")
    report.append(f"- **Range**: [{match_stats['min']}, {match_stats['max']}]")
    
    query_util = matching_analysis['query_utilization']
    report.append(f"\n- **Total Queries**: {query_util['total_queries']}")
    report.append(f"- **Matched Queries**: {query_util['matched_queries']}")
    report.append(f"- **Never Matched**: {query_util['never_matched_queries']}")
    
    if query_util['never_matched_queries'] > query_util['total_queries'] * 0.3:
        report.append(f"\n⚠️ **WARNING**: {query_util['never_matched_queries']} queries are never matched - wasted capacity")
    
    # 6. Optimization Health
    report.append("\n## 6. Optimization Health")
    
    report.append(f"\n- **Gradient Norm**: {optimization_metrics['grad_norm']:.4e}")
    if 'param_norm' in optimization_metrics:
        report.append(f"- **Parameter Norm**: {optimization_metrics['param_norm']:.4e}")
        report.append(f"- **Update Ratio**: {optimization_metrics['update_ratio']:.4e}")
    
    # Check health
    warnings = check_optimization_health(optimization_metrics)
    if warnings:
        report.append("\n### Health Warnings")
        for warning in warnings:
            report.append(f"- {warning}")
    
    # 7. Recommendations
    report.append("\n## 7. Recommendations")
    
    recommendations = []
    
    # Based on predictions
    if boundary_stats['is_degenerate']:
        recommendations.append("🔧 **Model Architecture**: Predictions are degenerate. Check if model is learning or stuck in local minimum.")
    
    if subtype_stats['is_uniform']:
        recommendations.append("🔧 **Subtype Loss**: Increase weight for subtype classification loss")
    
    if query_stats['utilization'] < 0.5:
        recommendations.append(f"🔧 **Model Capacity**: Reduce num_queries from {query_stats['total_queries']} to ~{int(query_stats['total_queries'] * 0.6)}")
    
    # Based on losses
    if max_ratio / min_ratio > 10.0:
        dominant_loss = max(ratios.keys(), key=lambda k: ratios[k])
        recommendations.append(f"🔧 **Loss Weights**: {dominant_loss} dominates - decrease its weight or increase others")
    
    # Based on gradients
    if optimization_metrics['grad_norm'] < 1e-4:
        recommendations.append("🔧 **Learning Rate**: Gradient norm very small - consider increasing learning rate")
    elif optimization_metrics['grad_norm'] > 1e2:
        recommendations.append("🔧 **Learning Rate**: Gradient norm very large - consider decreasing learning rate or adding gradient clipping")
    
    if 'update_ratio' in optimization_metrics:
        if optimization_metrics['update_ratio'] < 1e-4:
            recommendations.append("🔧 **Learning Rate**: Update ratio too small - increase learning rate")
        elif optimization_metrics['update_ratio'] > 1e-2:
            recommendations.append("🔧 **Learning Rate**: Update ratio too large - decrease learning rate")
    
    # Based on matching
    if query_util['never_matched_queries'] > query_util['total_queries'] * 0.3:
        recommendations.append("🔧 **Model Capacity**: Many queries never matched - reduce num_queries or adjust matcher costs")
    
    if recommendations:
        for rec in recommendations:
            report.append(f"\n{rec}")
    else:
        report.append("\n✅ No major issues detected - training appears healthy")
    
    return "\n".join(report)


def main():
    parser = argparse.ArgumentParser(description='Comprehensive training diagnosis')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to checkpoint file')
    parser.add_argument('--data', type=str, required=True,
                        help='Path to data JSON')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size')
    parser.add_argument('--num_samples', type=int, default=50,
                        help='Number of samples to analyze')
    parser.add_argument('--output', type=str, default=None,
                        help='Output markdown file')
    
    args = parser.parse_args()
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load checkpoint
    print(f"\nLoading checkpoint from {args.checkpoint}")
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
    print(f"\nLoading dataset from {args.data}")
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
        num_workers=0,
        collate_fn=collate_fn,
    )
    
    print(f"Dataset: {len(dataset)} samples")
    
    # Create loss criterion
    criterion = MapReconstructionLoss()
    
    # Run diagnostics
    print("\n" + "=" * 80)
    print("RUNNING DIAGNOSTICS")
    print("=" * 80)
    
    print("\n1. Analyzing predictions...")
    prediction_analysis = analyze_predictions(model, dataloader, device, args.num_samples)
    
    print("2. Analyzing loss components...")
    loss_analysis = analyze_loss_components(model, criterion, dataloader, device, args.num_samples)
    
    print("3. Checking gradient flow...")
    gradient_analysis = check_gradient_flow(model, criterion, dataloader, device)
    
    print("4. Analyzing Hungarian matching...")
    matching_analysis = analyze_matching(model, criterion, dataloader, device, args.num_samples)
    
    print("5. Computing optimization metrics...")
    # Get one batch for optimization metrics
    batch = next(iter(dataloader))
    images = batch['images'].to(device)
    camera_intrinsics = batch['camera_intrinsics'].to(device)
    camera_extrinsics = batch['camera_extrinsics'].to(device)
    map_elements = {k: v.to(device) for k, v in batch['map_elements'].items()}
    
    model.zero_grad()
    predictions = model(images, camera_intrinsics, camera_extrinsics)
    losses = criterion(predictions, map_elements)
    losses['loss'].backward()
    
    optimization_metrics = compute_optimization_metrics(model, losses['loss'], compute_param_stats=True)
    
    # Generate report
    print("\n6. Generating report...")
    report = generate_markdown_report(
        args.checkpoint,
        checkpoint,
        prediction_analysis,
        loss_analysis,
        gradient_analysis,
        matching_analysis,
        optimization_metrics,
    )
    
    # Print to console
    print("\n" + "=" * 80)
    print(report)
    print("=" * 80)
    
    # Save to file
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            f.write(report)
        print(f"\nReport saved to {args.output}")


if __name__ == '__main__':
    main()

