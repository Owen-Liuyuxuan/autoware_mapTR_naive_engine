#!/usr/bin/env python3
"""


Single Sample Sanity Check for BEVFormer Training Debug

This script loads a single sample, runs forward pass, and visualizes:
1. Camera images with projected GT map elements
2. BEV reference points before projection
3. Projected reference points on images
4. Predicted vs GT map elements in BEV
5. Attention weights heatmap

Usage (from bevformer_map/ directory):
    python tools/debug/debug_single_sample.py --data_path /path/to/extracted_data.json --sample_idx 0
"""

import sys
import os
# Add working directory (bevformer_map/) to path when running as script
sys.path.insert(0, os.getcwd())

import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import argparse
from pathlib import Path

from data.dataset import BEVMapDataset, collate_fn
from models.bevformer_map_model import BEVFormerMapPredictor, build_bevformer_map_predictor
from data.transforms import BEVMapTransforms


def project_3d_to_2d(points_3d, K, T_cam_to_ego, img_w, img_h):
    """
    Project 3D points in ego frame to 2D image coordinates
    
    Args:
        points_3d: [N, 3] points in ego frame
        K: [3, 3] camera intrinsics
        T_cam_to_ego: [4, 4] camera to ego transform
        img_w, img_h: image dimensions
    
    Returns:
        points_2d: [N, 2] image coordinates
        valid_mask: [N] bool mask for points in front of camera and in image
    """
    # Transform to camera frame (ego to camera)
    T_ego_to_cam = np.linalg.inv(T_cam_to_ego)
    
    # Convert to homogeneous
    N = points_3d.shape[0]
    points_homo = np.ones((N, 4))
    points_homo[:, :3] = points_3d
    
    # Transform to camera frame
    points_cam = (T_ego_to_cam @ points_homo.T).T  # [N, 4]
    
    # Check if points are in front of camera
    valid_depth = points_cam[:, 2] > 0.1
    
    # Project to image
    points_2d_homo = (K @ points_cam[:, :3].T).T  # [N, 3]
    points_2d = points_2d_homo[:, :2] / (points_2d_homo[:, 2:3] + 1e-8)
    
    # Check if in image bounds
    valid_x = (points_2d[:, 0] >= 0) & (points_2d[:, 0] < img_w)
    valid_y = (points_2d[:, 1] >= 0) & (points_2d[:, 1] < img_h)
    valid_mask = valid_depth & valid_x & valid_y
    
    return points_2d, valid_mask


def visualize_camera_with_projections(image, gt_boundaries, ref_points_2d, camera_name, save_path):
    """Visualize camera image with projected GT boundaries and reference points"""
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    
    # Show image
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    
    # Plot GT boundaries
    for boundary in gt_boundaries:
        if len(boundary) > 0:
            ax.plot(boundary[:, 0], boundary[:, 1], 'g-', linewidth=2, alpha=0.7, label='GT Boundary')
    
    # Plot reference points (color by height)
    if ref_points_2d is not None and len(ref_points_2d) > 0:
        ax.scatter(ref_points_2d[:, 0], ref_points_2d[:, 1], c='r', s=1, alpha=0.3, label='Ref Points')
    
    ax.set_title(f'{camera_name} - GT Boundaries and Reference Points')
    ax.legend()
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def visualize_bev_comparison(gt_boundaries, pred_boundaries, bev_range, save_path):
    """Visualize GT vs predicted boundaries in BEV"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    
    # GT
    ax = axes[0]
    for boundary in gt_boundaries:
        number_of_boundary_points = len(boundary)
        single_side_length = number_of_boundary_points // 2
        if len(boundary) > 0:
            ax.plot(boundary[:single_side_length, 0], boundary[:single_side_length, 1], 'g-', linewidth=2, label='GT')
            ax.plot(boundary[single_side_length:, 0], boundary[single_side_length:, 1], 'g-', linewidth=2, label='GT')
    ax.set_xlim(bev_range[0], bev_range[1])
    ax.set_ylim(bev_range[0], bev_range[1])
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_title('Ground Truth Map Elements (BEV)')
    ax.set_xlabel('X (forward, m)')
    ax.set_ylabel('Y (left, m)')
    
    # Add ego vehicle marker
    ax.plot(0, 0, 'ro', markersize=10, label='Ego')
    ax.arrow(0, 0, 5, 0, head_width=1, head_length=1, fc='r', ec='r')
    
    # Predictions
    ax = axes[1]
    if pred_boundaries is not None:
        for boundary in pred_boundaries:
            number_of_boundary_points = len(boundary)
            single_side_length = number_of_boundary_points // 2
            if len(boundary) > 0:
                ax.plot(boundary[:single_side_length, 0], boundary[:single_side_length, 1], 'b-', linewidth=2, label='Pred')
                ax.plot(boundary[single_side_length:, 0], boundary[single_side_length:, 1], 'b-', linewidth=2, label='Pred')
    ax.set_xlim(bev_range[0], bev_range[1])
    ax.set_ylim(bev_range[0], bev_range[1])
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_title('Predicted Map Elements (BEV)')
    ax.set_xlabel('X (forward, m)')
    ax.set_ylabel('Y (left, m)')
    
    # Add ego vehicle marker
    ax.plot(0, 0, 'ro', markersize=10, label='Ego')
    ax.arrow(0, 0, 5, 0, head_width=1, head_length=1, fc='r', ec='r')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def visualize_bev_reference_points(bev_coords, gt_boundaries, bev_range, save_path):
    """Visualize BEV grid reference points with GT overlay"""
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    
    # Plot BEV grid points
    ax.scatter(bev_coords[:, 0], bev_coords[:, 1], c='gray', s=0.5, alpha=0.3, label='BEV Grid')
    
    # Plot GT boundaries
    for boundary in gt_boundaries:
        if len(boundary) > 0:
            ax.plot(boundary[:, 0], boundary[:, 1], 'g-', linewidth=2, label='GT')
    
    ax.set_xlim(bev_range[0], bev_range[1])
    ax.set_ylim(bev_range[0], bev_range[1])
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_title('BEV Reference Points with GT Overlay')
    ax.set_xlabel('X (forward, m)')
    ax.set_ylabel('Y (left, m)')
    
    # Add ego vehicle marker
    ax.plot(0, 0, 'ro', markersize=10, label='Ego')
    ax.arrow(0, 0, 5, 0, head_width=1, head_length=1, fc='r', ec='r')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def main():
    parser = argparse.ArgumentParser(description='Debug single sample from dataset')
    parser.add_argument('--data_path', type=str, 
                        default='/media/ukenryu/external_ssd/map_extract_learn/extracted_data.json',
                        help='Path to extracted_data.json')
    parser.add_argument('--sample_idx', type=int, default=0, help='Sample index to debug')
    parser.add_argument('--output_dir', type=str, default='debug_output', help='Output directory')
    parser.add_argument('--checkpoint', type=str, default=None, help='Model checkpoint (optional)')
    parser.add_argument('--confidence_threshold', type=float, default=0.6,
                        help='Confidence threshold for filtering predictions')
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    print("="*80)
    print("BEVFormer Single Sample Debug")
    print("="*80)
    
    # Load dataset
    print(f"\n1. Loading dataset from {args.data_path}...")
    dataset = BEVMapDataset(
        data_json_path=args.data_path,
        transform=BEVMapTransforms(training=False),  # No augmentation for debug
        training=False
    )
    
    print(f"   Dataset size: {len(dataset)} samples")
    print(f"   Debugging sample index: {args.sample_idx}")
    
    # Get single sample
    print(f"\n2. Loading sample {args.sample_idx}...")
    sample = dataset[args.sample_idx]
    
    # Print sample info
    print(f"   Images shape: {sample['images'].shape}")  # [N_cam, 3, H, W]
    print(f"   Camera intrinsics shape: {sample['camera_intrinsics'].shape}")  # [N_cam, 3, 3]
    print(f"   Camera extrinsics shape: {sample['camera_extrinsics'].shape}")  # [N_cam, 4, 4]
    print(f"   GT boundary points shape: {sample['map_elements']['boundary_points'].shape}")  # [N_elem, 40, 2]
    print(f"   GT element mask: {sample['map_elements']['element_mask'].sum().item()} valid elements")
    
    # Extract GT boundaries for visualization
    gt_boundary_points = sample['map_elements']['boundary_points'].numpy()  # [N_elem, 40, 2]
    gt_element_mask = sample['map_elements']['element_mask'].numpy()  # [N_elem]
    gt_boundaries = []
    for i in range(len(gt_element_mask)):
        if gt_element_mask[i]:
            # Split into left and right boundaries (20 points each)
            boundary = gt_boundary_points[i]  # [40, 2]
            gt_boundaries.append(boundary)
    
    print(f"   Valid GT boundaries: {len(gt_boundaries)}")
    
    # Initialize model
    print(f"\n3. Initializing model...")
    model = build_bevformer_map_predictor(
        config={
            'backbone': 'resnet50',
            'pretrained_backbone': False,  # Don't need pretrained for debug
            'bev_h': 200,
            'bev_w': 200,
            'bev_range': (-50.0, 50.0),
            'embed_dim': 256,
            'num_map_queries': 256
        }
    )
    
    if args.checkpoint:
        print(f"   Loading checkpoint from {args.checkpoint}...")
        checkpoint = torch.load(args.checkpoint, map_location='cpu')
        # Filter out deprecated spatial_cross_attention keys
        state_dict = {k: v for k, v in checkpoint['model_state_dict'].items() 
                      if 'spatial_cross_attention' not in k}
        model.load_state_dict(state_dict, strict=False)
    
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    print(f"   Model on device: {device}")
    
    # Prepare batch
    batch = collate_fn([sample])
    images = batch['images'].to(device)  # [1, N_cam, 3, H, W]
    camera_intrinsics = batch['camera_intrinsics'].to(device)  # [1, N_cam, 3, 3]
    camera_extrinsics = batch['camera_extrinsics'].to(device)  # [1, N_cam, 4, 4]
    
    # Run forward pass
    print(f"\n4. Running forward pass...")
    with torch.no_grad():
        predictions = model(images, camera_intrinsics, camera_extrinsics)
    
    print(f"   Predictions boundary_points shape: {predictions['boundary_points'].shape}")
    
    # Extract predictions
    pred_boundary_points = predictions['boundary_points'][0].cpu().numpy()  # [N_query, 40, 3]
    pred_subtypes_logits = predictions['subtypes_logits'][0].cpu().numpy()  # [N_query, num_classes]
    pred_confidence = predictions.get('confidence', None)
    
    # Confidence-based filtering
    if pred_confidence is not None:
        pred_confidence = pred_confidence[0].cpu().numpy()  # [N_query]
        pred_subtypes_probs = np.exp(pred_subtypes_logits) / np.exp(pred_subtypes_logits).sum(axis=-1, keepdims=True)
        # If explicit confidence exists, use it; otherwise fallback to max subtype prob
        conf_scores = pred_confidence
    else:
        pred_subtypes_probs = np.exp(pred_subtypes_logits) / np.exp(pred_subtypes_logits).sum(axis=-1, keepdims=True)
        conf_scores = pred_subtypes_probs.max(axis=-1)
    
    conf_thresh = args.confidence_threshold
    print(f"   Confidence range: [{conf_scores.min():.3f}, {conf_scores.max():.3f}] | threshold={conf_thresh}")
    
    pred_boundaries = []
    kept_conf = []
    for i in range(len(pred_boundary_points)):
        if conf_scores[i] < conf_thresh:
            continue
        boundary = pred_boundary_points[i][:, :2]  # keep XY for visualization
        # Additional sanity: non-zero and some variance
        if np.abs(boundary).max() > 0.1 and boundary.std() > 0.5:
            pred_boundaries.append(boundary)
            kept_conf.append(conf_scores[i])
    
    print(f"   Valid predicted boundaries after filtering: {len(pred_boundaries)}")
    if kept_conf:
        print(f"   Kept conf range: [{min(kept_conf):.3f}, {max(kept_conf):.3f}]")
    
    # Generate BEV coordinates for visualization (uniform grid)
    print(f"\n5. Generating BEV reference grid for visualization...")
    bev_h, bev_w = 200, 200
    bev_range = (-50.0, 50.0)
    x = np.linspace(bev_range[0], bev_range[1], bev_w)
    y = np.linspace(bev_range[0], bev_range[1], bev_h)
    xx, yy = np.meshgrid(x, y)
    bev_coords = np.stack([xx.flatten(), yy.flatten()], axis=-1)
    print(f"   BEV coords shape: {bev_coords.shape}")
    print(f"   BEV coords range: X=[{bev_coords[:, 0].min():.1f}, {bev_coords[:, 0].max():.1f}], "
          f"Y=[{bev_coords[:, 1].min():.1f}, {bev_coords[:, 1].max():.1f}]")
    
    # Visualize BEV reference points with GT
    print(f"\n6. Visualizing BEV reference points...")
    visualize_bev_reference_points(
        bev_coords, gt_boundaries, (-50, 50),
        output_dir / f'sample_{args.sample_idx}_bev_reference_points.png'
    )
    
    # Visualize BEV comparison
    print(f"\n7. Visualizing BEV GT vs Predictions...")
    visualize_bev_comparison(
        gt_boundaries, pred_boundaries, (-50, 50),
        output_dir / f'sample_{args.sample_idx}_bev_comparison.png'
    )
    
    # Project GT boundaries to each camera
    print(f"\n8. Projecting GT boundaries to camera images...")
    camera_names = dataset.metadata['camera_names']
    num_cameras = len(camera_names)
    
    # Get original images (before normalization)
    frame = dataset.frames[args.sample_idx]
    base_dir = dataset.base_dir
    
    for cam_idx, camera_name in enumerate(camera_names):
        print(f"   Processing camera {cam_idx+1}/{num_cameras}: {camera_name}")
        
        # Load original image
        image_filename = frame['camera_images'][camera_name]
        image_path = Path(base_dir) / 'images' / image_filename
        image = cv2.imread(str(image_path))
        
        if image is None:
            print(f"   Warning: Failed to load image {image_path}")
            continue
        
        # Resize image to match the model's input size (360, 640)
        # The camera intrinsics from the dataset are already scaled for this size
        image = cv2.resize(image, (640, 360))  # cv2.resize expects (width, height)
        
        # Get camera parameters (already scaled for resized image)
        K = camera_intrinsics[0, cam_idx].cpu().numpy()  # [3, 3]
        T_cam_to_ego = camera_extrinsics[0, cam_idx].cpu().numpy()  # [4, 4]
        
        img_h, img_w = image.shape[:2]  # Should be (360, 640)
        
        # Project GT boundaries (already have XYZ coordinates)
        gt_boundaries_2d = []
        for boundary_3d in gt_boundaries:
            # boundary_3d already has XYZ coordinates from dataset
            points_2d, valid_mask = project_3d_to_2d(boundary_3d, K, T_cam_to_ego, img_w, img_h)
            
            if valid_mask.sum() > 2:  # At least 2 points visible
                gt_boundaries_2d.append(points_2d[valid_mask])
        
        # Sample some reference points to project (not all 40k points)
        # Use multiple heights for visualization
        sample_indices = np.random.choice(len(bev_coords), min(50000, len(bev_coords)), replace=False)
        ref_points_sample = bev_coords[sample_indices]
        
        # Use fixed reference heights for visualization (similar to typical driving scenarios)
        ref_heights = np.array([-3.0, -1.5, 0.0, 1.5])  # Ground level to typical camera height
        print(f"   Reference heights: {ref_heights}")
        ref_points_3d_list = []
        for z in ref_heights:
            ref_points_with_z = np.column_stack([ref_points_sample, np.full(len(ref_points_sample), z)])
            ref_points_3d_list.append(ref_points_with_z)
        ref_points_3d = np.concatenate(ref_points_3d_list, axis=0)
        
        ref_points_2d, ref_valid = project_3d_to_2d(ref_points_3d, K, T_cam_to_ego, img_w, img_h)
        ref_points_2d_valid = ref_points_2d[ref_valid] if ref_valid.sum() > 0 else None
        
        # Visualize
        visualize_camera_with_projections(
            image, gt_boundaries_2d, ref_points_2d_valid, camera_name,
            output_dir / f'sample_{args.sample_idx}_camera_{camera_name}.png'
        )
    
    print(f"\n{'='*80}")
    print("Debug complete! Check output directory:")
    print(f"  {output_dir.absolute()}")
    print("="*80)
    
    # Print diagnostic summary
    print("\nDiagnostic Summary:")
    print(f"  - GT elements: {len(gt_boundaries)}")
    print(f"  - Predicted elements: {len(pred_boundaries)}")
    print(f"  - BEV grid points: {len(bev_coords)}")
    print(f"  - BEV range: [{bev_coords[:, 0].min():.1f}, {bev_coords[:, 0].max():.1f}] x "
          f"[{bev_coords[:, 1].min():.1f}, {bev_coords[:, 1].max():.1f}] meters")
    
    if len(pred_boundaries) == 0:
        print("\n⚠️  WARNING: No predicted boundaries! Model may not be learning.")
    
    if len(gt_boundaries) > 0 and len(pred_boundaries) > 0:
        # Compute rough Chamfer distance (use only XY coordinates)
        gt_all = np.concatenate(gt_boundaries, axis=0)[:, :2]  # Take only XY
        pred_all = np.concatenate(pred_boundaries, axis=0)[:, :2]  # Take only XY
        
        # Sample for efficiency
        if len(gt_all) > 1000:
            gt_all = gt_all[np.random.choice(len(gt_all), 1000, replace=False)]
        if len(pred_all) > 1000:
            pred_all = pred_all[np.random.choice(len(pred_all), 1000, replace=False)]
        
        # Compute distances
        from scipy.spatial.distance import cdist
        dist_matrix = cdist(gt_all, pred_all)
        chamfer = (dist_matrix.min(axis=1).mean() + dist_matrix.min(axis=0).mean()) / 2
        print(f"  - Approximate Chamfer distance: {chamfer:.2f} meters")


if __name__ == '__main__':
    main()

