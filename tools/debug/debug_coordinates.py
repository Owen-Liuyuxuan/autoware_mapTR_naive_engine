#!/usr/bin/env python3
"""


Coordinate System Verification for BEVFormer

Verifies that coordinate transformations are correct:
1. BEV grid coordinates (ego frame)
2. Camera extrinsics convention (camera-to-ego vs ego-to-camera)
3. Map element transformations (map frame to ego frame)

Usage (from bevformer_map/ directory):
    python tools/debug/debug_coordinates.py --data_path /path/to/extracted_data.json
"""

import sys
import os
# Add working directory (bevformer_map/) to path when running as script
sys.path.insert(0, os.getcwd())

import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import argparse
from pathlib import Path
import json

from data.dataset import BEVMapDataset


def visualize_coordinate_frames(camera_extrinsics, camera_names, save_path):
    """Visualize camera coordinate frames in 3D"""
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot ego frame at origin (using quiver instead of Arrow3D for compatibility)
    arrow_length = 2.0
    ax.quiver(0, 0, 0, arrow_length, 0, 0, color='r', arrow_length_ratio=0.2, linewidth=3, label='X (forward)')
    ax.quiver(0, 0, 0, 0, arrow_length, 0, color='g', arrow_length_ratio=0.2, linewidth=3, label='Y (left)')
    ax.quiver(0, 0, 0, 0, 0, arrow_length, color='b', arrow_length_ratio=0.2, linewidth=3, label='Z (up)')
    ax.text(arrow_length, 0, 0, 'X', color='r', fontsize=12, fontweight='bold')
    ax.text(0, arrow_length, 0, 'Y', color='g', fontsize=12, fontweight='bold')
    ax.text(0, 0, arrow_length, 'Z', color='b', fontsize=12, fontweight='bold')
    ax.text(0, 0, -0.5, 'EGO', fontsize=14, fontweight='bold')
    
    # Plot camera frames
    for i, (T, name) in enumerate(zip(camera_extrinsics, camera_names)):
        # Extract translation
        t = T[:3, 3]
        
        # Extract rotation axes
        R = T[:3, :3]
        x_axis = R[:, 0] * 0.5
        y_axis = R[:, 1] * 0.5
        z_axis = R[:, 2] * 0.5
        
        # Plot camera position
        ax.scatter(*t, c='k', s=100, marker='o')
        ax.text(t[0], t[1], t[2] + 0.3, name, fontsize=8)
        
        # Plot camera axes using quiver
        ax.quiver(t[0], t[1], t[2], x_axis[0], x_axis[1], x_axis[2],
                 color='r', alpha=0.5, arrow_length_ratio=0.3, linewidth=1.5)
        ax.quiver(t[0], t[1], t[2], y_axis[0], y_axis[1], y_axis[2],
                 color='g', alpha=0.5, arrow_length_ratio=0.3, linewidth=1.5)
        ax.quiver(t[0], t[1], t[2], z_axis[0], z_axis[1], z_axis[2],
                 color='b', alpha=0.5, arrow_length_ratio=0.3, linewidth=1.5)
    
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title('Camera Coordinate Frames in Ego Frame')
    ax.legend(loc='upper right')
    
    # Set equal aspect ratio
    max_range = 5
    ax.set_xlim([-max_range, max_range])
    ax.set_ylim([-max_range, max_range])
    ax.set_zlim([-1, max_range])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def visualize_camera_frustums_bev(camera_extrinsics, camera_intrinsics, camera_names, 
                                   gt_boundaries, save_path):
    """Visualize camera frustums in BEV view with GT map"""
    fig, ax = plt.subplots(1, 1, figsize=(12, 12))
    
    # Plot ego vehicle
    ax.plot(0, 0, 'ro', markersize=15, label='Ego', zorder=10)
    ax.arrow(0, 0, 5, 0, head_width=1, head_length=1, fc='r', ec='r', zorder=10)
    
    # Plot GT boundaries
    for boundary in gt_boundaries:
        if len(boundary) > 0:
            ax.plot(boundary[:, 0], boundary[:, 1], 'g-', linewidth=1.5, alpha=0.7)
    
    # Plot camera frustums
    colors = plt.cm.tab10(np.linspace(0, 1, len(camera_names)))
    
    for i, (T, K, name, color) in enumerate(zip(camera_extrinsics, camera_intrinsics, 
                                                  camera_names, colors)):
        # Camera position in ego frame
        cam_pos = T[:3, 3]
        
        # Plot camera position
        ax.plot(cam_pos[0], cam_pos[1], 'o', color=color, markersize=8, label=name)
        
        # Compute frustum corners at some distance (e.g., 30m)
        frustum_dist = 30.0
        
        # Image corners in normalized coordinates
        img_corners = np.array([
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1]
        ]) * [K[0, 2]*2, K[1, 2]*2, 1]  # Approximate image size
        
        # Unproject to 3D rays in camera frame
        K_inv = np.linalg.inv(K)
        rays_cam = (K_inv @ img_corners.T).T
        rays_cam = rays_cam / np.linalg.norm(rays_cam, axis=1, keepdims=True)
        rays_cam = rays_cam * frustum_dist
        
        # Transform to ego frame
        rays_ego = (T[:3, :3] @ rays_cam.T).T + T[:3, 3]
        
        # Draw frustum edges
        for j in range(4):
            next_j = (j + 1) % 4
            ax.plot([cam_pos[0], rays_ego[j, 0]], 
                   [cam_pos[1], rays_ego[j, 1]], 
                   color=color, alpha=0.3, linewidth=1)
            ax.plot([rays_ego[j, 0], rays_ego[next_j, 0]],
                   [rays_ego[j, 1], rays_ego[next_j, 1]],
                   color=color, alpha=0.3, linewidth=1)
    
    ax.set_xlim(-60, 60)
    ax.set_ylim(-60, 60)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('X (forward, m)')
    ax.set_ylabel('Y (left, m)')
    ax.set_title('Camera Frustums in BEV with GT Map')
    ax.legend(loc='upper right', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def test_projection_consistency(K, T_cam_to_ego, img_w, img_h):
    """Test if a known 3D point projects correctly"""
    print("\n  Testing projection consistency:")
    
    # Test point: 10m forward, 0m left, 0m up in ego frame
    point_ego = np.array([10.0, 0.0, 0.0, 1.0])
    
    # Transform to camera frame
    T_ego_to_cam = np.linalg.inv(T_cam_to_ego)
    point_cam = T_ego_to_cam @ point_ego
    
    print(f"    Point in ego frame: [{point_ego[0]:.2f}, {point_ego[1]:.2f}, {point_ego[2]:.2f}]")
    print(f"    Point in camera frame: [{point_cam[0]:.2f}, {point_cam[1]:.2f}, {point_cam[2]:.2f}]")
    
    # Check if in front of camera
    if point_cam[2] > 0:
        print(f"    ✓ Point is in front of camera (Z={point_cam[2]:.2f} > 0)")
    else:
        print(f"    ✗ Point is behind camera (Z={point_cam[2]:.2f} <= 0)")
        return False
    
    # Project to image
    point_2d_homo = K @ point_cam[:3]
    point_2d = point_2d_homo[:2] / point_2d_homo[2]
    
    print(f"    Projected to image: u={point_2d[0]:.1f}, v={point_2d[1]:.1f}")
    print(f"    Image size: {img_w} x {img_h}")
    
    # Check if in image bounds
    in_bounds = (0 <= point_2d[0] < img_w) and (0 <= point_2d[1] < img_h)
    if in_bounds:
        print(f"    ✓ Point is within image bounds")
    else:
        print(f"    ✗ Point is outside image bounds")
    
    return in_bounds


def verify_bev_grid_range(bev_coords, expected_range):
    """Verify BEV grid coordinates are in expected range"""
    print("\n  Verifying BEV grid range:")
    
    x_min, x_max = bev_coords[:, 0].min(), bev_coords[:, 0].max()
    y_min, y_max = bev_coords[:, 1].min(), bev_coords[:, 1].max()
    
    print(f"    Expected range: [{expected_range[0]}, {expected_range[1]}] x [{expected_range[0]}, {expected_range[1]}]")
    print(f"    Actual X range: [{x_min:.2f}, {x_max:.2f}]")
    print(f"    Actual Y range: [{y_min:.2f}, {y_max:.2f}]")
    
    # Check if close to expected
    x_ok = abs(x_min - expected_range[0]) < 1.0 and abs(x_max - expected_range[1]) < 1.0
    y_ok = abs(y_min - expected_range[0]) < 1.0 and abs(y_max - expected_range[1]) < 1.0
    
    if x_ok and y_ok:
        print(f"    ✓ BEV grid range is correct")
        return True
    else:
        print(f"    ✗ BEV grid range mismatch!")
        return False


def main():
    parser = argparse.ArgumentParser(description='Verify coordinate systems')
    parser.add_argument('--data_path', type=str,
                        default='/media/ukenryu/external_ssd/map_extract_learn/extracted_data.json',
                        help='Path to extracted_data.json')
    parser.add_argument('--sample_idx', type=int, default=0, help='Sample index to check')
    parser.add_argument('--output_dir', type=str, default='debug_output', help='Output directory')
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    print("="*80)
    print("Coordinate System Verification")
    print("="*80)
    
    # Load dataset
    print(f"\n1. Loading dataset...")
    dataset = BEVMapDataset(
        data_json_path=args.data_path,
        training=False
    )
    
    # Load metadata
    with open(args.data_path, 'r') as f:
        data = json.load(f)
    metadata = data['metadata']
    camera_names = metadata['camera_names']
    
    print(f"   Dataset: {len(dataset)} samples")
    print(f"   Cameras: {camera_names}")
    
    # Get sample
    sample = dataset[args.sample_idx]
    camera_intrinsics = sample['camera_intrinsics'].numpy()  # [N_cam, 3, 3]
    camera_extrinsics = sample['camera_extrinsics'].numpy()  # [N_cam, 4, 4]
    
    # Extract GT boundaries
    gt_boundary_points = sample['map_elements']['boundary_points'].numpy()
    gt_element_mask = sample['map_elements']['element_mask'].numpy()
    gt_boundaries = [gt_boundary_points[i] for i in range(len(gt_element_mask)) if gt_element_mask[i]]
    
    # Check 1: BEV Grid Coordinates
    print(f"\n2. Checking BEV Grid Coordinates...")
    bev_h, bev_w = 200, 200
    bev_range = (-50.0, 50.0)
    x = np.linspace(bev_range[0], bev_range[1], bev_w)
    y = np.linspace(bev_range[0], bev_range[1], bev_h)
    xx, yy = np.meshgrid(x, y)
    bev_coords = np.stack([xx.flatten(), yy.flatten()], axis=-1)
    
    verify_bev_grid_range(bev_coords, bev_range)
    
    # Check 2: Camera Extrinsics Convention
    print(f"\n3. Checking Camera Extrinsics Convention...")
    print(f"   Loaded extrinsics shape: {camera_extrinsics.shape}")
    print(f"   Convention from dataset: camera_to_base_link")
    
    # Print first camera details
    print(f"\n   Camera 0 ({camera_names[0]}) details:")
    T = camera_extrinsics[0]
    print(f"     Translation: [{T[0, 3]:.3f}, {T[1, 3]:.3f}, {T[2, 3]:.3f}]")
    print(f"     Rotation (first row): [{T[0, 0]:.3f}, {T[0, 1]:.3f}, {T[0, 2]:.3f}]")
    
    # Test projection
    K = camera_intrinsics[0]
    img_w = metadata['camera_configs'][camera_names[0]]['width']
    img_h = metadata['camera_configs'][camera_names[0]]['height']
    test_projection_consistency(K, T, img_w, img_h)
    
    # Check 3: Map Element Frame
    print(f"\n4. Checking Map Element Frame...")
    print(f"   GT boundaries: {len(gt_boundaries)}")
    if len(gt_boundaries) > 0:
        all_points = np.concatenate(gt_boundaries, axis=0)
        print(f"   GT points X range: [{all_points[:, 0].min():.2f}, {all_points[:, 0].max():.2f}]")
        print(f"   GT points Y range: [{all_points[:, 1].min():.2f}, {all_points[:, 1].max():.2f}]")
        
        # Check if GT is in reasonable range around ego
        if abs(all_points[:, 0].min()) < 100 and abs(all_points[:, 0].max()) < 100:
            print(f"   ✓ GT map elements are in reasonable ego frame range")
        else:
            print(f"   ✗ GT map elements seem out of range!")
    
    # Visualize coordinate frames
    print(f"\n5. Generating visualizations...")
    visualize_coordinate_frames(
        camera_extrinsics, camera_names,
        output_dir / 'coordinate_frames_3d.png'
    )
    
    visualize_camera_frustums_bev(
        camera_extrinsics, camera_intrinsics, camera_names, gt_boundaries,
        output_dir / 'camera_frustums_bev.png'
    )
    
    # Summary
    print(f"\n{'='*80}")
    print("Coordinate Verification Summary")
    print("="*80)
    print(f"\nCheck visualizations in: {output_dir.absolute()}")
    print("\nKey files:")
    print(f"  - coordinate_frames_3d.png: 3D view of camera frames")
    print(f"  - camera_frustums_bev.png: BEV view with camera coverage")
    print("\nExpected behavior:")
    print(f"  - Cameras should be positioned around ego vehicle")
    print(f"  - Camera frustums should cover the GT map elements")
    print(f"  - Forward cameras should point in +X direction")
    print(f"  - BEV grid should cover [-50, 50] x [-50, 50] meters")
    print("="*80)


if __name__ == '__main__':
    main()

