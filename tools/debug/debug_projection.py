#!/usr/bin/env python3
"""
Debug camera projection - analyze projection validity

Usage (from bevformer_map/ directory):
    python tools/debug/debug_projection.py --checkpoint /path/to/checkpoint.pth --data_path /path/to/data.json
"""

import sys
import os
# Add working directory (bevformer_map/) to path when running as script
sys.path.insert(0, os.getcwd())

import torch
import numpy as np
from pathlib import Path

from data.dataset import BEVMapDataset
from data.transforms import BEVMapTransforms
from models.bevformer_map_model import BEVFormerMapPredictor


def load_model_from_checkpoint(checkpoint_path):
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


def debug_projection(model, sample, device):
    """Debug why projections are invalid"""
    model.eval()
    
    # Get inputs
    camera_intrinsics = sample['camera_intrinsics'].unsqueeze(0).to(device)
    camera_extrinsics = sample['camera_extrinsics'].unsqueeze(0).to(device)
    
    B, N_cam = camera_intrinsics.shape[:2]
    
    print(f"\nCamera Setup:")
    print(f"  Number of cameras: {N_cam}")
    
    # Generate a few test BEV points
    test_points_ego = [
        [0.0, 0.0],    # At ego position
        [10.0, 0.0],   # 10m forward
        [0.0, 5.0],    # 5m left
        [10.0, 5.0],   # 10m forward, 5m left
        [-5.0, 0.0],   # 5m backward
    ]
    
    bev_coords = torch.tensor([test_points_ego], device=device, dtype=torch.float32)  # [1, N_test, 2]
    
    # Use fixed reference heights for analysis (similar to typical driving scenarios)
    ref_heights = np.array([-3.0, -1.5, 0.0, 1.5])
    N_ref = len(ref_heights)
    
    print(f"\nTest Points:")
    for i, pt in enumerate(test_points_ego):
        print(f"  Point {i}: [{pt[0]:.1f}, {pt[1]:.1f}] m in ego frame")
    
    print(f"\nReference heights: {ref_heights}")
    
    # Check each camera
    print(f"\nCamera Analysis:")
    for cam_idx in range(N_cam):
        print(f"\n  Camera {cam_idx}:")
        
        K = camera_intrinsics[0, cam_idx].cpu().numpy()
        T_cam_to_ego = camera_extrinsics[0, cam_idx].cpu().numpy()
        
        print(f"    Intrinsics K:")
        print(f"      fx={K[0,0]:.2f}, fy={K[1,1]:.2f}")
        print(f"      cx={K[0,2]:.2f}, cy={K[1,2]:.2f}")
        
        print(f"    Extrinsics (camera_to_ego):")
        print(f"      Translation: [{T_cam_to_ego[0,3]:.2f}, {T_cam_to_ego[1,3]:.2f}, {T_cam_to_ego[2,3]:.2f}]")
        
        # Compute ego_to_camera
        T_ego_to_cam = np.linalg.inv(T_cam_to_ego)
        print(f"    Ego_to_camera translation: [{T_ego_to_cam[0,3]:.2f}, {T_ego_to_cam[1,3]:.2f}, {T_ego_to_cam[2,3]:.2f}]")
        
        # Project test points
        for pt_idx, (x_ego, y_ego) in enumerate(test_points_ego):
            # Use first reference height
            z_ego = ref_heights[0]
            
            # Create homogeneous point
            pt_ego_homo = np.array([x_ego, y_ego, z_ego, 1.0])
            
            # Transform to camera frame
            pt_cam_homo = T_ego_to_cam @ pt_ego_homo
            pt_cam_xyz = pt_cam_homo[:3]
            
            # Project
            pt_2d_homo = K @ pt_cam_xyz
            depth = pt_2d_homo[2]
            
            if depth > 0:
                u = pt_2d_homo[0] / depth
                v = pt_2d_homo[1] / depth
                
                # Check if in bounds (assume 1280x720 typical)
                in_bounds = (u >= 0) and (u < 1280) and (v >= 0) and (v < 720)
                
                print(f"      Point {pt_idx}: depth={depth:.2f}m, u={u:.1f}, v={v:.1f}, in_bounds={in_bounds}")
            else:
                print(f"      Point {pt_idx}: BEHIND CAMERA (depth={depth:.2f}m)")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--sample_idx', type=int, default=0)
    args = parser.parse_args()
    
    print("="*80)
    print("Debug Camera Projection")
    print("="*80)
    
    # Load
    print(f"\n1. Loading model...")
    model, config = load_model_from_checkpoint(args.checkpoint)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    print(f"2. Loading dataset...")
    dataset = BEVMapDataset(
        data_json_path=args.data_path,
        transform=BEVMapTransforms(training=False),
        training=False
    )
    sample = dataset[args.sample_idx]
    
    # Debug
    print(f"3. Debugging projection...")
    debug_projection(model, sample, device)


if __name__ == '__main__':
    main()
