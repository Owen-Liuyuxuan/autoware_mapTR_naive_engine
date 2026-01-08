"""
Test coordinate transformations and camera projections
"""

import numpy as np
import torch
import json
from pathlib import Path

from data.dataset import BEVMapDataset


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
        valid_mask: [N] boolean mask for valid projections
    """
    N = points_3d.shape[0]
    
    # Convert to homogeneous coordinates
    points_3d_homo = np.ones((N, 4))
    points_3d_homo[:, :3] = points_3d
    
    # Transform to camera frame (invert camera_to_ego)
    T_ego_to_cam = np.linalg.inv(T_cam_to_ego)
    points_cam = (T_ego_to_cam @ points_3d_homo.T).T  # [N, 4]
    
    # Extract XYZ in camera frame
    X_cam = points_cam[:, 0]
    Y_cam = points_cam[:, 1]
    Z_cam = points_cam[:, 2]
    
    # Check if points are in front of camera
    valid_depth = Z_cam > 0.1
    
    # Project to image plane
    u = K[0, 0] * X_cam / Z_cam + K[0, 2]
    v = K[1, 1] * Y_cam / Z_cam + K[1, 2]
    
    # Check if in image bounds
    valid_u = (u >= 0) & (u < img_w)
    valid_v = (v >= 0) & (v < img_h)
    
    valid_mask = valid_depth & valid_u & valid_v
    
    points_2d = np.stack([u, v], axis=1)
    
    return points_2d, valid_mask


def test_camera_projection():
    """Test that points in front of ego project in front of camera"""
    print("="*80)
    print("Test 1: Camera Projection Direction")
    print("="*80)
    
    # Load dataset to get camera extrinsics
    data_path = "/media/ukenryu/external_ssd/map_extract_learn/extracted_data.json"
    
    with open(data_path, 'r') as f:
        data = json.load(f)
    
    metadata = data['metadata']
    camera_names = metadata['camera_names']
    
    # Test points in ego frame
    test_points = np.array([
        [10.0, 0.0, 0.0],    # 10m forward
        [20.0, 0.0, 0.0],    # 20m forward
        [10.0, 5.0, 0.0],    # 10m forward, 5m left
        [10.0, -5.0, 0.0],   # 10m forward, 5m right
        [10.0, 0.0, 1.5],    # 10m forward, 1.5m up (typical vehicle height)
    ])
    
    print(f"\nTest points in ego frame (X=forward, Y=left, Z=up):")
    for i, pt in enumerate(test_points):
        print(f"  Point {i}: [{pt[0]:6.1f}, {pt[1]:6.1f}, {pt[2]:6.1f}]")
    
    # Test each camera
    all_passed = True
    for camera_name in camera_names:
        cam_config = metadata['camera_configs'][camera_name]
        K = np.array(cam_config['intrinsics']['K'])
        T_cam_to_ego = np.array(cam_config['extrinsics']['camera_to_base_link'])
        
        # Get camera position in ego frame
        cam_pos_ego = T_cam_to_ego[:3, 3]
        
        # Transform test points to camera frame
        T_ego_to_cam = np.linalg.inv(T_cam_to_ego)
        
        test_points_homo = np.ones((len(test_points), 4))
        test_points_homo[:, :3] = test_points
        points_cam = (T_ego_to_cam @ test_points_homo.T).T
        
        print(f"\n{camera_name}:")
        print(f"  Camera position in ego: [{cam_pos_ego[0]:6.2f}, {cam_pos_ego[1]:6.2f}, {cam_pos_ego[2]:6.2f}]")
        print(f"  Camera frame convention: X=right, Y=down, Z=forward")
        
        # Check if forward points are in front of camera
        forward_points_in_front = 0
        for i, pt_cam in enumerate(points_cam):
            z_cam = pt_cam[2]
            status = "✓ IN FRONT" if z_cam > 0 else "✗ BEHIND"
            print(f"    Point {i}: Z_cam = {z_cam:7.2f}m  {status}")
            
            # Points that are forward in ego frame should be in front of camera
            if test_points[i, 0] > 0 and z_cam > 0:
                forward_points_in_front += 1
            elif test_points[i, 0] > 0 and z_cam <= 0:
                all_passed = False
                print(f"      ⚠️  ERROR: Forward point is behind camera!")
        
        # Camera should see at least some forward points
        if forward_points_in_front == 0:
            print(f"  ⚠️  WARNING: Camera sees NO forward points!")
            all_passed = False
    
    if all_passed:
        print(f"\n{'='*80}")
        print("✓ TEST PASSED: All forward points project in front of cameras")
        print("="*80)
    else:
        print(f"\n{'='*80}")
        print("✗ TEST FAILED: Some forward points project behind cameras")
        print("  This indicates camera extrinsics are incorrect!")
        print("="*80)
    
    return all_passed


def test_optical_frame_convention():
    """Test the optical frame to camera link transform"""
    print("\n" + "="*80)
    print("Test 2: Optical Frame Convention")
    print("="*80)
    
    # Standard ROS optical frame convention
    # Optical frame: X=right, Y=down, Z=forward (into scene)
    # Camera link: X=forward, Y=left, Z=up (ROS REP-103)
    
    # Current transform in multi_camera_map_extractor.py
    camera_optical_to_link = np.eye(4)
    camera_optical_to_link[0:3, 0:3] = np.array([
        [0, 0, 1],     # X_link = Z_optical
        [-1, 0, 0],    # Y_link = -X_optical
        [0, -1, 0]     # Z_link = -Y_optical
    ])
    
    print("\nCurrent transform (optical -> link):")
    print("  X_link = Z_optical  (forward = forward) ✓")
    print("  Y_link = -X_optical (left = -right) ✓")
    print("  Z_link = -Y_optical (up = -down) ✓")
    
    # Test with a point forward in optical frame
    point_optical = np.array([0, 0, 10, 1])  # 10m forward in optical frame
    point_link = camera_optical_to_link @ point_optical
    
    print(f"\nTest: Point 10m forward in optical frame")
    print(f"  Optical frame: [0, 0, 10]")
    print(f"  Link frame: [{point_link[0]:.1f}, {point_link[1]:.1f}, {point_link[2]:.1f}]")
    
    if abs(point_link[0] - 10.0) < 0.01 and abs(point_link[1]) < 0.01 and abs(point_link[2]) < 0.01:
        print("  ✓ Correct: Forward in optical = Forward in link")
        return True
    else:
        print("  ✗ Error: Transform is incorrect!")
        return False


def test_3d_boundary_projection():
    """Test that 3D boundaries project correctly"""
    print("\n" + "="*80)
    print("Test 3: 3D Boundary Projection")
    print("="*80)
    
    # Load dataset
    data_path = "/media/ukenryu/external_ssd/map_extract_learn/extracted_data.json"
    
    with open(data_path, 'r') as f:
        data = json.load(f)
    
    metadata = data['metadata']
    frames = data['frames']
    
    # Get first frame
    frame = frames[0]
    
    # Get a map element with 3D coordinates
    if len(frame['map_elements']) == 0:
        print("No map elements in frame 0")
        return False
    
    elem = frame['map_elements'][0]
    left_boundary = np.array(elem['left_boundary'])  # [20, 3]
    
    print(f"\nTest boundary from frame 0:")
    print(f"  Points: {len(left_boundary)}")
    print(f"  X range: [{left_boundary[:, 0].min():.1f}, {left_boundary[:, 0].max():.1f}]")
    print(f"  Y range: [{left_boundary[:, 1].min():.1f}, {left_boundary[:, 1].max():.1f}]")
    print(f"  Z range: [{left_boundary[:, 2].min():.1f}, {left_boundary[:, 2].max():.1f}]")
    
    # Transform to ego frame
    ego_pose = np.array(frame['ego_pose']['transform'])
    ego_pose_inv = np.linalg.inv(ego_pose)
    
    # Transform points
    left_boundary_homo = np.ones((len(left_boundary), 4))
    left_boundary_homo[:, :3] = left_boundary
    left_ego = (ego_pose_inv @ left_boundary_homo.T).T[:, :3]
    
    print(f"\nIn ego frame:")
    print(f"  X range: [{left_ego[:, 0].min():.1f}, {left_ego[:, 0].max():.1f}]")
    print(f"  Y range: [{left_ego[:, 1].min():.1f}, {left_ego[:, 1].max():.1f}]")
    print(f"  Z range: [{left_ego[:, 2].min():.1f}, {left_ego[:, 2].max():.1f}]")
    
    # Project to first camera
    camera_name = metadata['camera_names'][0]
    cam_config = metadata['camera_configs'][camera_name]
    K = np.array(cam_config['intrinsics']['K'])
    T_cam_to_ego = np.array(cam_config['extrinsics']['camera_to_base_link'])
    img_w = cam_config['width']
    img_h = cam_config['height']
    
    points_2d, valid_mask = project_3d_to_2d(left_ego, K, T_cam_to_ego, img_w, img_h)
    
    print(f"\nProjection to {camera_name}:")
    print(f"  Valid points: {valid_mask.sum()}/{len(valid_mask)}")
    
    if valid_mask.sum() > 0:
        valid_2d = points_2d[valid_mask]
        print(f"  U range: [{valid_2d[:, 0].min():.1f}, {valid_2d[:, 0].max():.1f}]")
        print(f"  V range: [{valid_2d[:, 1].min():.1f}, {valid_2d[:, 1].max():.1f}]")
        print("  ✓ Some points visible")
        return True
    else:
        print("  ✗ No points visible - projection failed!")
        return False


def main():
    print("\n" + "="*80)
    print("COORDINATE TRANSFORM VERIFICATION")
    print("="*80)
    
    # Run tests
    test1_passed = test_camera_projection()
    test2_passed = test_optical_frame_convention()
    test3_passed = test_3d_boundary_projection()
    
    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"Test 1 (Camera Projection): {'✓ PASSED' if test1_passed else '✗ FAILED'}")
    print(f"Test 2 (Optical Frame): {'✓ PASSED' if test2_passed else '✗ FAILED'}")
    print(f"Test 3 (3D Boundary): {'✓ PASSED' if test3_passed else '✗ FAILED'}")
    
    if test1_passed and test2_passed and test3_passed:
        print("\n✓ ALL TESTS PASSED")
        return 0
    else:
        print("\n✗ SOME TESTS FAILED - Camera extrinsics need fixing!")
        return 1


if __name__ == '__main__':
    exit(main())

