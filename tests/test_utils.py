"""Test utilities for creating mock data and visualizations"""

import torch
import numpy as np
import cv2
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple, Any
from scipy.spatial.transform import Rotation as R
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import matplotlib.patches as mpatches


def create_mock_camera_config(
    camera_name: str,
    image_width: int = 1920,
    image_height: int = 1080,
    fx: float = 1000.0,
    fy: float = 1000.0,
) -> Dict[str, Any]:
    """Create mock camera configuration"""
    # Create intrinsics
    K = np.array([
        [fx, 0, image_width / 2],
        [0, fy, image_height / 2],
        [0, 0, 1]
    ])
    
    # Create mock extrinsics based on camera position
    # Assume cameras are positioned around the vehicle
    camera_positions = {
        'camera0': (1.5, 0.0, 1.5, 0.0),      # front
        'camera1': (1.0, -0.5, 1.5, -30.0),   # front-left
        'camera2': (1.0, 0.5, 1.5, 30.0),     # front-right
        'camera3': (0.0, -0.8, 1.5, -90.0),   # left
        'camera4': (0.0, 0.8, 1.5, 90.0),     # right
        'camera5': (-1.0, 0.0, 1.5, 180.0),   # rear
    }
    
    if camera_name in camera_positions:
        x, y, z, yaw_deg = camera_positions[camera_name]
    else:
        x, y, z, yaw_deg = (0.0, 0.0, 1.5, 0.0)
    
    # Camera to base_link transform
    T = np.eye(4)
    T[0:3, 3] = np.array([x, y, z])
    # Camera frame: X right, Y down, Z forward
    # Ego frame: X forward, Y left, Z up
    # Apply yaw rotation and frame conversion
    yaw_rad = np.deg2rad(yaw_deg)
    T[0:3, 0:3] = R.from_euler('xyz', [0, 0, yaw_rad]).as_matrix()
    
    return {
        'intrinsics': {
            'fx': float(fx),
            'fy': float(fy),
            'cx': float(image_width / 2),
            'cy': float(image_height / 2),
            'K': K.tolist(),
            'D': [0.0, 0.0, 0.0, 0.0, 0.0],
            'P': np.hstack([K, np.zeros((3, 1))]).tolist(),
        },
        'extrinsics': {
            'camera_to_base_link': T.tolist()
        },
        'width': image_width,
        'height': image_height,
        'topic': f'/sensing/camera/{camera_name}/image_rect_color/compressed'
    }


def create_mock_lanelet(
    lanelet_id: int,
    center_x: float,
    center_y: float,
    length: float = 30.0,
    width: float = 3.5,
    heading: float = 0.0,
    num_points: int = 20,
    subtype: int = 0,
    turn_direction: int = 0,
    speed_limit: float = 50.0,
) -> Dict[str, Any]:
    """Create a mock lanelet element"""
    # Generate straight lane with given heading
    cos_h = np.cos(heading)
    sin_h = np.sin(heading)
    
    # Create center line
    s_values = np.linspace(-length / 2, length / 2, num_points)
    center_line = []
    left_boundary = []
    right_boundary = []
    
    for s in s_values:
        # Center point
        cx = center_x + s * cos_h
        cy = center_y + s * sin_h
        center_line.append([cx, cy, 0.0])
        
        # Left and right boundaries (perpendicular offset)
        left_x = cx - (width / 2) * sin_h
        left_y = cy + (width / 2) * cos_h
        left_boundary.append([left_x, left_y, 0.0])
        
        right_x = cx + (width / 2) * sin_h
        right_y = cy - (width / 2) * cos_h
        right_boundary.append([right_x, right_y, 0.0])
    
    return {
        'lanelet_id': lanelet_id,
        'subtype': subtype,
        'location': 0,
        'turn_direction': turn_direction,
        'speed_limit': speed_limit,
        'left_boundary': left_boundary,
        'right_boundary': right_boundary,
        'center_line': center_line,
    }


def create_mock_extracted_data(
    output_dir: str,
    num_frames: int = 10,
    num_cameras: int = 6,
    image_width: int = 960,
    image_height: int = 540,
    bev_range: float = 80.0,
) -> str:
    """
    Create mock extracted data for testing
    
    Returns:
        Path to created extracted_data.json
    """
    os.makedirs(output_dir, exist_ok=True)
    images_dir = os.path.join(output_dir, 'images')
    os.makedirs(images_dir, exist_ok=True)
    
    # Create camera configs
    camera_names = [f'camera{i}' for i in range(num_cameras)]
    camera_configs = {}
    for camera_name in camera_names:
        camera_configs[camera_name] = create_mock_camera_config(
            camera_name, image_width, image_height
        )
    
    # Create frames
    frames = []
    for frame_idx in range(num_frames):
        # Generate ego pose (moving forward along X axis)
        ego_x = frame_idx * 5.0  # Move 5m per frame
        ego_y = 0.0
        ego_z = 0.0
        ego_heading = 0.0
        
        ego_pose = np.eye(4)
        ego_pose[0:3, 3] = np.array([ego_x, ego_y, ego_z])
        ego_pose[0:3, 0:3] = R.from_euler('xyz', [0, 0, ego_heading]).as_matrix()
        
        # Generate mock images (simple colored images with text)
        camera_images = {}
        for camera_name in camera_names:
            # Create simple test image
            image = np.ones((image_height, image_width, 3), dtype=np.uint8) * 128
            # Add colored border to distinguish cameras
            cam_idx = int(camera_name[-1])
            color = plt.cm.hsv(cam_idx / num_cameras)
            color_bgr = (int(color[2] * 255), int(color[1] * 255), int(color[0] * 255))
            cv2.rectangle(image, (10, 10), (image_width - 10, image_height - 10), color_bgr, 20)
            
            # Add text
            cv2.putText(
                image,
                f"Frame {frame_idx} - {camera_name}",
                (50, image_height // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                2
            )
            
            # Save image
            image_filename = f"frame_{frame_idx:06d}_{camera_name}.jpg"
            image_path = os.path.join(images_dir, image_filename)
            cv2.imwrite(image_path, image)
            camera_images[camera_name] = image_filename
        
        # Generate map elements (lanelets around ego vehicle)
        map_elements = []
        
        # Create a few lanes ahead
        for lane_offset in [-7.0, -3.5, 0.0, 3.5, 7.0]:  # 5 parallel lanes
            lanelet_id = frame_idx * 100 + int(lane_offset + 10)
            map_elements.append(
                create_mock_lanelet(
                    lanelet_id=lanelet_id,
                    center_x=ego_x + 20.0,  # 20m ahead
                    center_y=ego_y + lane_offset,
                    length=40.0,
                    width=3.5,
                    heading=0.0,
                    subtype=0,  # road
                    turn_direction=0,  # straight
                    speed_limit=50.0,
                )
            )
        
        # Create frame data
        frame_data = {
            'frame_id': frame_idx,
            'timestamp': frame_idx * 0.1,  # 10 Hz
            'ego_pose': {
                'transform': ego_pose.tolist(),
                'position': [ego_x, ego_y, ego_z],
                'heading': float(ego_heading)
            },
            'camera_images': camera_images,
            'map_elements': map_elements
        }
        frames.append(frame_data)
    
    # Create metadata
    metadata = {
        'map_path': '/mock/path/to/map.osm',
        'camera_configs': camera_configs,
        'bev_range': {
            'x': [-bev_range, bev_range],
            'y': [-bev_range, bev_range]
        },
        'bev_resolution': 0.2,
        'lane_point_number': 20,
        'num_frames': num_frames,
        'num_cameras': num_cameras,
        'camera_names': camera_names
    }
    
    # Save JSON
    output_data = {
        'metadata': metadata,
        'frames': frames
    }
    
    json_path = os.path.join(output_dir, 'extracted_data.json')
    with open(json_path, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"Created mock data: {json_path}")
    print(f"  - {num_frames} frames")
    print(f"  - {num_cameras} cameras")
    print(f"  - {len(map_elements)} lanelets per frame")
    
    return json_path


def visualize_sample(
    sample: Dict[str, torch.Tensor],
    output_path: str,
    show_cameras: bool = True,
    bev_range: Tuple[float, float] = (-50.0, 50.0),
):
    """
    Visualize a dataset sample
    
    Args:
        sample: Dictionary from BEVMapDataset.__getitem__()
        output_path: Path to save visualization
        show_cameras: Whether to show camera images
        bev_range: BEV range in meters
    """
    # Extract data
    images = sample['images']  # [N_cam, 3, H, W]
    map_elements = sample['map_elements']
    
    boundary_points = map_elements['boundary_points']  # [N_max, 40, 2]
    element_mask = map_elements['element_mask']  # [N_max]
    subtypes = map_elements['subtypes']  # [N_max]
    
    N_cam = images.shape[0]
    
    # Create figure
    if show_cameras:
        fig = plt.figure(figsize=(20, 10))
        # Camera images on top, BEV on bottom
        gs = fig.add_gridspec(2, N_cam)
    else:
        fig = plt.figure(figsize=(10, 10))
        gs = fig.add_gridspec(1, 1)
    
    # Plot camera images
    if show_cameras:
        for cam_idx in range(N_cam):
            ax = fig.add_subplot(gs[0, cam_idx])
            # Convert from tensor to numpy
            img = images[cam_idx].permute(1, 2, 0).cpu().numpy()
            # Denormalize if normalized
            if img.min() < 0:
                img = (img * 0.5) + 0.5
            img = np.clip(img, 0, 1)
            ax.imshow(img)
            ax.set_title(f'Camera {cam_idx}')
            ax.axis('off')
        
        bev_ax = fig.add_subplot(gs[1, :])
    else:
        bev_ax = fig.add_subplot(gs[0, 0])
    
    # Plot BEV map
    bev_ax.set_xlim(bev_range[0], bev_range[1])
    bev_ax.set_ylim(bev_range[0], bev_range[1])
    bev_ax.set_aspect('equal')
    bev_ax.grid(True, alpha=0.3)
    bev_ax.set_xlabel('X (m, forward)')
    bev_ax.set_ylabel('Y (m, left)')
    bev_ax.set_title('Bird\'s-Eye-View Map Elements')
    
    # Plot ego vehicle
    ego_size = 4.5  # meters
    ego_width = 1.8
    ego_rect = mpatches.Rectangle(
        (-ego_size / 2, -ego_width / 2),
        ego_size,
        ego_width,
        linewidth=2,
        edgecolor='blue',
        facecolor='lightblue',
        alpha=0.5
    )
    bev_ax.add_patch(ego_rect)
    bev_ax.arrow(0, 0, 2, 0, head_width=0.5, head_length=0.3, fc='blue', ec='blue')
    
    # Plot map elements
    subtype_names = ['road', 'private', 'highway', 'play_street', 'emergency_lane',
                     'bus_lane', 'bicycle_lane', 'exit', 'walkway', 'shared_walkway',
                     'crosswalk', 'stairs', 'road_shoulder', 'pedestrian_lane', 'bicycle_lane', 'none']
    
    for elem_idx in range(element_mask.shape[0]):
        if not element_mask[elem_idx]:
            continue
        
        # Get boundary points
        points = boundary_points[elem_idx].cpu().numpy()  # [40, 2]
        left_bound = points[:20]  # First 20 points
        right_bound = points[20:]  # Last 20 points
        
        # Get subtype for coloring
        subtype = int(subtypes[elem_idx].item())
        color = plt.cm.tab10(subtype % 10)
        
        # Plot boundaries
        bev_ax.plot(left_bound[:, 0], left_bound[:, 1], 'o-', color=color, alpha=0.6, markersize=3, label=f'Lane {elem_idx}')
        bev_ax.plot(right_bound[:, 0], right_bound[:, 1], 'o-', color=color, alpha=0.6, markersize=3)
        
        # Connect boundaries to form polygon
        polygon_points = np.vstack([left_bound, right_bound[::-1]])
        polygon = Polygon(polygon_points, alpha=0.2, facecolor=color, edgecolor='none')
        bev_ax.add_patch(polygon)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved visualization to {output_path}")
    plt.close()


def create_mock_batch(
    batch_size: int = 2,
    num_cameras: int = 6,
    image_size: Tuple[int, int] = (360, 640),
    bev_grid_size: Tuple[int, int] = (200, 200),
    max_map_elements: int = 100,
    embed_dim: int = 256,
) -> Dict[str, torch.Tensor]:
    """
    Create a mock batch for testing models without dataset
    
    Returns:
        Dictionary with:
            - images: [B, N_cam, 3, H, W]
            - camera_intrinsics: [B, N_cam, 3, 3]
            - camera_extrinsics: [B, N_cam, 4, 4]
            - map_elements: dict with GT tensors
    """
    H, W = image_size
    
    # Create random images
    images = torch.rand(batch_size, num_cameras, 3, H, W)
    
    # Create camera intrinsics (reasonable values)
    K = torch.zeros(batch_size, num_cameras, 3, 3)
    for b in range(batch_size):
        for c in range(num_cameras):
            fx = fy = 1000.0
            cx = W / 2
            cy = H / 2
            K[b, c] = torch.tensor([
                [fx, 0, cx],
                [0, fy, cy],
                [0, 0, 1]
            ])
    
    # Create camera extrinsics (identity for simplicity)
    T = torch.eye(4).unsqueeze(0).unsqueeze(0).expand(batch_size, num_cameras, 4, 4).clone()
    
    # Add some variation to camera positions
    for b in range(batch_size):
        for c in range(num_cameras):
            angle = (c / num_cameras) * 2 * np.pi
            T[b, c, 0, 3] = 1.0 * np.cos(angle)  # x
            T[b, c, 1, 3] = 1.0 * np.sin(angle)  # y
            T[b, c, 2, 3] = 1.5  # z (camera height)
    
    # Create map elements
    boundary_points = torch.randn(batch_size, max_map_elements, 40, 2) * 20.0  # Random points in [-40, 40]m
    boundary_mask = torch.ones(batch_size, max_map_elements, 40, dtype=torch.bool)
    element_mask = torch.zeros(batch_size, max_map_elements, dtype=torch.bool)
    element_mask[:, :10] = True  # Only first 10 elements are valid
    subtypes = torch.randint(0, 10, (batch_size, max_map_elements))
    turn_directions = torch.randint(0, 3, (batch_size, max_map_elements))
    speed_limits = torch.rand(batch_size, max_map_elements) * 0.5 + 0.3  # [0.3, 0.8]
    
    map_elements = {
        'boundary_points': boundary_points,
        'boundary_mask': boundary_mask,
        'element_mask': element_mask,
        'subtypes': subtypes,
        'turn_directions': turn_directions,
        'speed_limits': speed_limits,
    }
    
    return {
        'images': images,
        'camera_intrinsics': K,
        'camera_extrinsics': T,
        'map_elements': map_elements,
    }


def print_tensor_shapes(data: Dict[str, Any], prefix: str = ""):
    """Recursively print shapes of tensors in nested dict"""
    for key, value in data.items():
        if isinstance(value, torch.Tensor):
            print(f"{prefix}{key}: {value.shape} [{value.dtype}]")
        elif isinstance(value, dict):
            print(f"{prefix}{key}:")
            print_tensor_shapes(value, prefix + "  ")
        elif isinstance(value, list):
            print(f"{prefix}{key}: list[{len(value)}]")
        else:
            print(f"{prefix}{key}: {type(value).__name__}")


if __name__ == '__main__':
    # Test mock data creation
    print("Creating mock extracted data...")
    json_path = create_mock_extracted_data(
        output_dir='/tmp/bevformer_test_data',
        num_frames=5,
        num_cameras=6
    )
    print(f"Created: {json_path}")

