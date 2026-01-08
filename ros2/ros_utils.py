"""
ROS2 Utility Functions for BEVFormer

This module provides utility functions for converting between ROS messages
and PyTorch tensors, loading camera calibrations, and other ROS-specific operations.
"""

import torch
import numpy as np
import cv2
from cv_bridge import CvBridge
from sensor_msgs.msg import CompressedImage
from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA
from typing import Dict, List, Tuple
import yaml
import os


def compressed_image_to_tensor(
    msg: CompressedImage,
    cv_bridge: CvBridge,
    target_size: Tuple[int, int] = (360, 640)
) -> torch.Tensor:
    """
    Convert ROS CompressedImage message to PyTorch tensor
    
    Args:
        msg: ROS CompressedImage message
        cv_bridge: CvBridge instance
        target_size: Target image size (height, width)
    
    Returns:
        Tensor of shape [3, H, W] normalized to [0, 1]
    """
    # Decode compressed image
    cv_image = cv_bridge.compressed_imgmsg_to_cv2(msg, desired_encoding='bgr8')
    
    # Resize
    cv_image = cv2.resize(cv_image, (target_size[1], target_size[0]))
    
    # Convert to RGB
    cv_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
    
    # Normalize to [0, 1]
    image = cv_image.astype(np.float32) / 255.0
    
    # Convert to tensor [H, W, 3] -> [3, H, W]
    tensor = torch.from_numpy(image).permute(2, 0, 1)
    
    return tensor


def numpy_to_ros_points(points: np.ndarray) -> List[Point]:
    """
    Convert numpy array of points to list of ROS Point messages
    
    Args:
        points: Numpy array of shape [N, 2] or [N, 3] (XY or XYZ coordinates)
    
    Returns:
        List of geometry_msgs/Point
    """
    ros_points = []
    
    for point in points:
        p = Point()
        p.x = float(point[0])
        p.y = float(point[1])
        p.z = float(point[2]) if len(point) > 2 else 0.0
        ros_points.append(p)
    
    return ros_points


def get_color_by_subtype(subtype: int, alpha: float = 0.8) -> ColorRGBA:
    """
    Get ROS ColorRGBA for a given lanelet subtype
    
    Args:
        subtype: Lanelet subtype integer
        alpha: Alpha channel value (transparency)
    
    Returns:
        ColorRGBA message
    """
    # Color mapping (RGB values 0-255)
    color_map = {
        0: (128, 128, 128),   # road - gray
        1: (211, 211, 211),   # private - light gray
        2: (65, 105, 225),    # highway - royal blue
        3: (144, 238, 144),   # play_street - light green
        4: (255, 140, 0),     # emergency_lane - orange
        5: (255, 215, 0),     # bus_lane - gold
        6: (0, 206, 209),     # bicycle_lane - dark turquoise
        7: (255, 105, 180),   # exit - hot pink
        8: (152, 251, 152),   # walkway - pale green
        9: (221, 160, 221),   # shared_walkway - plum
        10: (240, 230, 140),  # crosswalk - khaki
        11: (169, 169, 169),  # stairs - dark gray
        12: (188, 143, 143),  # road_shoulder - rosy brown
        13: (255, 182, 193),  # pedestrian_lane - light pink
        14: (64, 224, 208),   # bicycle_lane alt - turquoise
        15: (192, 192, 192),  # none - silver
    }
    
    rgb = color_map.get(subtype, (200, 200, 200))
    
    color = ColorRGBA()
    color.r = float(rgb[0]) / 255.0
    color.g = float(rgb[1]) / 255.0
    color.b = float(rgb[2]) / 255.0
    color.a = float(alpha)
    
    return color


def load_camera_calibrations(
    sensor_config_dir: str,
    camera_names: List[str]
) -> Dict[str, Dict]:
    """
    Load camera calibrations from Autoware sensor config directory
    
    Args:
        sensor_config_dir: Path to Autoware sensor config directory
        camera_names: List of camera names to load
    
    Returns:
        Dictionary mapping camera names to calibration dicts
    """
    # Load sensor calibration files
    sensor_calib_file = os.path.join(sensor_config_dir, "sensors_calibration.yaml")
    sensor_kit_calib_file = os.path.join(sensor_config_dir, "sensor_kit_calibration.yaml")
    
    if not os.path.exists(sensor_calib_file):
        raise FileNotFoundError(f"sensors_calibration.yaml not found in {sensor_config_dir}")
    
    if not os.path.exists(sensor_kit_calib_file):
        raise FileNotFoundError(f"sensor_kit_calibration.yaml not found in {sensor_config_dir}")
    
    with open(sensor_calib_file, 'r') as f:
        sensor_calibration = yaml.safe_load(f)
    
    with open(sensor_kit_calib_file, 'r') as f:
        sensor_kit_calibration = yaml.safe_load(f)
    
    # Sensor kit to base link transform
    sensor_kit_base = calib_dict_to_matrix(
        sensor_calibration['base_link']['sensor_kit_base_link']
    )
    
    # Load each camera's calibration
    camera_calibrations = {}
    
    for camera_name in camera_names:
        # Find camera info directory (search common locations)
        camera_info_file = None
        for possible_dir in [sensor_config_dir, os.path.join(sensor_config_dir, 'tier4-c2')]:
            candidate = os.path.join(possible_dir, f'{camera_name}_info.yaml')
            if os.path.exists(candidate):
                camera_info_file = candidate
                break
        
        if camera_info_file is None:
            print(f"Warning: Camera info file not found for {camera_name}, skipping")
            continue
        
        # Load intrinsics
        camera_config = read_camera_config(camera_info_file)
        
        # Load extrinsics
        camera_link_to_sensorkit = calib_dict_to_matrix(
            sensor_kit_calibration['sensor_kit_base_link'][f'{camera_name}/camera_link']
        )
        
        # Camera optical frame to camera link (ROS convention)
        camera_optical_to_link = np.eye(4)
        camera_optical_to_link[0:3, 0:3] = np.array([
            [0, 0, 1],
            [-1, 0, 0],
            [0, -1, 0]
        ])
        
        # Complete transform: camera to base_link
        camera_to_base = sensor_kit_base @ camera_link_to_sensorkit @ camera_optical_to_link
        
        camera_calibrations[camera_name] = {
            'intrinsics': {
                'fx': float(camera_config['K'][0, 0]),
                'fy': float(camera_config['K'][1, 1]),
                'cx': float(camera_config['K'][0, 2]),
                'cy': float(camera_config['K'][1, 2]),
                'K': camera_config['K'].tolist(),
                'D': camera_config['D'].tolist(),
                'P': camera_config['P'].tolist(),
            },
            'extrinsics': {
                'camera_to_base_link': camera_to_base.tolist()
            },
            'width': camera_config['width'],
            'height': camera_config['height'],
        }
    
    return camera_calibrations


def read_camera_config(camera_config_file: str) -> Dict:
    """
    Read camera configuration from YAML file
    
    Args:
        camera_config_file: Path to camera info YAML file
    
    Returns:
        Dictionary with K, D, P matrices and width/height
    """
    with open(camera_config_file, 'r') as f:
        camera_config = yaml.safe_load(f)
    
    # Extract intrinsics
    K = np.array(camera_config['camera_matrix']['data']).reshape(3, 3)
    D = np.array(camera_config['distortion_coefficients']['data'])
    P = np.array(camera_config['projection_matrix']['data']).reshape(3, 4)
    
    return {
        'K': K,
        'D': D,
        'P': P,
        'width': camera_config.get('width', 1920),
        'height': camera_config.get('height', 1080)
    }


def calib_dict_to_matrix(calib_dict: Dict[str, float]) -> np.ndarray:
    """
    Convert calibration dictionary to 4x4 transformation matrix
    
    Args:
        calib_dict: Dictionary with x, y, z, roll, pitch, yaw
    
    Returns:
        4x4 transformation matrix
    """
    from scipy.spatial.transform import Rotation as R
    
    x = calib_dict['x']
    y = calib_dict['y']
    z = calib_dict['z']
    roll = calib_dict['roll']
    pitch = calib_dict['pitch']
    yaw = calib_dict['yaw']
    
    T = np.eye(4)
    T[0:3, 3] = np.array([x, y, z])
    T[0:3, 0:3] = R.from_euler('xyz', [roll, pitch, yaw]).as_matrix()
    
    return T


def visualize_bev_on_image(
    image: np.ndarray,
    boundary_points: np.ndarray,
    camera_intrinsics: np.ndarray,
    camera_extrinsics: np.ndarray,
    color: Tuple[int, int, int] = (0, 255, 0)
) -> np.ndarray:
    """
    Project BEV boundary points onto camera image for visualization
    
    Args:
        image: Camera image [H, W, 3]
        boundary_points: BEV points [N, 2] in ego frame (XY)
        camera_intrinsics: Camera intrinsic matrix [3, 3]
        camera_extrinsics: Camera extrinsic matrix [4, 4] (camera to ego)
        color: RGB color tuple for drawing
    
    Returns:
        Image with projected points drawn
    """
    # Convert to homogeneous coordinates
    points_3d = np.hstack([boundary_points, np.zeros((len(boundary_points), 1)), np.ones((len(boundary_points), 1))])
    
    # Transform to camera frame
    ego_to_cam = np.linalg.inv(camera_extrinsics)
    points_cam = (ego_to_cam @ points_3d.T).T
    
    # Project to image
    points_2d = (camera_intrinsics @ points_cam[:, :3].T).T
    points_2d = points_2d[:, :2] / points_2d[:, 2:3]
    
    # Draw on image
    result = image.copy()
    for i in range(len(points_2d) - 1):
        pt1 = tuple(points_2d[i].astype(int))
        pt2 = tuple(points_2d[i+1].astype(int))
        
        # Check if points are in image bounds
        if (0 <= pt1[0] < image.shape[1] and 0 <= pt1[1] < image.shape[0] and
            0 <= pt2[0] < image.shape[1] and 0 <= pt2[1] < image.shape[0]):
            cv2.line(result, pt1, pt2, color, 2)
    
    return result

