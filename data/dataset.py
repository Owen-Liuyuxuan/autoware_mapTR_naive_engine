"""PyTorch Dataset for BEVFormer Map Reconstruction

Loads multi-camera images and queries nearby lanelets at training time
using lanelet2's R-tree spatial index for O(log N) performance.

See data/README.md for detailed data format documentation.
"""

import torch
from torch.utils.data import Dataset
import numpy as np
import json
import cv2
from typing import Dict, List, Any, Optional, Tuple
import os

import lanelet2

from .transforms import BEVMapTransforms
from .map_loader import load_resampled_map


def attribute_or(lanelet, key: str, default: str) -> str:
    """Get lanelet attribute or default value"""
    if key in lanelet.attributes:
        return lanelet.attributes[key]
    return default


class BEVMapDataset(Dataset):
    """
    Dataset for loading multi-camera images and map ground truth
    for BEVFormer-based map element reconstruction.
    
    - Loads trajectories from index.json
    - Preloads lanelet2 maps (for R-tree queries) and resampled data (for boundaries)
    - Queries nearby lanelets per sample using efficient R-tree spatial index
    """
    
    def __init__(
        self,
        data_path: str,
        transform: Optional[BEVMapTransforms] = None,
        max_map_elements: int = 100,
        bev_range: Tuple[float, float] = (-50.0, 50.0),
        training: bool = True,
        trajectory_names: Optional[List[str]] = None,
    ):
        """
        Args:
            data_path: Path to index.json or data root directory
            transform: Data augmentation transforms
            max_map_elements: Maximum number of map elements per frame
            bev_range: BEV range in meters (min, max)
            training: Whether this is training mode
            trajectory_names: List of trajectory names to use (None = all)
        """
        self.max_map_elements = max_map_elements
        self.bev_range = bev_range
        self.training = training
        
        # Resolve data root path
        if os.path.isfile(data_path) and data_path.endswith('index.json'):
            data_root = os.path.dirname(data_path)
        elif os.path.isdir(data_path) and os.path.exists(os.path.join(data_path, 'index.json')):
            data_root = data_path
        else:
            raise ValueError(
                f"Invalid data_path: {data_path}. "
                "Expected index.json or directory containing index.json"
            )
        
        self.data_root = data_root
        
        # Load index
        index_path = os.path.join(data_root, 'index.json')
        with open(index_path, 'r') as f:
            self.index = json.load(f)
        
        # Determine which trajectories to use
        if trajectory_names is None:
            trajectory_names = list(self.index['trajectories'].keys())
        
        # Load all trajectory metadata
        self.trajectories = {}
        for name in trajectory_names:
            if name not in self.index['trajectories']:
                print(f"Warning: Trajectory {name} not found in index, skipping")
                continue
            
            traj_info = self.index['trajectories'][name]
            traj_path = os.path.join(data_root, traj_info['path'], 'trajectory.json')
            
            with open(traj_path, 'r') as f:
                traj_data = json.load(f)
            
            self.trajectories[name] = {
                'data': traj_data,
                'base_dir': os.path.join(data_root, traj_info['path']),
            }
        
        # Build frame index: [(trajectory_name, frame_idx), ...]
        self.frame_index = []
        for name, traj in self.trajectories.items():
            for i in range(len(traj['data']['frames'])):
                self.frame_index.append((name, i))
        
        # Collect all unique map hashes
        unique_map_hashes = set(
            traj['data']['metadata']['map_hash']
            for traj in self.trajectories.values()
        )
        
        # Preload ALL maps during initialization
        # This ensures worker processes inherit the loaded maps via fork
        print(f"Preloading {len(unique_map_hashes)} map(s)...")
        self._map_cache = {}
        
        for map_hash in unique_map_hashes:
            print(f"  Loading map {map_hash}...")
            lanelet_map, resampled = load_resampled_map(map_hash, self.data_root)
            self._map_cache[map_hash] = {
                'lanelet_map': lanelet_map,
                'resampled': resampled,
            }
            print(f"  Loaded {len(resampled)} lanelets")
        
        # Print summary
        total_frames = len(self.frame_index)
        print(f"Loaded {len(self.trajectories)} trajectories with {total_frames} total frames")
        
        # Set default transform if none provided
        if transform is None:
            self.transform = BEVMapTransforms(training=training)
        else:
            self.transform = transform
    
    def __len__(self) -> int:
        return len(self.frame_index)
    
    def get_frame_info(self, idx: int) -> Dict[str, Any]:
        """Get raw frame information for visualization purposes.
        
        Returns:
            Dict with keys:
                - 'frame': Raw frame dict from trajectory.json
                - 'metadata': Trajectory metadata
                - 'base_dir': Base directory for this trajectory
                - 'camera_names': List of camera names
        """
        traj_name, frame_idx = self.frame_index[idx]
        traj = self.trajectories[traj_name]
        traj_data = traj['data']
        
        return {
            'frame': traj_data['frames'][frame_idx],
            'metadata': traj_data['metadata'],
            'base_dir': traj['base_dir'],
            'camera_names': traj_data['metadata']['camera_names'],
        }
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get a training sample"""
        traj_name, frame_idx = self.frame_index[idx]
        traj = self.trajectories[traj_name]
        traj_data = traj['data']
        frame = traj_data['frames'][frame_idx]
        metadata = traj_data['metadata']
        
        # 1. Load images
        images = []
        camera_names = metadata['camera_names']
        for camera_name in camera_names:
            image_filename = frame['camera_images'][camera_name]
            image_path = os.path.join(traj['base_dir'], 'images', image_filename)
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Failed to load image: {image_path}")
            images.append(image)
        
        # 2. Load camera parameters
        camera_intrinsics = []
        camera_extrinsics = []
        for camera_name in camera_names:
            cam_config = metadata['camera_configs'][camera_name]
            K = np.array(cam_config['intrinsics']['K'])
            camera_intrinsics.append(K)
            T = np.array(cam_config['extrinsics']['camera_to_base_link'])
            camera_extrinsics.append(T)
        
        # 3. Load ego pose
        ego_pose = np.array(frame['ego_pose']['transform'])
        
        # 4. Query nearby lanelets using R-tree (maps are preloaded in __init__)
        map_hash = metadata['map_hash']
        map_elements = self._query_nearby_lanelets(map_hash, ego_pose)
        
        # 5. Apply transforms
        images_tensor, intrinsics_list, extrinsics_list, map_elements = self.transform(
            images, camera_intrinsics, camera_extrinsics, map_elements
        )
        
        # 6. Stack camera parameters
        camera_intrinsics_tensor = torch.stack(intrinsics_list)
        camera_extrinsics_tensor = torch.stack(extrinsics_list)
        
        return {
            'images': images_tensor,
            'camera_intrinsics': camera_intrinsics_tensor,
            'camera_extrinsics': camera_extrinsics_tensor,
            'map_elements': map_elements,
            'frame_id': frame['frame_id'],
            'trajectory_name': traj_name,
        }
    
    def _query_nearby_lanelets(self, map_hash: str, ego_pose: np.ndarray) -> Dict[str, torch.Tensor]:
        """
        Query lanelets near ego position using R-tree and transform to ego frame.
        
        Uses lanelet2's efficient spatial index (O(log N)) to find nearby lanelets,
        then looks up pre-resampled boundary data for fast access.
        """
        map_data = self._map_cache[map_hash]
        lanelet_map = map_data['lanelet_map']
        resampled = map_data['resampled']
        
        ego_position = ego_pose[:3, 3]
        ego_pose_inv = np.linalg.inv(ego_pose)
        
        # Use R-tree for efficient spatial query (O(log N))
        bev_extent = max(abs(self.bev_range[0]), abs(self.bev_range[1]))
        bounding_box = lanelet2.core.BoundingBox2d(
            lanelet2.core.BasicPoint2d(
                float(ego_position[0] - bev_extent),
                float(ego_position[1] - bev_extent)
            ),
            lanelet2.core.BasicPoint2d(
                float(ego_position[0] + bev_extent),
                float(ego_position[1] + bev_extent)
            )
        )
        
        nearby_lanelets = lanelet_map.laneletLayer.search(bounding_box)
        
        # Filter by subtype (focus on drivable areas)
        nearby_lanelets = [
            ll for ll in nearby_lanelets
            if attribute_or(ll, 'subtype', 'road') in ['road', 'highway', 'private']
        ]
        
        valid_elements = []
        for lanelet in nearby_lanelets:
            lanelet_id = int(lanelet.id)
            if lanelet_id not in resampled:
                continue
            
            lanelet_data = resampled[lanelet_id]
            
            # Get pre-resampled boundaries (already numpy arrays)
            left = lanelet_data['left_bound']
            right = lanelet_data['right_bound']
            
            # Transform to ego frame
            left_ego = self._transform_points(left, ego_pose_inv)
            right_ego = self._transform_points(right, ego_pose_inv)
            
            # Check if within BEV range (fine-grained check)
            all_points = np.concatenate([left_ego, right_ego], axis=0)
            in_range = (
                (all_points[:, 0] >= self.bev_range[0]) &
                (all_points[:, 0] <= self.bev_range[1]) &
                (all_points[:, 1] >= self.bev_range[0]) &
                (all_points[:, 1] <= self.bev_range[1])
            )
            
            if np.any(in_range):
                valid_elements.append({
                    'boundary_points': np.concatenate([left_ego, right_ego], axis=0),
                    'subtype': lanelet_data['subtype'],
                    'turn_direction': lanelet_data['turn_direction'],
                    'speed_limit': lanelet_data['speed_limit'],
                })
        
        return self._pad_map_elements(valid_elements)
    
    def _pad_map_elements(self, valid_elements: List[Dict]) -> Dict[str, torch.Tensor]:
        """Pad map elements to fixed size tensors"""
        num_valid = len(valid_elements)
        if num_valid > self.max_map_elements:
            raise ValueError(
                f"Frame has {num_valid} valid map elements after BEV filtering, "
                f"but max_map_elements={self.max_map_elements}. "
                f"Increase --num_queries to at least {num_valid} to avoid dropping GT elements."
            )
        
        # Create tensors
        boundary_points = torch.zeros(self.max_map_elements, 40, 3, dtype=torch.float32)
        boundary_mask = torch.zeros(self.max_map_elements, 40, dtype=torch.bool)
        element_mask = torch.zeros(self.max_map_elements, dtype=torch.bool)
        subtypes = torch.zeros(self.max_map_elements, dtype=torch.long)
        turn_directions = torch.zeros(self.max_map_elements, dtype=torch.long)
        speed_limits = torch.zeros(self.max_map_elements, dtype=torch.float32)
        
        # Fill in valid elements
        for i, elem in enumerate(valid_elements):
            boundary_points[i] = torch.from_numpy(elem['boundary_points']).float()
            boundary_mask[i] = True
            element_mask[i] = True
            subtypes[i] = elem['subtype']
            turn_directions[i] = elem['turn_direction']
            speed_limits[i] = elem['speed_limit']
        
        return {
            'boundary_points': boundary_points,
            'boundary_mask': boundary_mask,
            'element_mask': element_mask,
            'subtypes': subtypes,
            'turn_directions': turn_directions,
            'speed_limits': speed_limits,
        }
    
    def _transform_points(self, points: np.ndarray, transform: np.ndarray) -> np.ndarray:
        """Transform 3D points using 4x4 transformation matrix"""
        N = points.shape[0]
        points_homo = np.ones((N, 4))
        points_homo[:, :3] = points
        points_transformed = (transform @ points_homo.T).T
        return points_transformed[:, :3]


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Custom collate function to handle variable number of cameras.
    
    Note: This assumes all samples in the batch have the same number of cameras.
    If camera dropout is used during training, the number may vary.
    """
    num_cameras = [sample['images'].shape[0] for sample in batch]
    if len(set(num_cameras)) > 1:
        max_cameras = max(num_cameras)
        
        for sample in batch:
            n_cam = sample['images'].shape[0]
            if n_cam < max_cameras:
                pad_size = max_cameras - n_cam
                sample['images'] = torch.cat([
                    sample['images'],
                    torch.zeros(pad_size, *sample['images'].shape[1:])
                ], dim=0)
                sample['camera_intrinsics'] = torch.cat([
                    sample['camera_intrinsics'],
                    torch.zeros(pad_size, 3, 3)
                ], dim=0)
                sample['camera_extrinsics'] = torch.cat([
                    sample['camera_extrinsics'],
                    torch.eye(4).unsqueeze(0).repeat(pad_size, 1, 1)
                ], dim=0)
    
    # Stack batch
    images = torch.stack([sample['images'] for sample in batch])
    camera_intrinsics = torch.stack([sample['camera_intrinsics'] for sample in batch])
    camera_extrinsics = torch.stack([sample['camera_extrinsics'] for sample in batch])
    
    # Stack map elements
    map_elements = {
        'boundary_points': torch.stack([sample['map_elements']['boundary_points'] for sample in batch]),
        'boundary_mask': torch.stack([sample['map_elements']['boundary_mask'] for sample in batch]),
        'element_mask': torch.stack([sample['map_elements']['element_mask'] for sample in batch]),
        'subtypes': torch.stack([sample['map_elements']['subtypes'] for sample in batch]),
        'turn_directions': torch.stack([sample['map_elements']['turn_directions'] for sample in batch]),
        'speed_limits': torch.stack([sample['map_elements']['speed_limits'] for sample in batch]),
    }
    
    frame_ids = [sample['frame_id'] for sample in batch]
    trajectory_names = [sample['trajectory_name'] for sample in batch]
    
    return {
        'images': images,
        'camera_intrinsics': camera_intrinsics,
        'camera_extrinsics': camera_extrinsics,
        'map_elements': map_elements,
        'frame_ids': frame_ids,
        'trajectory_names': trajectory_names,
    }
