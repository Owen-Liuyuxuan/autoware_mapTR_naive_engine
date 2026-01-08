"""Data augmentation transforms for multi-camera images and map elements"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import random


class BEVMapTransforms:
    """Augmentation transforms for BEVFormer map dataset"""
    
    def __init__(
        self,
        training: bool = True,
        image_size: Tuple[int, int] = (360, 640),  # (height, width)
        color_jitter: bool = True,
        random_rotation: bool = False,
        max_rotation: float = 0.1,  # radians (~5.7 degrees)
        random_translation: bool = False,
        max_translation: float = 5.0,  # meters
        camera_dropout: bool = False,  # Disabled: keep all cameras during training
        camera_dropout_prob: float = 0.2,
    ):
        self.training = training
        self.image_size = image_size  # (height, width)
        self.color_jitter = color_jitter
        self.random_rotation = random_rotation
        self.max_rotation = max_rotation
        self.random_translation = random_translation
        self.max_translation = max_translation
        self.camera_dropout = camera_dropout
        self.camera_dropout_prob = camera_dropout_prob
        
        # Image normalization (ImageNet stats)
        self.normalize = T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
        
        # Color jitter transform
        if self.color_jitter:
            self.color_jitter_transform = T.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.1
            )
    
    def __call__(
        self,
        images: List[np.ndarray],
        camera_intrinsics: List[np.ndarray],
        camera_extrinsics: List[np.ndarray],
        map_elements: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Apply transforms to images and map elements
        
        Args:
            images: List of [H, W, 3] numpy arrays (BGR format from OpenCV)
            camera_intrinsics: List of [3, 3] intrinsic matrices
            camera_extrinsics: List of [4, 4] extrinsic matrices (camera to ego)
            map_elements: Dict with map element tensors in ego frame
        
        Returns:
            images_tensor: [N_cam, 3, H, W] tensor
            intrinsics_list: List of [3, 3] tensors
            extrinsics_list: List of [4, 4] tensors
            map_elements: Augmented map elements
        """
        # 1. Apply spatial augmentation (rotation/translation) if training
        if self.training:
            if self.random_rotation or self.random_translation:
                map_elements, camera_extrinsics = self._apply_spatial_augmentation(
                    map_elements, camera_extrinsics
                )
        
        # 2. Process images
        processed_images = []
        for img in images:
            # Convert BGR to RGB
            img_rgb = img[:, :, ::-1].copy()
            
            # Convert to PIL for transforms
            img_pil = TF.to_pil_image(img_rgb)
            
            # Resize - TF.resize expects (height, width)
            img_pil = TF.resize(img_pil, self.image_size, antialias=True)
            
            # Color jitter (only during training)
            if self.training and self.color_jitter:
                img_pil = self.color_jitter_transform(img_pil)
            
            # To tensor and normalize
            img_tensor = TF.to_tensor(img_pil)
            img_tensor = self.normalize(img_tensor)
            
            processed_images.append(img_tensor)
        
        # 3. Camera dropout (randomly drop some cameras during training)
        if self.training and self.camera_dropout and len(processed_images) > 1:
            num_cameras = len(processed_images)
            num_to_drop = random.randint(0, min(2, num_cameras - 1))  # Keep at least 1 camera
            
            if num_to_drop > 0:
                keep_indices = random.sample(range(num_cameras), num_cameras - num_to_drop)
                keep_indices.sort()
                
                processed_images = [processed_images[i] for i in keep_indices]
                camera_intrinsics = [camera_intrinsics[i] for i in keep_indices]
                camera_extrinsics = [camera_extrinsics[i] for i in keep_indices]
        
        # 4. Stack images and convert camera params to tensors
        images_tensor = torch.stack(processed_images)  # [N_cam, 3, H, W]
        
        intrinsics_list = [torch.from_numpy(K).float() for K in camera_intrinsics]
        extrinsics_list = [torch.from_numpy(T).float() for T in camera_extrinsics]
        
        # 5. Update intrinsics for image resizing
        intrinsics_list = self._update_intrinsics_for_resize(
            intrinsics_list, images[0].shape[:2], self.image_size
        )
        
        return images_tensor, intrinsics_list, extrinsics_list, map_elements
    
    def _apply_spatial_augmentation(
        self,
        map_elements: Dict[str, torch.Tensor],
        camera_extrinsics: List[np.ndarray]
    ) -> Tuple[Dict[str, torch.Tensor], List[np.ndarray]]:
        """Apply random rotation and translation to ego frame"""
        # Generate random rotation and translation
        if self.random_rotation:
            theta = random.uniform(-self.max_rotation, self.max_rotation)
        else:
            theta = 0.0
        
        if self.random_translation:
            tx = random.uniform(-self.max_translation, self.max_translation)
            ty = random.uniform(-self.max_translation, self.max_translation)
        else:
            tx, ty = 0.0, 0.0
        
        # Create augmentation transformation matrix
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        
        aug_transform = np.eye(4)
        aug_transform[0:2, 0:2] = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
        aug_transform[0, 3] = tx
        aug_transform[1, 3] = ty
        
        # Apply to map boundaries
        boundary_points = map_elements['boundary_points']  # [N, 40, 3] (XYZ)
        N, P, D = boundary_points.shape
        
        # Convert to homogeneous coordinates
        ones = torch.ones(N, P, 1)
        boundary_homo = torch.cat([boundary_points, ones], dim=-1)  # [N, 40, 4]
        
        # Apply transformation (rotation around Z-axis preserves Z coordinates)
        aug_transform_tensor = torch.from_numpy(aug_transform).float()
        boundary_homo_transformed = torch.matmul(
            boundary_homo,
            aug_transform_tensor.T
        )
        
        # Keep XYZ coordinates (Z is preserved by the rotation around Z-axis)
        map_elements['boundary_points'] = boundary_homo_transformed[..., :3]
        
        # Update camera extrinsics (cameras are in ego frame, so we need to transform them too)
        aug_transform_inv = np.linalg.inv(aug_transform)
        camera_extrinsics = [aug_transform_inv @ T for T in camera_extrinsics]
        
        return map_elements, camera_extrinsics
    
    def _update_intrinsics_for_resize(
        self,
        intrinsics_list: List[torch.Tensor],
        original_size: Tuple[int, int],
        new_size: Tuple[int, int]
    ) -> List[torch.Tensor]:
        """
        Update intrinsic matrices for image resizing
        
        Args:
            original_size: (height, width) of original image
            new_size: (height, width) of resized image
        """
        orig_h, orig_w = original_size
        new_h, new_w = new_size
        
        scale_x = new_w / orig_w
        scale_y = new_h / orig_h
        
        updated_intrinsics = []
        for K in intrinsics_list:
            K_updated = K.clone()
            K_updated[0, 0] *= scale_x  # fx
            K_updated[1, 1] *= scale_y  # fy
            K_updated[0, 2] *= scale_x  # cx
            K_updated[1, 2] *= scale_y  # cy
            updated_intrinsics.append(K_updated)
        
        return updated_intrinsics


class RandomCameraBrightness:
    """Apply random brightness to individual cameras independently"""
    
    def __init__(self, brightness_range: Tuple[float, float] = (0.8, 1.2)):
        self.brightness_range = brightness_range
    
    def __call__(self, images: List[torch.Tensor]) -> List[torch.Tensor]:
        """Apply random brightness to each camera"""
        augmented = []
        for img in images:
            factor = random.uniform(*self.brightness_range)
            augmented.append(img * factor)
        return augmented

