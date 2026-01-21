#!/usr/bin/env python3
"""
Interactive Pygame-based BEVFormer Visualization Tool

This script provides an interactive visualization interface for exploring
BEVFormer map reconstruction datasets and model predictions in real-time.

Features:
- Load dataset from extracted_data.json
- Real-time model inference with CUDA acceleration
- Interactive camera image display
- Ground truth and prediction BEV map rendering
- Keyboard controls for navigation
- Toggle views, zoom, and pan capabilities
- Performance monitoring (FPS, inference time)

Usage:
    python pygame_visualizer.py \
        --data_json /path/to/extracted_data.json \
        --checkpoint /path/to/checkpoint.pth \
        [--no_cuda] [--bev_range 80.0]
"""

import pygame
import torch
import torch.nn as nn
import numpy as np
import cv2
import argparse
import time
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Union
import os

from data.dataset import BEVMapDataset
from models.bevformer_map_model import build_bevformer_map_predictor

# Optional TensorRT support
try:
    from deployment.tensorrt_engine import TensorRTEngine
    TRT_AVAILABLE = True
except ImportError:
    TRT_AVAILABLE = False

# Optional ONNX Runtime support
try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False


class PygameInteractiveBEVViewer:
    """Interactive pygame-based viewer for BEVFormer datasets and predictions"""
    
    # Color schemes for different lanelet types
    SUBTYPE_COLORS = {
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
    
    def __init__(
        self,
        data_path: str,
        checkpoint_path: Optional[str] = None,
        trt_engine_path: Optional[str] = None,
        onnx_model_path: Optional[str] = None,
        use_cuda: bool = True,
        bev_range: float = 80.0,
        window_size: Tuple[int, int] = (2560, 1440),
    ):
        """
        Initialize pygame viewer
        
        Args:
            data_path: Path to dataset (index.json or directory with index.json)
            checkpoint_path: Path to model checkpoint (.pth) (optional)
            trt_engine_path: Path to TensorRT engine (.trt) (optional)
            onnx_model_path: Path to ONNX model (.onnx) (optional)
            use_cuda: Enable CUDA acceleration
            bev_range: BEV range in meters
            window_size: Window dimensions (width, height)
        
        Backend priority: TensorRT > ONNX > PyTorch
        """
        # Initialize pygame
        pygame.init()
        self.window_size = window_size
        self.screen = pygame.display.set_mode(window_size)
        pygame.display.set_caption("BEVFormer Interactive Viewer")
        
        # Load dataset
        print(f"Loading dataset from {data_path}...")
        self.dataset = BEVMapDataset(
            data_path=data_path,
            training=False,
            bev_range=(-bev_range, bev_range),
        )
        print(f"✓ Loaded {len(self.dataset)} frames")
        
        # Device setup
        self.device = torch.device('cuda' if use_cuda and torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Load model (TensorRT > ONNX > PyTorch priority)
        self.model = None
        self.trt_engine = None
        self.onnx_session = None
        self.use_trt = False
        self.use_onnx = False
        self.predictions = None
        
        if trt_engine_path and os.path.exists(trt_engine_path):
            # Load TensorRT engine (highest priority)
            print(f"Loading TensorRT engine from {trt_engine_path}...")
            self.trt_engine = self._load_trt_engine(trt_engine_path)
            self.use_trt = True
            print("✓ TensorRT engine loaded successfully")
        elif onnx_model_path and os.path.exists(onnx_model_path):
            # Load ONNX model
            print(f"Loading ONNX model from {onnx_model_path}...")
            self.onnx_session = self._load_onnx_model(onnx_model_path)
            self.use_onnx = True
            print("✓ ONNX model loaded successfully")
        elif checkpoint_path and os.path.exists(checkpoint_path):
            # Load PyTorch model
            print(f"Loading PyTorch model from {checkpoint_path}...")
            self.model = self._load_model(checkpoint_path, bev_range)
            print("✓ PyTorch model loaded successfully")
        else:
            print("No model checkpoint, ONNX model, or TensorRT engine provided - showing ground truth only")
        
        # Viewer state
        self.current_frame = 0
        self.camera_visible = [True] * 11  # Support 11 cameras (0-10)
        self.show_gt = True
        self.show_pred = True
        self.show_projections = True  # Toggle projections on camera images
        self.bev_zoom = 1.0
        self.bev_offset = [0, 0]
        self.auto_play = False
        self.dragging = False
        self.last_mouse_pos = None
        
        # Projection settings
        self.projection_z_height = 0.0  # Default Z height for BEV points
        self.confidence_threshold = 0.3  # Threshold for filtering predictions
        
        # Performance tracking
        self.fps = 0
        self.inference_time_ms = 0
        self.frame_times = []
        
        # Layout configuration for 11 cameras
        # Camera grid: 4 columns x 3 rows (last row has 3 cameras)
        # Larger window: cameras on left, BEV maps on right
        # Scale based on window size for 2K/4K support
        self._setup_layout(window_size)
        self.bev_range = bev_range
    
    def _setup_layout(self, window_size: Tuple[int, int]):
        """Setup layout dimensions based on window size"""
        width, height = window_size
        
        # Determine scale factor based on window width
        # Base layout designed for 1920px width
        if width >= 3200:  # 4K-ish
            scale = 1.6
        elif width >= 2400:  # 2.5K
            scale = 1.3
        elif width >= 2000:  # 2K
            scale = 1.1
        else:
            scale = 1.0
        
        # Camera thumbnails - larger for high-res screens
        # Base size: 320x180 (16:9 aspect ratio)
        base_cam_w, base_cam_h = 320, 180
        self.camera_grid_size = (int(base_cam_w * scale), int(base_cam_h * scale))
        
        # BEV map size scales with height
        base_bev = 480
        self.bev_size = min(int(base_bev * scale), (height - 150) // 2)
        
        # 4 columns of cameras
        self.camera_cols = 4
        
        # Fonts
        self.font_large = pygame.font.Font(None, 36)
        self.font_medium = pygame.font.Font(None, 24)
        self.font_small = pygame.font.Font(None, 18)
        
        # Initial inference
        if self.model is not None or self.trt_engine is not None or self.onnx_session is not None:
            self._run_inference()
    
    def _load_model(self, checkpoint_path: str, bev_range: float) -> nn.Module:
        """Load model from checkpoint"""
        # Build model
        model = build_bevformer_map_predictor({
            'backbone': 'resnet50',
            'pretrained_backbone': False,
            'bev_h': 200,
            'bev_w': 200,
            'bev_range': (-bev_range, bev_range),
            'embed_dim': 256,
            'num_map_queries': 256,
            'decoder_num_layers': 6,
        })
        
        # Load checkpoint (filter deprecated keys and use strict=False)
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            # Filter out deprecated spatial_cross_attention keys
            state_dict = {k: v for k, v in checkpoint['model_state_dict'].items() 
                          if 'spatial_cross_attention' not in k}
            model.load_state_dict(state_dict, strict=False)
        else:
            # Filter out deprecated spatial_cross_attention keys
            state_dict = {k: v for k, v in checkpoint.items() 
                          if 'spatial_cross_attention' not in k}
            model.load_state_dict(state_dict, strict=False)
        
        model = model.to(self.device)
        model.eval()
        
        return model
    
    def _load_trt_engine(self, engine_path: str) -> 'TensorRTEngine':
        """Load TensorRT engine"""
        if not TRT_AVAILABLE:
            raise RuntimeError("TensorRT is not available. Install tensorrt package.")
        return TensorRTEngine(engine_path, device=str(self.device))
    
    def _load_onnx_model(self, onnx_path: str) -> 'ort.InferenceSession':
        """Load ONNX model with ONNX Runtime"""
        if not ONNX_AVAILABLE:
            raise RuntimeError("ONNX Runtime is not available. Install with: pip install onnxruntime-gpu")
        
        # Use GPU if available
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        session = ort.InferenceSession(onnx_path, providers=providers)
        
        # Print provider info
        active_providers = session.get_providers()
        print(f"  ONNX Runtime providers: {active_providers}")
        
        return session
    
    def _project_3d_to_2d(
        self,
        points_3d: np.ndarray,
        K: np.ndarray,
        T_cam_to_ego: np.ndarray,
        img_w: int,
        img_h: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Project 3D points in ego frame to 2D image coordinates
        
        Args:
            points_3d: [N, 3] points in ego frame (x, y, z)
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
    
    def _run_inference(self):
        """Run model inference on current frame (TensorRT, ONNX, or PyTorch)"""
        if self.model is None and self.trt_engine is None and self.onnx_session is None:
            return
        
        
        # Get sample from dataset
        sample = self.dataset[self.current_frame]
        
        # Move to device and add batch dimension
        images = sample['images'].unsqueeze(0).to(self.device)
        camera_intrinsics = sample['camera_intrinsics'].unsqueeze(0).to(self.device)
        camera_extrinsics = sample['camera_extrinsics'].unsqueeze(0).to(self.device)
        
        # Output names in order (must match ONNX export)
        output_names = [
            'boundary_points',
            'confidence_logits',
            'subtypes_logits',
            'turn_directions_logits',
            'speed_limits',
            'confidence',
        ]
        
        start_time = time.time()
        # Run inference based on backend
        if self.use_trt:
            # TensorRT inference
            outputs = self.trt_engine(images)
            # TensorRT outputs are already tensors on GPU, convert to numpy
            self.predictions = {
                'boundary_points': outputs['boundary_points'][0].cpu().numpy(),
                'subtypes_logits': outputs['subtypes_logits'][0].cpu().numpy(),
                'turn_directions_logits': outputs['turn_directions_logits'][0].cpu().numpy(),
                'speed_limits': outputs['speed_limits'][0].cpu().numpy(),
            }
            # TensorRT model now includes confidence output
            if 'confidence' in outputs:
                self.predictions['confidence'] = outputs['confidence'][0].cpu().numpy()
            else:
                # Fallback: use softmax of subtypes as pseudo-confidence
                subtypes_probs = np.exp(self.predictions['subtypes_logits'])
                subtypes_probs = subtypes_probs / subtypes_probs.sum(axis=-1, keepdims=True)
                self.predictions['confidence'] = subtypes_probs.max(axis=-1)
        
        elif self.use_onnx:
            # ONNX Runtime inference
            onnx_inputs = {'images': images.cpu().numpy()}
            onnx_outputs = self.onnx_session.run(None, onnx_inputs)
            
            # Map ONNX outputs to dict (remove batch dimension)
            self.predictions = {
                'boundary_points': onnx_outputs[0][0],      # boundary_points
                'confidence_logits': onnx_outputs[1][0],    # confidence_logits
                'subtypes_logits': onnx_outputs[2][0],      # subtypes_logits
                'turn_directions_logits': onnx_outputs[3][0],  # turn_directions_logits
                'speed_limits': onnx_outputs[4][0],         # speed_limits
                'confidence': onnx_outputs[5][0],           # confidence
            }
        
        else:
            # PyTorch inference
            with torch.no_grad():
                outputs = self.model(images, camera_intrinsics, camera_extrinsics)
            
            # Store predictions (remove batch dimension)
            self.predictions = {
                'boundary_points': outputs['boundary_points'][0].cpu().numpy(),
                'subtypes_logits': outputs['subtypes_logits'][0].cpu().numpy(),
                'turn_directions_logits': outputs['turn_directions_logits'][0].cpu().numpy(),
                'speed_limits': outputs['speed_limits'][0].cpu().numpy(),
            }
            
            # Get confidence scores (if available)
            if 'confidence' in outputs:
                self.predictions['confidence'] = outputs['confidence'][0].cpu().numpy()
            else:
                # Fallback: use softmax of subtypes as pseudo-confidence
                subtypes_probs = np.exp(self.predictions['subtypes_logits'])
                subtypes_probs = subtypes_probs / subtypes_probs.sum(axis=-1, keepdims=True)
                self.predictions['confidence'] = subtypes_probs.max(axis=-1)
        
        # Get predicted classes
        self.predictions['subtypes'] = np.argmax(self.predictions['subtypes_logits'], axis=-1)
        self.predictions['turn_directions'] = np.argmax(self.predictions['turn_directions_logits'], axis=-1)
        
        # Calculate inference time
        self.inference_time_ms = (time.time() - start_time) * 1000
    
    def run(self):
        """Main render loop"""
        clock = pygame.time.Clock()
        running = True
        
        while running:
            frame_start = time.time()
            
            # Event handling
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    running = self._handle_keypress(event.key)
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:  # Left click
                        self.dragging = True
                        self.last_mouse_pos = event.pos
                    elif event.button == 4:  # Scroll up
                        self.bev_zoom = min(3.0, self.bev_zoom * 1.1)
                    elif event.button == 5:  # Scroll down
                        self.bev_zoom = max(0.5, self.bev_zoom / 1.1)
                elif event.type == pygame.MOUSEBUTTONUP:
                    if event.button == 1:
                        self.dragging = False
                elif event.type == pygame.MOUSEMOTION:
                    if self.dragging and self.last_mouse_pos:
                        dx = event.pos[0] - self.last_mouse_pos[0]
                        dy = event.pos[1] - self.last_mouse_pos[1]
                        self.bev_offset[0] += dx
                        self.bev_offset[1] += dy
                        self.last_mouse_pos = event.pos
            
            # Clear screen
            self.screen.fill((20, 20, 20))
            
            # Render frame
            self._render_frame()
            
            # Auto-play
            if self.auto_play:
                self.current_frame = (self.current_frame + 10) % len(self.dataset)
                if self.model is not None or self.trt_engine is not None or self.onnx_session is not None:
                    self._run_inference()
            
            # Update display
            pygame.display.flip()
            
            # Update FPS
            frame_time = time.time() - frame_start
            self.frame_times.append(frame_time)
            if len(self.frame_times) > 30:
                self.frame_times.pop(0)
            self.fps = 1.0 / (sum(self.frame_times) / len(self.frame_times))
            
            clock.tick(30)  # Target 30 FPS
        
        pygame.quit()
    
    def _handle_keypress(self, key) -> bool:
        """Handle keyboard input"""
        has_model = self.model is not None or self.trt_engine is not None or self.onnx_session is not None
        
        # Navigation
        if key == pygame.K_RIGHT:
            self.current_frame = min(len(self.dataset) - 1, self.current_frame + 1)
            if has_model:
                self._run_inference()
        elif key == pygame.K_LEFT:
            self.current_frame = max(0, self.current_frame - 1)
            if has_model:
                self._run_inference()
        elif key == pygame.K_PAGEDOWN:
            self.current_frame = min(len(self.dataset) - 1, self.current_frame + 10)
            if has_model:
                self._run_inference()
        elif key == pygame.K_PAGEUP:
            self.current_frame = max(0, self.current_frame - 10)
            if has_model:
                self._run_inference()
        
        # Toggles
        elif key == pygame.K_SPACE:
            self.auto_play = not self.auto_play
        elif key == pygame.K_g:
            self.show_gt = not self.show_gt
        elif key == pygame.K_p:
            self.show_pred = not self.show_pred
        elif key == pygame.K_o:  # Toggle projection overlay
            self.show_projections = not self.show_projections
        
        # Camera toggles (0-9 for cameras 0-9, minus key for camera 10)
        elif pygame.K_0 <= key <= pygame.K_9:
            cam_idx = key - pygame.K_0
            if cam_idx < len(self.camera_visible):
                self.camera_visible[cam_idx] = not self.camera_visible[cam_idx]
        elif key == pygame.K_BACKQUOTE:  # ` key for camera 10
            if 10 < len(self.camera_visible):
                self.camera_visible[10] = not self.camera_visible[10]
        
        # Zoom
        elif key == pygame.K_PLUS or key == pygame.K_EQUALS:
            self.bev_zoom = min(3.0, self.bev_zoom * 1.2)
        elif key == pygame.K_MINUS:
            self.bev_zoom = max(0.5, self.bev_zoom / 1.2)
        
        # Reset view
        elif key == pygame.K_r:
            self.bev_zoom = 1.0
            self.bev_offset = [0, 0]
        
        # Screenshot
        elif key == pygame.K_s:
            self._save_screenshot()
        
        # Quit
        elif key == pygame.K_q or key == pygame.K_ESCAPE:
            return False
        
        return True
    
    def _render_frame(self):
        """Render current frame"""
        sample = self.dataset[self.current_frame]
        
        # Render camera images
        self._render_camera_images(sample)
        
        # Render BEV maps
        self._render_bev_maps(sample)
        
        # Render status bar
        self._render_status_bar(sample)
        
        # Render help text
        self._render_help_text()
    
    def _render_camera_images(self, sample: Dict[str, Any]):
        """Render camera images in grid layout with projected map elements
        
        Layout for 11 cameras (4 columns x 3 rows):
        Row 0: cam0, cam1, cam2, cam3
        Row 1: cam4, cam5, cam6, cam7
        Row 2: cam8, cam9, cam10, (empty)
        """
        # Load original (non-normalized) images directly from disk
        frame_info = self.dataset.get_frame_info(self.current_frame)
        frame = frame_info['frame']
        camera_names = frame_info['camera_names']
        base_dir = frame_info['base_dir']
        
        n_cameras = len(camera_names)
        
        # Get camera parameters from sample (these are correctly scaled for model input size)
        camera_intrinsics = sample['camera_intrinsics'].numpy()  # [N_cam, 3, 3]
        camera_extrinsics = sample['camera_extrinsics'].numpy()  # [N_cam, 4, 4]
        
        # Get the model input size for projection scaling
        images_tensor = sample['images']
        _, _, model_h, model_w = images_tensor.shape
        
        # Grid layout: 4 columns for 11 cameras
        cols = self.camera_cols
        
        for i in range(n_cameras):
            if i >= len(self.camera_visible) or not self.camera_visible[i]:
                continue
            
            row = i // cols
            col = i % cols
            
            # Load original image from disk (not normalized)
            camera_name = camera_names[i]
            image_filename = frame['camera_images'][camera_name]
            image_path = os.path.join(base_dir, 'images', image_filename)
            img = cv2.imread(image_path)
            
            if img is None:
                # Fallback to tensor if image loading fails
                img = images_tensor[i].permute(1, 2, 0).numpy()
                img = (img * 255).astype(np.uint8)
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            
            # Get original image dimensions
            orig_h, orig_w = img.shape[:2]
            
            # Resize for display
            img_resized = cv2.resize(img, self.camera_grid_size)
            
            # Draw projections on the resized image if enabled
            if self.show_projections:
                # The intrinsics in sample are scaled for model input size (model_h x model_w)
                # We need to further scale for the original image -> display size
                # First, get unscaled intrinsics by reversing the model scaling
                K_model = camera_intrinsics[i].copy()
                
                # Compute intrinsics for original image size
                # K_model was scaled from original -> model size
                # So K_original = K_model / scale_factor
                scale_to_model_x = model_w / orig_w
                scale_to_model_y = model_h / orig_h
                
                K_original = K_model.copy()
                K_original[0, 0] /= scale_to_model_x  # fx
                K_original[1, 1] /= scale_to_model_y  # fy
                K_original[0, 2] /= scale_to_model_x  # cx
                K_original[1, 2] /= scale_to_model_y  # cy
                
                # Scale factor from original to display
                scale_x = self.camera_grid_size[0] / orig_w
                scale_y = self.camera_grid_size[1] / orig_h
                
                T_cam_to_ego = camera_extrinsics[i]
                
                # Project GT boundaries
                if self.show_gt:
                    gt_elements = sample['map_elements']
                    self._draw_projected_elements_on_image(
                        img_resized, gt_elements, K_original, T_cam_to_ego,
                        orig_w, orig_h, scale_x, scale_y,
                        is_gt=True
                    )
                
                # Project predicted boundaries
                if self.show_pred and self.predictions is not None:
                    self._draw_projected_elements_on_image(
                        img_resized, self.predictions, K_original, T_cam_to_ego,
                        orig_w, orig_h, scale_x, scale_y,
                        is_gt=False
                    )
            
            # Convert to pygame surface
            img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
            surface = pygame.surfarray.make_surface(img_rgb.swapaxes(0, 1))
            
            # Position
            x = 10 + col * (self.camera_grid_size[0] + 10)
            y = 10 + row * (self.camera_grid_size[1] + 10)
            
            # Draw
            self.screen.blit(surface, (x, y))
            
            # Draw border
            pygame.draw.rect(self.screen, (100, 100, 100), 
                           (x, y, self.camera_grid_size[0], self.camera_grid_size[1]), 2)
            
            # Draw camera label (use actual camera name)
            label = self.font_small.render(camera_name, True, (255, 255, 255))
            self.screen.blit(label, (x + 5, y + 5))
    
    def _draw_projected_elements_on_image(
        self,
        img: np.ndarray,
        map_data: Dict[str, Any],
        K: np.ndarray,
        T_cam_to_ego: np.ndarray,
        orig_w: int,
        orig_h: int,
        scale_x: float,
        scale_y: float,
        is_gt: bool
    ):
        """Draw projected map elements on camera image
        
        Each element has 40 boundary points: first 20 are left boundary, last 20 are right.
        We project and draw them separately to avoid connecting left and right.
        """
        if is_gt:
            # Ground truth data
            boundary_points = map_data['boundary_points']  # [N, 40, 2] or [N, 40, 3]
            element_mask = map_data['element_mask']
            subtypes = map_data['subtypes']
            
            # Convert tensors to numpy if needed
            if hasattr(boundary_points, 'numpy'):
                boundary_points = boundary_points.numpy()
            if hasattr(element_mask, 'numpy'):
                element_mask = element_mask.numpy()
            if hasattr(subtypes, 'numpy'):
                subtypes = subtypes.numpy()
            
            for elem_idx in range(len(element_mask)):
                if not element_mask[elem_idx]:
                    continue
                
                points = boundary_points[elem_idx]  # [40, 2] or [40, 3]
                subtype = int(subtypes[elem_idx])
                
                # Convert to 3D if only 2D
                if points.shape[-1] == 2:
                    points_3d = np.column_stack([points, np.zeros(len(points))])
                else:
                    points_3d = points
                
                # Split into left and right boundaries (20 points each)
                left_3d = points_3d[:20]
                right_3d = points_3d[20:]
                
                # Get color (GT is green-ish)
                color = (0, 200, 0)  # Green for GT
                
                # Project and draw left boundary
                left_2d, left_valid = self._project_3d_to_2d(left_3d, K, T_cam_to_ego, orig_w, orig_h)
                if left_valid.sum() >= 2:
                    left_2d[:, 0] *= scale_x
                    left_2d[:, 1] *= scale_y
                    valid_left = left_2d[left_valid].astype(np.int32)
                    cv2.polylines(img, [valid_left], isClosed=False, color=color, thickness=2)
                
                # Project and draw right boundary
                right_2d, right_valid = self._project_3d_to_2d(right_3d, K, T_cam_to_ego, orig_w, orig_h)
                if right_valid.sum() >= 2:
                    right_2d[:, 0] *= scale_x
                    right_2d[:, 1] *= scale_y
                    valid_right = right_2d[right_valid].astype(np.int32)
                    cv2.polylines(img, [valid_right], isClosed=False, color=color, thickness=2)
        else:
            # Predicted data
            boundary_points = map_data['boundary_points']  # [N, 40, 2] or [N, 40, 3]
            subtypes = map_data.get('subtypes', np.zeros(len(boundary_points)))
            
            # Get confidence scores
            if 'confidence' in map_data:
                confidence = map_data['confidence']
            else:
                confidence = np.ones(len(boundary_points))

            number_of_predictions = 0
            
            for elem_idx in range(len(boundary_points)):
                # Filter by confidence
                if confidence[elem_idx] < self.confidence_threshold:
                    continue
                
                number_of_predictions += 1
                points = boundary_points[elem_idx]  # [40, 2] or [40, 3]
                
                # Skip if all zeros
                if np.abs(points).max() < 0.1:
                    continue
                
                # Convert to 3D if only 2D
                if points.shape[-1] == 2:
                    points_3d = np.column_stack([points, np.zeros(len(points))])
                else:
                    points_3d = points
                
                # Split into left and right boundaries (20 points each)
                left_3d = points_3d[:20]
                right_3d = points_3d[20:]
                
                # Get color (Predictions are blue-ish, with alpha based on confidence)
                conf = float(confidence[elem_idx])
                color = (int(255 * conf), int(100 * conf), 255)  # Blue/magenta for predictions
                
                # Project and draw left boundary
                left_2d, left_valid = self._project_3d_to_2d(left_3d, K, T_cam_to_ego, orig_w, orig_h)
                if left_valid.sum() >= 2:
                    left_2d[:, 0] *= scale_x
                    left_2d[:, 1] *= scale_y
                    valid_left = left_2d[left_valid].astype(np.int32)
                    cv2.polylines(img, [valid_left], isClosed=False, color=color, thickness=1)
                
                # Project and draw right boundary
                right_2d, right_valid = self._project_3d_to_2d(right_3d, K, T_cam_to_ego, orig_w, orig_h)
                if right_valid.sum() >= 2:
                    right_2d[:, 0] *= scale_x
                    right_2d[:, 1] *= scale_y
                    valid_right = right_2d[right_valid].astype(np.int32)
                    cv2.polylines(img, [valid_right], isClosed=False, color=color, thickness=1)
    
            print(f"Number of predictions: {number_of_predictions}")
    
    def _render_bev_maps(self, sample: Dict[str, Any]):
        """Render BEV ground truth and predictions side by side
        
        BEV maps are positioned to the right of the camera grid
        """
        # Calculate positions (right side of camera grid)
        # Camera grid width: 4 * (280 + 10) + 10 = 1170
        camera_grid_width = self.camera_cols * (self.camera_grid_size[0] + 10) + 10
        
        # BEV maps start after camera grid
        bev_x = camera_grid_width + 20
        bev_y = 50
        
        # Stack GT and Pred vertically
        gt_y = bev_y
        pred_y = bev_y + self.bev_size + 60  # Below GT with spacing for title
        
        # Ground truth
        if self.show_gt:
            self._render_bev_map(
                sample['map_elements'],
                position=(bev_x, gt_y),
                title="Ground Truth",
                is_gt=True
            )
        
        # Predictions
        if self.show_pred and self.predictions is not None:
            self._render_bev_map(
                self.predictions,
                position=(bev_x, pred_y),
                title="Prediction",
                is_gt=False
            )
    
    def _render_bev_map(
        self,
        map_data: Dict[str, Any],
        position: Tuple[int, int],
        title: str,
        is_gt: bool
    ):
        """Render a single BEV map"""
        x, y = position
        
        # Draw background
        bg_rect = pygame.Rect(x, y, self.bev_size, self.bev_size)
        pygame.draw.rect(self.screen, (40, 40, 40), bg_rect)
        pygame.draw.rect(self.screen, (80, 80, 80), bg_rect, 2)
        
        # Draw title
        title_text = self.font_medium.render(title, True, (255, 255, 255))
        self.screen.blit(title_text, (x + 10, y - 30))
        
        # Draw grid
        self._draw_grid(x, y)
        
        # Draw map elements
        if is_gt:
            self._draw_gt_elements(map_data, x, y)
        else:
            self._draw_pred_elements(map_data, x, y)
        
        # Draw ego vehicle
        self._draw_ego_vehicle(x, y)
    
    def _draw_grid(self, x: int, y: int):
        """Draw BEV grid"""
        center_x = x + self.bev_size // 2
        center_y = y + self.bev_size // 2
        
        # Grid lines every 10 meters
        grid_spacing_m = 10.0
        pixels_per_meter = (self.bev_size / 2) / self.bev_range * self.bev_zoom
        grid_spacing_px = int(grid_spacing_m * pixels_per_meter)
        
        if grid_spacing_px > 10:  # Only draw if not too dense
            for i in range(-10, 11):
                offset = int(i * grid_spacing_px) + int(self.bev_offset[0])
                
                # Vertical lines
                line_x = center_x + offset
                if x < line_x < x + self.bev_size:
                    pygame.draw.line(self.screen, (60, 60, 60),
                                   (line_x, y), (line_x, y + self.bev_size), 1)
                
                # Horizontal lines
                line_y = center_y + offset
                if y < line_y < y + self.bev_size:
                    pygame.draw.line(self.screen, (60, 60, 60),
                                   (x, line_y), (x + self.bev_size, line_y), 1)
        
        # Center crosshair
        pygame.draw.line(self.screen, (100, 100, 255),
                        (center_x - 10, center_y), (center_x + 10, center_y), 2)
        pygame.draw.line(self.screen, (100, 100, 255),
                        (center_x, center_y - 10), (center_x, center_y + 10), 2)
    
    def _draw_gt_elements(self, map_elements: Dict[str, Any], x: int, y: int):
        """Draw ground truth map elements"""
        boundary_points = map_elements['boundary_points']  # [N, 40, 2] or [N, 40, 3]
        boundary_mask = map_elements['boundary_mask']      # [N, 40]
        element_mask = map_elements['element_mask']        # [N]
        subtypes = map_elements['subtypes']                # [N]
        
        for i in range(len(element_mask)):
            if not element_mask[i]:
                continue
            
            # Extract XY coordinates only (handle both 2D and 3D points)
            points = boundary_points[i]  # [40, 2] or [40, 3]
            if hasattr(points, 'numpy'):
                points = points.numpy()
            if points.shape[-1] == 3:
                points = points[:, :2]  # Take only XY
            
            mask = boundary_mask[i]      # [40]
            if hasattr(mask, 'numpy'):
                mask = mask.numpy()
            subtype = subtypes[i].item() if hasattr(subtypes[i], 'item') else subtypes[i]
            
            # Get valid points
            valid_points = points[mask > 0]
            if len(valid_points) < 2:
                continue
            
            # Split into left and right boundaries (20 points each)
            mid = len(valid_points) // 2
            left_boundary = valid_points[:mid]
            right_boundary = valid_points[mid:]
            
            # Get color
            color = self.SUBTYPE_COLORS.get(int(subtype), (200, 200, 200))
            
            # Draw boundaries
            self._draw_polyline(left_boundary, x, y, color, width=2)
            self._draw_polyline(right_boundary, x, y, color, width=2)
    
    def _draw_pred_elements(self, predictions: Dict[str, Any], x: int, y: int):
        """Draw predicted map elements"""
        boundary_points = predictions['boundary_points']  # [N, 40, 3] (XYZ)
        subtypes = predictions['subtypes']                # [N]
        
        # Use actual confidence scores
        if 'confidence' in predictions:
            confidence = predictions['confidence']
        else:
            confidence = np.ones(len(subtypes))
        
        threshold = self.confidence_threshold
        
        for i in range(len(subtypes)):
            if confidence[i] < threshold:
                continue
            
            # Extract XY coordinates only (model outputs 3D points)
            points = boundary_points[i, :, :2]  # [40, 2] - take only XY
            subtype = int(subtypes[i])
            
            # Check if points are valid (not all zeros)
            if np.abs(points).max() < 0.1:
                continue
            
            # Split into left and right boundaries
            left_boundary = points[:20]
            right_boundary = points[20:]
            
            # Get color
            color = self.SUBTYPE_COLORS.get(subtype, (200, 200, 200))
            
            # Draw boundaries (slightly transparent)
            alpha_color = tuple(int(c * 0.8) for c in color)
            self._draw_polyline(left_boundary, x, y, alpha_color, width=2)
            self._draw_polyline(right_boundary, x, y, alpha_color, width=2)
    
    def _draw_polyline(
        self,
        points: np.ndarray,
        x: int,
        y: int,
        color: Tuple[int, int, int],
        width: int = 2
    ):
        """Draw a polyline on BEV map"""
        if len(points) < 2:
            return
        
        center_x = x + self.bev_size // 2
        center_y = y + self.bev_size // 2
        pixels_per_meter = (self.bev_size / 2) / self.bev_range * self.bev_zoom
        
        screen_points = []
        for point in points:
            px = center_x + int(point[0] * pixels_per_meter) + int(self.bev_offset[0])
            py = center_y - int(point[1] * pixels_per_meter) + int(self.bev_offset[1])  # Flip Y
            
            # Check if point is in bounds
            if x <= px <= x + self.bev_size and y <= py <= y + self.bev_size:
                screen_points.append((px, py))
        
        if len(screen_points) >= 2:
            pygame.draw.lines(self.screen, color, False, screen_points, width)
    
    def _draw_ego_vehicle(self, x: int, y: int):
        """Draw ego vehicle at center
        
        BEV coordinate system:
        - X (forward) → screen right
        - Y (left) → screen up
        So vehicle length is horizontal, width is vertical
        """
        center_x = x + self.bev_size // 2 + int(self.bev_offset[0])
        center_y = y + self.bev_size // 2 + int(self.bev_offset[1])
        
        # Draw as a simple rectangle (length along X/horizontal, width along Y/vertical)
        vehicle_length = 15  # Along X (forward) → horizontal
        vehicle_width = 8    # Along Y (left/right) → vertical
        
        rect = pygame.Rect(
            center_x - vehicle_length // 2,  # Length along screen X
            center_y - vehicle_width // 2,   # Width along screen Y
            vehicle_length,
            vehicle_width
        )
        pygame.draw.rect(self.screen, (255, 100, 100), rect)
        pygame.draw.rect(self.screen, (255, 200, 200), rect, 2)
        
        # Draw heading indicator (pointing right = forward/+X direction)
        pygame.draw.line(
            self.screen,
            (255, 200, 200),
            (center_x, center_y),
            (center_x + vehicle_length, center_y),  # Arrow pointing right
            3
        )
    
    def _render_status_bar(self, sample: Dict[str, Any]):
        """Render status bar at bottom"""
        y = self.window_size[1] - 60
        
        # Background
        pygame.draw.rect(self.screen, (30, 30, 30),
                        (0, y, self.window_size[0], 60))
        
        # Frame info
        frame_text = f"Frame: {self.current_frame + 1}/{len(self.dataset)}"
        text = self.font_medium.render(frame_text, True, (255, 255, 255))
        self.screen.blit(text, (20, y + 20))
        
        # FPS
        fps_text = f"FPS: {self.fps:.1f}"
        text = self.font_medium.render(fps_text, True, (100, 255, 100))
        self.screen.blit(text, (300, y + 20))
        
        # Inference time and backend indicator
        if self.model is not None or self.trt_engine is not None or self.onnx_session is not None:
            if self.use_trt:
                backend = "TRT"
            elif self.use_onnx:
                backend = "ONNX"
            else:
                backend = "PyTorch"
            inf_text = f"Inference ({backend}): {self.inference_time_ms:.1f}ms"
            text = self.font_medium.render(inf_text, True, (255, 200, 100))
            self.screen.blit(text, (500, y + 20))
        
        # Auto-play indicator
        if self.auto_play:
            play_text = "▶ AUTO-PLAY"
            text = self.font_medium.render(play_text, True, (100, 255, 100))
            self.screen.blit(text, (800, y + 20))
        
        # Zoom
        zoom_text = f"Zoom: {self.bev_zoom:.1f}x"
        text = self.font_small.render(zoom_text, True, (200, 200, 200))
        self.screen.blit(text, (1000, y + 25))
        
        # Projection status
        proj_text = "PROJ: ON" if self.show_projections else "PROJ: OFF"
        proj_color = (100, 255, 100) if self.show_projections else (150, 150, 150)
        text = self.font_small.render(proj_text, True, proj_color)
        self.screen.blit(text, (1150, y + 25))
        
        # GT/Pred status
        status_parts = []
        if self.show_gt:
            status_parts.append("GT")
        if self.show_pred:
            status_parts.append("PRED")
        status_text = " | ".join(status_parts) if status_parts else "NONE"
        text = self.font_small.render(f"Show: {status_text}", True, (200, 200, 200))
        self.screen.blit(text, (1300, y + 25))
    
    def _render_help_text(self):
        """Render help text in corner"""
        help_lines = [
            "← →: Navigate frames",
            "PgUp/Dn: Skip 10 frames",
            "Space: Auto-play",
            "0-9: Toggle cam 0-9",
            "`: Toggle cam 10",
            "G: Toggle GT",
            "P: Toggle predictions",
            "O: Toggle projections",
            "+/-: Zoom BEV",
            "R: Reset view",
            "S: Screenshot",
            "Q: Quit",
        ]
        
        x = self.window_size[0] - 200
        y = 10
        
        # Background
        pygame.draw.rect(self.screen, (20, 20, 20, 200),
                        (x - 10, y - 5, 195, len(help_lines) * 18 + 10))
        
        # Text
        for i, line in enumerate(help_lines):
            text = self.font_small.render(line, True, (200, 200, 200))
            self.screen.blit(text, (x, y + i * 18))
    
    def _save_screenshot(self):
        """Save screenshot to file"""
        output_dir = Path("screenshots")
        output_dir.mkdir(exist_ok=True)
        
        filename = f"bevformer_frame_{self.current_frame:06d}.png"
        filepath = output_dir / filename
        
        pygame.image.save(self.screen, str(filepath))
        print(f"Screenshot saved: {filepath}")


def main():
    parser = argparse.ArgumentParser(description='Interactive BEVFormer Pygame Visualizer')
    parser.add_argument('--data_json', type=str, required=True,
                       help='Path to extracted_data.json')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to model checkpoint (.pth)')
    parser.add_argument('--trt_engine', type=str, default=None,
                       help='Path to TensorRT engine (.trt)')
    parser.add_argument('--onnx_model', type=str, default=None,
                       help='Path to ONNX model (.onnx)')
    parser.add_argument('--no_cuda', action='store_true',
                       help='Disable CUDA acceleration')
    parser.add_argument('--bev_range', type=float, default=50.0,
                       help='BEV range in meters (default: 50.0, must match training)')
    parser.add_argument('--window_width', type=int, default=2560,
                       help='Window width (default: 2560 for 2K)')
    parser.add_argument('--window_height', type=int, default=1440,
                       help='Window height (default: 1440 for 2K)')
    parser.add_argument('--resolution', type=str, default=None,
                       choices=['1080p', '2k', '1440p', '4k', 'fullscreen'],
                       help='Preset resolution: 1080p (1920x1080), 2k (2560x1440), 1440p (2560x1440), 4k (3840x2160), fullscreen')
    
    args = parser.parse_args()
    
    # Validate arguments - show priority info
    backends_provided = []
    if args.trt_engine:
        backends_provided.append("TensorRT")
    if args.onnx_model:
        backends_provided.append("ONNX")
    if args.checkpoint:
        backends_provided.append("PyTorch")
    
    if len(backends_provided) > 1:
        print(f"Multiple backends provided: {backends_provided}")
        print("Using priority: TensorRT > ONNX > PyTorch")
    
    # Determine window size from preset or explicit values
    resolution_presets = {
        '1080p': (1920, 1080),
        '2k': (2560, 1440),
        '1440p': (2560, 1440),
        '4k': (3840, 2160),
    }
    
    if args.resolution == 'fullscreen':
        # Initialize pygame to get display info
        pygame.init()
        display_info = pygame.display.Info()
        window_size = (display_info.current_w, display_info.current_h)
        pygame.quit()
        print(f"Using fullscreen resolution: {window_size[0]}x{window_size[1]}")
    elif args.resolution and args.resolution in resolution_presets:
        window_size = resolution_presets[args.resolution]
        print(f"Using {args.resolution} resolution: {window_size[0]}x{window_size[1]}")
    else:
        window_size = (args.window_width, args.window_height)
    
    # Create viewer
    viewer = PygameInteractiveBEVViewer(
        data_path=args.data_json,
        checkpoint_path=args.checkpoint,
        trt_engine_path=args.trt_engine,
        onnx_model_path=args.onnx_model,
        use_cuda=not args.no_cuda,
        bev_range=args.bev_range,
        window_size=window_size,
    )
    
    # Run
    viewer.run()


if __name__ == '__main__':
    main()

