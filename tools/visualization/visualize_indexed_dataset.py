#!/usr/bin/env python3
"""


Beautiful visualization script for indexed learning datasets

This script provides visualization tools for PyTorch datasets after they've
been indexed and processed by the learning system, including data augmentation
effects, batch composition, and model-ready tensors.

Usage (from bevformer_map/ directory):
    python tools/visualization/visualize_indexed_dataset.py --data_json /path/to/data.json
"""

import sys
import os
# Add working directory (bevformer_map/) to path when running as script
sys.path.insert(0, os.getcwd())

import torch
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon, FancyBboxPatch, Rectangle
from matplotlib.gridspec import GridSpec
from pathlib import Path
from typing import Dict, Optional
import os

from data.dataset import BEVMapDataset, collate_fn
from data.transforms import BEVMapTransforms


class IndexedDatasetVisualizer:
    """Interactive visualizer for indexed PyTorch datasets"""
    
    # Color schemes
    SUBTYPE_COLORS = {
        0: ('#808080', 'road'),
        1: ('#D3D3D3', 'private'),
        2: ('#4169E1', 'highway'),
        3: ('#90EE90', 'play_street'),
        4: ('#FF8C00', 'emergency_lane'),
        5: ('#FFD700', 'bus_lane'),
        6: ('#00CED1', 'bicycle_lane'),
        7: ('#FF69B4', 'exit'),
        8: ('#98FB98', 'walkway'),
        9: ('#DDA0DD', 'shared_walkway'),
        10: ('#F0E68C', 'crosswalk'),
    }
    
    def __init__(
        self,
        data_json_path: str,
        image_size: tuple = (360, 640),
        training_mode: bool = False,
    ):
        """
        Initialize visualizer
        
        Args:
            data_json_path: Path to extracted_data.json
            image_size: Image resize dimensions (H, W)
            training_mode: Whether to use training augmentations
        """
        self.data_json_path = data_json_path
        self.training_mode = training_mode
        
        # Create transform
        self.transform = BEVMapTransforms(
            training=training_mode,
            image_size=image_size,
            color_jitter=training_mode,
            random_rotation=training_mode,
            random_translation=training_mode,
            camera_dropout=training_mode,
        )
        
        # Create dataset
        print(f"Loading indexed dataset (training_mode={training_mode})...")
        self.dataset = BEVMapDataset(
            data_path=data_json_path,
            transform=self.transform,
            training=training_mode,
        )
        
        print(f"✓ Loaded {len(self.dataset)} samples")
        print(f"✓ Max map elements: {self.dataset.max_map_elements}")
        print(f"✓ BEV range: {self.dataset.bev_range}")
    
    def visualize_sample(
        self,
        sample_idx: int,
        save_path: Optional[str] = None,
        show: bool = True,
    ):
        """
        Visualize a single indexed sample
        
        Args:
            sample_idx: Index of sample
            save_path: Path to save figure
            show: Whether to display figure
        """
        if sample_idx >= len(self.dataset):
            print(f"Error: Sample {sample_idx} out of range (max: {len(self.dataset)-1})")
            return
        
        # Get sample
        print(f"Loading sample {sample_idx}...")
        sample = self.dataset[sample_idx]
        
        # Create figure
        fig = plt.figure(figsize=(24, 16))
        gs = GridSpec(4, 4, figure=fig, hspace=0.4, wspace=0.4)
        
        # Title
        mode_str = "TRAINING MODE (with augmentation)" if self.training_mode else "VALIDATION MODE (no augmentation)"
        fig.suptitle(
            f"Indexed Dataset Sample {sample_idx} | Frame ID: {sample['frame_id']} | {mode_str}",
            fontsize=16, fontweight='bold', color='darkblue'
        )
        
        # 1. Camera images (top 2 rows)
        self._plot_camera_grid(fig, gs, sample)
        
        # 2. BEV map view (bottom left - large)
        ax_bev = fig.add_subplot(gs[2:, :2])
        self._plot_bev_map(ax_bev, sample)
        
        # 3. Tensor information (bottom middle)
        ax_info = fig.add_subplot(gs[2, 2])
        self._plot_tensor_info(ax_info, sample)
        
        # 4. Map element statistics (bottom right)
        ax_stats = fig.add_subplot(gs[2, 3])
        self._plot_map_statistics(ax_stats, sample)
        
        # 5. Camera parameters visualization (third row right)
        ax_cam = fig.add_subplot(gs[3, 2:])
        self._plot_camera_params(ax_cam, sample)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved visualization to {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def _plot_camera_grid(self, fig, gs, sample):
        """Plot grid of camera images with projected GT lanelets"""
        images = sample['images']  # [N_cam, 3, H, W]
        N_cam = images.shape[0]
        
        # Denormalize images
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        images_denorm = images * std + mean
        images_denorm = images_denorm.clamp(0, 1)
        
        # Get GT boundaries and camera params
        boundary_points = sample['map_elements']['boundary_points']  # [N, 40, 3]
        element_mask = sample['map_elements']['element_mask']  # [N]
        subtypes = sample['map_elements']['subtypes']  # [N]
        camera_intrinsics = sample['camera_intrinsics']  # [N_cam, 3, 3]
        camera_extrinsics = sample['camera_extrinsics']  # [N_cam, 4, 4]
        
        valid_idx = torch.where(element_mask)[0]
        
        # Plot up to 8 cameras in 2 rows
        for i in range(min(8, N_cam)):
            row = i // 4
            col = i % 4
            ax = fig.add_subplot(gs[row, col])
            
            img_np = images_denorm[i].permute(1, 2, 0).numpy()
            ax.imshow(img_np)
            H_img, W_img = img_np.shape[:2]
            
            # Project GT boundaries onto this camera
            K = camera_intrinsics[i].numpy()
            T_cam_to_ego = camera_extrinsics[i].numpy()
            
            num_projected = 0
            for idx in valid_idx:
                points_3d = boundary_points[idx].numpy()  # [40, 3]
                subtype = subtypes[idx].item()
                
                # Project to camera
                left = points_3d[:20]
                right = points_3d[20:]       # [20, 3]

                points_2d, valid_mask = self._project_to_camera(
                    left, K, T_cam_to_ego, W_img, H_img
                )
                is_projected = valid_mask.sum() > 2
                if valid_mask.sum() > 2:
                    color, _ = self.SUBTYPE_COLORS.get(subtype, ('#00FF00', 'unknown'))
                    ax.plot(points_2d[valid_mask, 0], points_2d[valid_mask, 1],
                           color=color, linewidth=2, alpha=0.8)

                points_2d, valid_mask = self._project_to_camera(
                    right, K, T_cam_to_ego, W_img, H_img
                )
                is_projected = is_projected and valid_mask.sum() > 2
                if valid_mask.sum() > 2:
                    color, _ = self.SUBTYPE_COLORS.get(subtype, ('#00FF00', 'unknown'))
                    ax.plot(points_2d[valid_mask, 0], points_2d[valid_mask, 1],
                           color=color, linewidth=2, alpha=0.8)
                
                if is_projected:
                    num_projected += 1
            
            # Add camera label
            bbox_props = dict(boxstyle='round,pad=0.5', facecolor='yellow', 
                             edgecolor='black', alpha=0.8, linewidth=2)
            ax.text(0.05, 0.95, f'Camera {i}\n{num_projected} lanes', transform=ax.transAxes,
                   fontsize=10, fontweight='bold', verticalalignment='top',
                   bbox=bbox_props)
            
            # Add augmentation indicators if in training mode
            if self.training_mode:
                aug_text = "🎲 Augmented"
                ax.text(0.95, 0.95, aug_text, transform=ax.transAxes,
                       fontsize=10, verticalalignment='top', horizontalalignment='right',
                       bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7),
                       color='darkgreen', fontweight='bold')
            
            ax.axis('off')
    
    def _project_to_camera(self, points_3d, K, T_cam_to_ego, img_w, img_h):
        """Project 3D points in ego frame to camera image"""
        # Transform to camera frame
        T_ego_to_cam = np.linalg.inv(T_cam_to_ego)
        N = points_3d.shape[0]
        points_homo = np.ones((N, 4))
        points_homo[:, :3] = points_3d
        points_cam = (T_ego_to_cam @ points_homo.T).T
        
        # Check depth
        valid_depth = points_cam[:, 2] > 0.1
        
        # Project
        points_2d_homo = (K @ points_cam[:, :3].T).T
        points_2d = points_2d_homo[:, :2] / (points_2d_homo[:, 2:3] + 1e-8)
        
        # Check bounds
        valid_x = (points_2d[:, 0] >= 0) & (points_2d[:, 0] < img_w)
        valid_y = (points_2d[:, 1] >= 0) & (points_2d[:, 1] < img_h)
        valid_mask = valid_depth & valid_x & valid_y
        
        return points_2d, valid_mask
    
    def _plot_bev_map(self, ax: plt.Axes, sample: Dict):
        """Plot BEV map with processed map elements"""
        map_elements = sample['map_elements']
        
        boundary_points = map_elements['boundary_points']  # [N_max, 40, 3]
        element_mask = map_elements['element_mask']  # [N_max]
        subtypes = map_elements['subtypes']  # [N_max]
        turn_directions = map_elements['turn_directions']  # [N_max]
        
        # Get valid elements
        valid_idx = torch.where(element_mask)[0]
        num_valid = len(valid_idx)
        
        # Set up axes
        bev_range = self.dataset.bev_range
        ax.set_xlim(bev_range[0], bev_range[1])
        ax.set_ylim(bev_range[0], bev_range[1])
        ax.set_xlabel('X (m) - Forward', fontsize=14, fontweight='bold')
        ax.set_ylabel('Y (m) - Left', fontsize=14, fontweight='bold')
        ax.set_title('BEV Map (Model-Ready Format)', fontsize=16, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        ax.set_aspect('equal')
        ax.set_facecolor('#F0F8FF')
        
        # Plot valid elements
        plotted_subtypes = set()
        
        for idx in valid_idx:
            points = boundary_points[idx].numpy()  # [40, 3]
            subtype = subtypes[idx].item()
            turn_dir = turn_directions[idx].item()
            
            left = points[:20, :2]  # Take only XY for BEV plot
            right = points[20:, :2]
            
            # Get color
            color, label = self.SUBTYPE_COLORS.get(subtype, ('#808080', 'unknown'))
            
            # Create polygon
            polygon_points = np.concatenate([left, right[::-1]])
            polygon = Polygon(
                polygon_points,
                facecolor=color,
                alpha=0.4,
                edgecolor=color,
                linewidth=2.5,
                label=label if subtype not in plotted_subtypes else ''
            )
            ax.add_patch(polygon)
            plotted_subtypes.add(subtype)
            
            # Draw boundaries
            ax.plot(left[:, 0], left[:, 1], color=color, linewidth=2.5, alpha=0.9)
            ax.plot(right[:, 0], right[:, 1], color=color, linewidth=2.5, alpha=0.9)
            
            # Draw turn direction
            center = (left[10] + right[10]) / 2
            if turn_dir == 1:  # Left
                ax.text(center[0], center[1], '←', fontsize=20, ha='center', va='center',
                       fontweight='bold', color='yellow',
                       bbox=dict(boxstyle='circle', facecolor='blue', alpha=0.6))
            elif turn_dir == 2:  # Right
                ax.text(center[0], center[1], '→', fontsize=20, ha='center', va='center',
                       fontweight='bold', color='yellow',
                       bbox=dict(boxstyle='circle', facecolor='blue', alpha=0.6))
        
        # Ego vehicle
        ego_box = Rectangle((-2, -1), 4, 2, facecolor='red', edgecolor='darkred',
                           linewidth=3, alpha=0.9, label='Ego Vehicle')
        ax.add_patch(ego_box)
        ax.arrow(0, 0, 5, 0, head_width=1.5, head_length=2, 
                fc='red', ec='darkred', linewidth=2.5)
        
        # Info box
        info_text = (
            f"Valid Elements: {num_valid}\n"
            f"Max Elements: {self.dataset.max_map_elements}\n"
            f"Boundary Points: 40 (20L + 20R) with Z"
        )
        bbox_props = dict(boxstyle='round,pad=0.8', facecolor='lightcyan', 
                         edgecolor='blue', alpha=0.9, linewidth=2)
        ax.text(0.02, 0.98, info_text, transform=ax.transAxes,
               fontsize=11, verticalalignment='top', bbox=bbox_props,
               family='monospace', fontweight='bold')
        
        # Legend
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            legend = ax.legend(handles, labels, loc='upper right', fontsize=10,
                             framealpha=0.95, fancybox=True, shadow=True)
    
    def _plot_tensor_info(self, ax: plt.Axes, sample: Dict):
        """Display tensor shape information"""
        ax.axis('off')
        
        info = []
        info.append("TENSOR SHAPES")
        info.append("=" * 40)
        info.append(f"images: {tuple(sample['images'].shape)}")
        info.append(f"  → [N_cam, 3, H, W]")
        info.append("")
        info.append(f"camera_intrinsics: {tuple(sample['camera_intrinsics'].shape)}")
        info.append(f"  → [N_cam, 3, 3]")
        info.append("")
        info.append(f"camera_extrinsics: {tuple(sample['camera_extrinsics'].shape)}")
        info.append(f"  → [N_cam, 4, 4]")
        info.append("")
        info.append("MAP ELEMENTS:")
        for key, value in sample['map_elements'].items():
            info.append(f"  {key}: {tuple(value.shape)}")
        info.append("")
        info.append(f"DATA TYPES:")
        info.append(f"  images: {sample['images'].dtype}")
        info.append(f"  boundaries: {sample['map_elements']['boundary_points'].dtype}")
        
        text = '\n'.join(info)
        
        bbox_props = dict(boxstyle='round,pad=1', facecolor='lightyellow', 
                         edgecolor='black', alpha=0.9, linewidth=2)
        ax.text(0.5, 0.5, text, transform=ax.transAxes,
               fontsize=10, verticalalignment='center', horizontalalignment='center',
               bbox=bbox_props, family='monospace')
        
        ax.set_title('Tensor Information', fontsize=14, fontweight='bold', pad=10)
    
    def _plot_map_statistics(self, ax: plt.Axes, sample: Dict):
        """Display map element statistics"""
        ax.axis('off')
        
        map_elements = sample['map_elements']
        element_mask = map_elements['element_mask']
        subtypes = map_elements['subtypes'][element_mask]
        turn_dirs = map_elements['turn_directions'][element_mask]
        speed_limits = map_elements['speed_limits'][element_mask]
        
        info = []
        info.append("MAP STATISTICS")
        info.append("=" * 40)
        info.append(f"Valid Elements: {element_mask.sum().item()}")
        info.append(f"Padded Elements: {(~element_mask).sum().item()}")
        info.append("")
        
        # Subtype breakdown
        info.append("Subtypes:")
        for st in subtypes.unique():
            count = (subtypes == st).sum().item()
            _, label = self.SUBTYPE_COLORS.get(st.item(), ('#808080', f'type_{st}'))
            info.append(f"  {label}: {count}")
        
        info.append("")
        
        # Turn directions
        turn_labels = ['Straight', 'Left', 'Right']
        info.append("Turn Directions:")
        for i, label in enumerate(turn_labels):
            count = (turn_dirs == i).sum().item()
            info.append(f"  {label}: {count}")
        
        info.append("")
        
        # Speed limits
        if len(speed_limits) > 0:
            info.append("Speed Limits (normalized):")
            info.append(f"  Min: {speed_limits.min().item():.3f}")
            info.append(f"  Max: {speed_limits.max().item():.3f}")
            info.append(f"  Mean: {speed_limits.mean().item():.3f}")
        
        text = '\n'.join(info)
        
        bbox_props = dict(boxstyle='round,pad=1', facecolor='lightgreen', 
                         edgecolor='darkgreen', alpha=0.9, linewidth=2)
        ax.text(0.5, 0.5, text, transform=ax.transAxes,
               fontsize=10, verticalalignment='center', horizontalalignment='center',
               bbox=bbox_props, family='monospace')
        
        ax.set_title('Map Statistics', fontsize=14, fontweight='bold', pad=10)
    
    def _plot_camera_params(self, ax: plt.Axes, sample: Dict):
        """Visualize camera parameters"""
        ax.axis('off')
        
        intrinsics = sample['camera_intrinsics']  # [N_cam, 3, 3]
        extrinsics = sample['camera_extrinsics']  # [N_cam, 4, 4]
        N_cam = intrinsics.shape[0]
        
        info = []
        info.append(f"CAMERA PARAMETERS ({N_cam} cameras)")
        info.append("=" * 80)
        
        for i in range(min(3, N_cam)):  # Show first 3 cameras
            info.append(f"\nCamera {i}:")
            info.append(f"  Intrinsics (fx, fy, cx, cy):")
            K = intrinsics[i]
            info.append(f"    [{K[0,0]:.1f}, {K[1,1]:.1f}, {K[0,2]:.1f}, {K[1,2]:.1f}]")
            
            info.append(f"  Extrinsics (camera to ego):")
            T = extrinsics[i]
            info.append(f"    Translation: [{T[0,3]:.3f}, {T[1,3]:.3f}, {T[2,3]:.3f}]")
        
        if N_cam > 3:
            info.append(f"\n... and {N_cam - 3} more cameras")
        
        text = '\n'.join(info)
        
        bbox_props = dict(boxstyle='round,pad=1', facecolor='lightblue', 
                         edgecolor='darkblue', alpha=0.9, linewidth=2)
        ax.text(0.5, 0.5, text, transform=ax.transAxes,
               fontsize=9, verticalalignment='center', horizontalalignment='center',
               bbox=bbox_props, family='monospace')
        
        ax.set_title('Camera Parameters', fontsize=14, fontweight='bold', pad=10)
    
    def visualize_batch(
        self,
        batch_size: int = 4,
        save_path: Optional[str] = None,
        show: bool = True,
    ):
        """
        Visualize a training batch
        
        Args:
            batch_size: Batch size
            save_path: Path to save figure
            show: Whether to display figure
        """
        print(f"Creating batch with {batch_size} samples...")
        
        # Create dataloader
        loader = torch.utils.data.DataLoader(
            self.dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_fn,
        )
        
        # Get first batch
        batch = next(iter(loader))
        
        # Create figure
        fig = plt.figure(figsize=(24, 6 * batch_size))
        gs = GridSpec(batch_size, 4, figure=fig, hspace=0.4, wspace=0.3)
        
        fig.suptitle(
            f"Training Batch Visualization | Batch Size: {batch_size}",
            fontsize=18, fontweight='bold', color='darkblue'
        )
        
        # Visualize each sample in batch
        for b in range(batch_size):
            # Sample image
            ax_img = fig.add_subplot(gs[b, 0])
            images = batch['images'][b]  # [N_cam, 3, H, W]
            
            # Show first camera
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            img_denorm = images[0] * std + mean
            img_denorm = img_denorm.clamp(0, 1).permute(1, 2, 0).numpy()
            
            ax_img.imshow(img_denorm)
            ax_img.set_title(f'Sample {b} - Camera 0', fontsize=12, fontweight='bold')
            ax_img.axis('off')
            
            # BEV map
            ax_bev = fig.add_subplot(gs[b, 1:3])
            self._plot_bev_map_batch(ax_bev, batch, b)
            
            # Statistics
            ax_stats = fig.add_subplot(gs[b, 3])
            self._plot_batch_sample_stats(ax_stats, batch, b)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved batch visualization to {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def _plot_bev_map_batch(self, ax: plt.Axes, batch: Dict, batch_idx: int):
        """Plot BEV map for one sample in batch"""
        boundary_points = batch['map_elements']['boundary_points'][batch_idx]  # [N, 40, 3]
        element_mask = batch['map_elements']['element_mask'][batch_idx]  # [N]
        subtypes = batch['map_elements']['subtypes'][batch_idx]  # [N]
        
        valid_idx = torch.where(element_mask)[0]
        
        bev_range = self.dataset.bev_range
        ax.set_xlim(bev_range[0], bev_range[1])
        ax.set_ylim(bev_range[0], bev_range[1])
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.2)
        ax.set_title(f'BEV Map - {len(valid_idx)} elements', fontsize=11, fontweight='bold')
        
        for idx in valid_idx:
            points = boundary_points[idx].numpy()  # [40, 3]
            subtype = subtypes[idx].item()
            color, _ = self.SUBTYPE_COLORS.get(subtype, ('#808080', 'unknown'))
            
            left = points[:20, :2]  # Take only XY for BEV plot
            right = points[20:, :2]
            
            ax.plot(left[:, 0], left[:, 1], color=color, linewidth=2, alpha=0.7)
            ax.plot(right[:, 0], right[:, 1], color=color, linewidth=2, alpha=0.7)
        
        # Ego
        ax.plot(0, 0, 'r*', markersize=15)
        ax.arrow(0, 0, 3, 0, head_width=1, head_length=1, fc='red', ec='red', linewidth=2)
    
    def _plot_batch_sample_stats(self, ax: plt.Axes, batch: Dict, batch_idx: int):
        """Plot statistics for one sample in batch"""
        ax.axis('off')
        
        element_mask = batch['map_elements']['element_mask'][batch_idx]
        num_valid = element_mask.sum().item()
        
        images = batch['images'][batch_idx]
        N_cam = images.shape[0]
        
        info = f"""
Sample {batch_idx}

Cameras: {N_cam}
Valid Elements: {num_valid}

Image Shape:
  {tuple(images[0].shape)}

Frame ID:
  {batch['frame_ids'][batch_idx]}
        """
        
        bbox_props = dict(boxstyle='round,pad=1', facecolor='lightyellow', 
                         edgecolor='black', alpha=0.9, linewidth=2)
        ax.text(0.5, 0.5, info, transform=ax.transAxes,
               fontsize=11, verticalalignment='center', horizontalalignment='center',
               bbox=bbox_props, family='monospace')


def main():
    parser = argparse.ArgumentParser(
        description='Visualize indexed PyTorch dataset for BEVFormer training',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Visualize a sample with augmentation (training mode)
  python visualize_indexed_dataset.py --data_json data/extracted_data.json --sample 0 --training
  
  # Visualize without augmentation (validation mode)
  python visualize_indexed_dataset.py --data_json data/extracted_data.json --sample 0
  
  # Visualize a training batch
  python visualize_indexed_dataset.py --data_json data/extracted_data.json --batch --batch_size 4 --training
        """
    )
    
    parser.add_argument('--data_json', type=str, required=True,
                       help='Path to extracted_data.json')
    parser.add_argument('--sample', type=int, default=None,
                       help='Visualize specific sample index')
    parser.add_argument('--batch', action='store_true',
                       help='Visualize a training batch')
    parser.add_argument('--batch_size', type=int, default=4,
                       help='Batch size for batch visualization')
    parser.add_argument('--training', action='store_true',
                       help='Use training mode (with augmentation)')
    parser.add_argument('--image_size', type=int, nargs=2, default=[360, 640],
                       help='Image size (height width)')
    parser.add_argument('--output_dir', type=str, default='indexed_visualization_output',
                       help='Output directory for saved visualizations')
    
    args = parser.parse_args()
    
    # Create visualizer
    visualizer = IndexedDatasetVisualizer(
        data_json_path=args.data_json,
        image_size=tuple(args.image_size),
        training_mode=args.training,
    )
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Execute visualizations
    if args.sample is not None:
        print(f"\n{'='*60}")
        print(f"Visualizing Indexed Sample {args.sample}")
        print(f"{'='*60}\n")
        mode_str = "training" if args.training else "validation"
        save_path = output_dir / f'indexed_sample_{args.sample}_{mode_str}.png'
        visualizer.visualize_sample(args.sample, save_path=str(save_path))
    
    if args.batch:
        print(f"\n{'='*60}")
        print(f"Visualizing Training Batch")
        print(f"{'='*60}\n")
        save_path = output_dir / f'batch_visualization_bs{args.batch_size}.png'
        visualizer.visualize_batch(
            batch_size=args.batch_size,
            save_path=str(save_path)
        )
    
    # If no option, show first sample
    if args.sample is None and not args.batch:
        print(f"\n{'='*60}")
        print("No option selected. Showing first sample in validation mode...")
        print(f"{'='*60}\n")
        visualizer.visualize_sample(0)
        print("\nTip: Use --help to see all visualization options!")


if __name__ == '__main__':
    main()

