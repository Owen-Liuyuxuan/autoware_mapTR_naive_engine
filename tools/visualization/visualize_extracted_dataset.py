#!/usr/bin/env python3
"""


Beautiful visualization script for extracted multi-camera map datasets

This script provides an interactive visualization tool for exploring
extracted ROSBag data including multi-camera images, ego poses, and
map elements before they are fed into the learning system.

Usage:
    python visualize_extracted_dataset.py --data_json path/to/extracted_data.json
"""

import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon, FancyBboxPatch
from matplotlib.gridspec import GridSpec
import cv2
from pathlib import Path
from typing import Dict, List, Any, Optional
import os


class ExtractedDatasetVisualizer:
    """Interactive visualizer for extracted multi-camera map datasets"""
    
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
    
    def __init__(self, data_json_path: str):
        """
        Initialize visualizer
        
        Args:
            data_json_path: Path to extracted_data.json
        """
        self.data_json_path = data_json_path
        self.base_dir = os.path.dirname(data_json_path)
        
        # Load data
        print("Loading extracted dataset...")
        with open(data_json_path, 'r') as f:
            self.data = json.load(f)
        
        self.metadata = self.data['metadata']
        self.frames = self.data['frames']
        
        print(f"✓ Loaded {len(self.frames)} frames")
        print(f"✓ Number of cameras: {self.metadata['num_cameras']}")
        print(f"✓ Camera names: {', '.join(self.metadata['camera_names'])}")
        print(f"✓ BEV range: {self.metadata['bev_range']}")
    
    def visualize_frame(
        self,
        frame_idx: int,
        save_path: Optional[str] = None,
        show: bool = True,
    ):
        """
        Create comprehensive visualization of a single frame
        
        Args:
            frame_idx: Index of frame to visualize
            save_path: Path to save figure (if None, displays interactively)
            show: Whether to display the figure
        """
        if frame_idx >= len(self.frames):
            print(f"Error: Frame {frame_idx} out of range (max: {len(self.frames)-1})")
            return
        
        frame = self.frames[frame_idx]
        
        # Create figure with custom layout
        fig = plt.figure(figsize=(24, 14))
        gs = GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)
        
        # Title
        fig.suptitle(
            f"Frame {frame['frame_id']} | Timestamp: {frame['timestamp']:.3f}s | "
            f"Ego Position: ({frame['ego_pose']['position'][0]:.1f}, {frame['ego_pose']['position'][1]:.1f})m",
            fontsize=16, fontweight='bold'
        )
        
        # 1. Camera images (top row - 3 cameras)
        camera_names = self.metadata['camera_names']
        for i in range(min(3, len(camera_names))):
            ax = fig.add_subplot(gs[0, i])
            self._plot_camera_image(ax, frame, camera_names[i])
        
        # 2. Camera images (middle row - next 3 cameras)
        for i in range(3, min(6, len(camera_names))):
            ax = fig.add_subplot(gs[1, i-3])
            self._plot_camera_image(ax, frame, camera_names[i])
        
        # 3. BEV map view (bottom right - large)
        ax_bev = fig.add_subplot(gs[2, :])
        self._plot_bev_map(ax_bev, frame)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved visualization to {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def _plot_camera_image(self, ax: plt.Axes, frame: Dict, camera_name: str):
        """Plot a single camera image with projected lanelets"""
        image_filename = frame['camera_images'].get(camera_name)
        if not image_filename:
            ax.text(0.5, 0.5, f'{camera_name}\n(not available)', 
                   ha='center', va='center', fontsize=12)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')
            return
        
        image_path = os.path.join(self.base_dir, 'images', image_filename)
        
        if not os.path.exists(image_path):
            ax.text(0.5, 0.5, f'{camera_name}\n(file not found)', 
                   ha='center', va='center', fontsize=12)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.axis('off')
            return
        
        # Load and display image
        img = cv2.imread(image_path)
        if img is None:
            ax.axis('off')
            return
            
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ax.imshow(img_rgb)
        img_h, img_w = img.shape[:2]
        
        # Project lanelets onto this camera
        cam_config = self.metadata['camera_configs'][camera_name]
        K = np.array(cam_config['intrinsics']['K'])
        T_cam_to_ego = np.array(cam_config['extrinsics']['camera_to_base_link'])
        ego_pose = np.array(frame['ego_pose']['transform'])
        ego_pose_inv = np.linalg.inv(ego_pose)
        
        num_projected = 0
        for elem in frame.get('map_elements', []):
            # Get boundaries in map frame
            left_map = np.array(elem['left_boundary'])  # [N, 3]
            right_map = np.array(elem['right_boundary'])  # [N, 3]
            
            # Transform to ego frame
            left_ego = self._transform_points_3d(left_map, ego_pose_inv)
            right_ego = self._transform_points_3d(right_map, ego_pose_inv)
            
            # Project to camera
            left_2d, left_valid = self._project_to_camera(left_ego, K, T_cam_to_ego, img_w, img_h)
            right_2d, right_valid = self._project_to_camera(right_ego, K, T_cam_to_ego, img_w, img_h)
            
            # Draw if any points visible
            if left_valid.sum() > 2:
                color, _ = self.SUBTYPE_COLORS.get(elem['subtype'], ('#00FF00', 'unknown'))
                ax.plot(left_2d[left_valid, 0], left_2d[left_valid, 1], 
                       color=color, linewidth=2, alpha=0.8)
                num_projected += 1
            if right_valid.sum() > 2:
                color, _ = self.SUBTYPE_COLORS.get(elem['subtype'], ('#00FF00', 'unknown'))
                ax.plot(right_2d[right_valid, 0], right_2d[right_valid, 1], 
                       color=color, linewidth=2, alpha=0.8)
        
        # Add camera name with fancy box
        bbox_props = dict(boxstyle='round,pad=0.5', facecolor='white', 
                         edgecolor='blue', alpha=0.8, linewidth=2)
        ax.text(10, 30, f'{camera_name}\n{num_projected} lanes', fontsize=10, fontweight='bold',
               color='blue', bbox=bbox_props)
        ax.axis('off')
    
    def _transform_points_3d(self, points: np.ndarray, transform: np.ndarray) -> np.ndarray:
        """Transform 3D points using 4x4 transformation matrix"""
        N = points.shape[0]
        points_homo = np.ones((N, 4))
        points_homo[:, :3] = points
        points_transformed = (transform @ points_homo.T).T
        return points_transformed[:, :3]
    
    def _project_to_camera(self, points_3d: np.ndarray, K: np.ndarray, 
                          T_cam_to_ego: np.ndarray, img_w: int, img_h: int):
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
    
    def _plot_bev_map(self, ax: plt.Axes, frame: Dict):
        """Plot BEV map with map elements"""
        bev_range = self.metadata['bev_range']
        bev_min = bev_range['x'][0]
        bev_max = bev_range['x'][1]
        
        # Set up axes
        ax.set_xlim(bev_min, bev_max)
        ax.set_ylim(bev_min, bev_max)
        ax.set_xlabel('X (m) - Forward', fontsize=14, fontweight='bold')
        ax.set_ylabel('Y (m) - Left', fontsize=14, fontweight='bold')
        ax.set_title('Bird\'s-Eye-View Map', fontsize=16, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        ax.set_aspect('equal')
        ax.set_facecolor('#F5F5F5')
        
        # Plot map elements
        map_elements = frame.get('map_elements', [])
        
        # Group by subtype for legend
        plotted_subtypes = set()
        
        for elem in map_elements:
            left_boundary = np.array(elem['left_boundary'])[:, :2]  # [N, 2] (x, y)
            right_boundary = np.array(elem['right_boundary'])[:, :2]
            
            # Get color for this subtype
            subtype = elem['subtype']
            color, label = self.SUBTYPE_COLORS.get(subtype, ('#808080', 'unknown'))
            
            # Transform to ego frame
            ego_pose = np.array(frame['ego_pose']['transform'])
            ego_pose_inv = np.linalg.inv(ego_pose)
            
            left_ego = self._transform_points_2d(left_boundary, ego_pose_inv)
            right_ego = self._transform_points_2d(right_boundary, ego_pose_inv)
            
            # Create polygon
            polygon_points = np.concatenate([left_ego, right_ego[::-1]])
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
            ax.plot(left_ego[:, 0], left_ego[:, 1], color=color, 
                   linewidth=2.5, alpha=0.8)
            ax.plot(right_ego[:, 0], right_ego[:, 1], color=color, 
                   linewidth=2.5, alpha=0.8)
            
            # Add turn direction arrow at center
            center = (left_ego[len(left_ego)//2] + right_ego[len(right_ego)//2]) / 2
            turn_dir = elem['turn_direction']
            if turn_dir == 1:  # Left
                ax.arrow(center[0], center[1], -2, 2, head_width=1.5, 
                        head_length=1.5, fc='yellow', ec='black', linewidth=1.5)
            elif turn_dir == 2:  # Right
                ax.arrow(center[0], center[1], 2, 2, head_width=1.5, 
                        head_length=1.5, fc='yellow', ec='black', linewidth=1.5)
        
        # Plot ego vehicle
        ego_vehicle = mpatches.FancyBboxPatch(
            (-2, -1), 4, 2,
            boxstyle="round,pad=0.1",
            facecolor='red',
            edgecolor='darkred',
            linewidth=3,
            alpha=0.9,
            label='Ego Vehicle'
        )
        ax.add_patch(ego_vehicle)
        
        # Add heading indicator
        ax.arrow(0, 0, 5, 0, head_width=1.5, head_length=2, 
                fc='red', ec='darkred', linewidth=2.5, alpha=0.9)
        
        # Add compass
        compass_x, compass_y = bev_max - 10, bev_max - 10
        ax.annotate('N', xy=(compass_x, compass_y + 5), fontsize=14, 
                   fontweight='bold', ha='center', color='blue')
        ax.arrow(compass_x, compass_y, 0, 3, head_width=1, head_length=1,
                fc='blue', ec='blue', linewidth=2)
        
        # Legend with custom styling
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            legend = ax.legend(
                handles, labels,
                loc='upper right',
                fontsize=11,
                framealpha=0.95,
                edgecolor='black',
                fancybox=True,
                shadow=True
            )
            legend.get_frame().set_facecolor('white')
        
        # Add info box
        info_text = (
            f"Map Elements: {len(map_elements)}\n"
            f"Heading: {np.degrees(frame['ego_pose']['heading']):.1f}°"
        )
        bbox_props = dict(boxstyle='round,pad=0.8', facecolor='lightyellow', 
                         edgecolor='black', alpha=0.9, linewidth=2)
        ax.text(0.02, 0.98, info_text, transform=ax.transAxes,
               fontsize=11, verticalalignment='top', bbox=bbox_props,
               family='monospace')
    
    def _transform_points_2d(self, points: np.ndarray, transform: np.ndarray) -> np.ndarray:
        """Transform 2D points using 4x4 transformation matrix"""
        N = points.shape[0]
        points_homo = np.ones((N, 4))
        points_homo[:, 0] = points[:, 0]
        points_homo[:, 1] = points[:, 1]
        
        points_transformed = (transform @ points_homo.T).T
        return points_transformed[:, :2]
    
    def create_overview(self, num_frames: int = 9, save_path: Optional[str] = None):
        """
        Create overview visualization showing multiple frames
        
        Args:
            num_frames: Number of frames to show
            save_path: Path to save figure
        """
        num_frames = min(num_frames, len(self.frames))
        rows = int(np.sqrt(num_frames))
        cols = int(np.ceil(num_frames / rows))
        
        fig, axes = plt.subplots(rows, cols, figsize=(6*cols, 6*rows))
        axes = axes.flatten() if num_frames > 1 else [axes]
        
        fig.suptitle(
            f"Dataset Overview: {len(self.frames)} Total Frames",
            fontsize=20, fontweight='bold'
        )
        
        # Select frames evenly spaced
        indices = np.linspace(0, len(self.frames)-1, num_frames, dtype=int)
        
        for idx, frame_idx in enumerate(indices):
            if idx >= len(axes):
                break
            
            ax = axes[idx]
            frame = self.frames[frame_idx]
            
            # Plot BEV for each frame
            self._plot_bev_map_simple(ax, frame)
            ax.set_title(f"Frame {frame['frame_id']}", fontsize=12, fontweight='bold')
        
        # Hide unused subplots
        for idx in range(num_frames, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved overview to {save_path}")
        else:
            plt.show()
    
    def _plot_bev_map_simple(self, ax: plt.Axes, frame: Dict):
        """Simplified BEV plot for overview"""
        bev_range = self.metadata['bev_range']
        bev_min = bev_range['x'][0]
        bev_max = bev_range['x'][1]
        
        ax.set_xlim(bev_min, bev_max)
        ax.set_ylim(bev_min, bev_max)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.2)
        
        # Plot map elements
        ego_pose = np.array(frame['ego_pose']['transform'])
        ego_pose_inv = np.linalg.inv(ego_pose)
        
        for elem in frame.get('map_elements', []):
            left_boundary = np.array(elem['left_boundary'])[:, :2]
            right_boundary = np.array(elem['right_boundary'])[:, :2]
            
            left_ego = self._transform_points_2d(left_boundary, ego_pose_inv)
            right_ego = self._transform_points_2d(right_boundary, ego_pose_inv)
            
            color, _ = self.SUBTYPE_COLORS.get(elem['subtype'], ('#808080', 'unknown'))
            
            ax.plot(left_ego[:, 0], left_ego[:, 1], color=color, linewidth=1.5, alpha=0.7)
            ax.plot(right_ego[:, 0], right_ego[:, 1], color=color, linewidth=1.5, alpha=0.7)
        
        # Ego vehicle
        ax.plot(0, 0, 'r*', markersize=15)
        ax.arrow(0, 0, 3, 0, head_width=1, head_length=1, fc='red', ec='red', linewidth=2)
    
    def create_statistics_report(self, save_path: Optional[str] = None):
        """
        Create statistical analysis and visualization of the dataset
        
        Args:
            save_path: Path to save figure
        """
        # Collect statistics
        num_elements_per_frame = []
        subtypes = []
        turn_directions = []
        speed_limits = []
        
        for frame in self.frames:
            elements = frame.get('map_elements', [])
            num_elements_per_frame.append(len(elements))
            
            for elem in elements:
                subtypes.append(elem['subtype'])
                turn_directions.append(elem['turn_direction'])
                speed_limits.append(elem['speed_limit'])
        
        # Create figure
        fig = plt.figure(figsize=(20, 12))
        gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
        
        fig.suptitle('Dataset Statistics and Analysis', fontsize=18, fontweight='bold')
        
        # 1. Number of elements per frame
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.hist(num_elements_per_frame, bins=30, color='skyblue', edgecolor='black', alpha=0.7)
        ax1.set_xlabel('Number of Map Elements', fontsize=12)
        ax1.set_ylabel('Frequency', fontsize=12)
        ax1.set_title('Map Elements per Frame', fontsize=14, fontweight='bold')
        ax1.axvline(np.mean(num_elements_per_frame), color='red', linestyle='--', 
                   linewidth=2, label=f'Mean: {np.mean(num_elements_per_frame):.1f}')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Subtype distribution
        ax2 = fig.add_subplot(gs[0, 1])
        subtype_counts = {}
        for st in subtypes:
            _, label = self.SUBTYPE_COLORS.get(st, ('#808080', f'type_{st}'))
            subtype_counts[label] = subtype_counts.get(label, 0) + 1
        
        labels = list(subtype_counts.keys())
        values = list(subtype_counts.values())
        colors = [self.SUBTYPE_COLORS.get(st, ('#808080', ''))[0] 
                 for st in range(len(labels))]
        
        ax2.barh(labels, values, color=colors[:len(labels)], edgecolor='black', alpha=0.8)
        ax2.set_xlabel('Count', fontsize=12)
        ax2.set_title('Lanelet Subtype Distribution', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='x')
        
        # 3. Turn direction distribution
        ax3 = fig.add_subplot(gs[0, 2])
        turn_labels = ['Straight', 'Left', 'Right']
        turn_counts = [turn_directions.count(i) for i in range(3)]
        colors_turn = ['green', 'blue', 'orange']
        
        wedges, texts, autotexts = ax3.pie(
            turn_counts, labels=turn_labels, colors=colors_turn,
            autopct='%1.1f%%', startangle=90, textprops={'fontsize': 11}
        )
        ax3.set_title('Turn Direction Distribution', fontsize=14, fontweight='bold')
        
        # 4. Speed limit distribution
        ax4 = fig.add_subplot(gs[1, 0])
        ax4.hist(speed_limits, bins=20, color='coral', edgecolor='black', alpha=0.7)
        ax4.set_xlabel('Speed Limit (km/h)', fontsize=12)
        ax4.set_ylabel('Frequency', fontsize=12)
        ax4.set_title('Speed Limit Distribution', fontsize=14, fontweight='bold')
        ax4.axvline(np.mean(speed_limits), color='red', linestyle='--', 
                   linewidth=2, label=f'Mean: {np.mean(speed_limits):.1f} km/h')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # 5. Dataset summary text
        ax5 = fig.add_subplot(gs[1, 1:])
        ax5.axis('off')
        
        summary_text = f"""
        DATASET SUMMARY
        {'='*60}
        
        Total Frames:              {len(self.frames)}
        Total Map Elements:        {len(subtypes)}
        Avg Elements per Frame:    {np.mean(num_elements_per_frame):.2f}
        
        Cameras:                   {self.metadata['num_cameras']} ({', '.join(self.metadata['camera_names'])})
        BEV Range:                 {self.metadata['bev_range']['x'][0]:.1f} to {self.metadata['bev_range']['x'][1]:.1f} meters
        
        Speed Limits:
          Min:                     {np.min(speed_limits):.1f} km/h
          Max:                     {np.max(speed_limits):.1f} km/h
          Mean:                    {np.mean(speed_limits):.1f} km/h
          
        Turn Directions:
          Straight:                {turn_counts[0]} ({100*turn_counts[0]/sum(turn_counts):.1f}%)
          Left:                    {turn_counts[1]} ({100*turn_counts[1]/sum(turn_counts):.1f}%)
          Right:                   {turn_counts[2]} ({100*turn_counts[2]/sum(turn_counts):.1f}%)
        """
        
        bbox_props = dict(boxstyle='round,pad=1', facecolor='lightyellow', 
                         edgecolor='black', linewidth=2)
        ax5.text(0.1, 0.5, summary_text, transform=ax5.transAxes,
                fontsize=13, verticalalignment='center', bbox=bbox_props,
                family='monospace')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved statistics to {save_path}")
        else:
            plt.show()
    
    def create_animation_frames(self, output_dir: str, max_frames: int = 100):
        """
        Create individual frames for animation
        
        Args:
            output_dir: Directory to save frames
            max_frames: Maximum number of frames to export
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        num_frames = min(max_frames, len(self.frames))
        print(f"Creating {num_frames} animation frames...")
        
        for i in range(num_frames):
            save_path = output_path / f"frame_{i:04d}.png"
            self.visualize_frame(i, save_path=str(save_path), show=False)
            
            if (i + 1) % 10 == 0:
                print(f"  Progress: {i+1}/{num_frames}")
        
        print(f"✓ Created {num_frames} frames in {output_dir}")
        print(f"  Create video with: ffmpeg -framerate 10 -i {output_dir}/frame_%04d.png output.mp4")


def main():
    parser = argparse.ArgumentParser(
        description='Visualize extracted multi-camera map dataset',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Visualize a specific frame
  python visualize_extracted_dataset.py --data_json data/extracted_data.json --frame 0
  
  # Create overview of dataset
  python visualize_extracted_dataset.py --data_json data/extracted_data.json --overview
  
  # Show statistics
  python visualize_extracted_dataset.py --data_json data/extracted_data.json --stats
  
  # Export animation frames
  python visualize_extracted_dataset.py --data_json data/extracted_data.json --animation --output_dir frames/
        """
    )
    
    parser.add_argument('--data_json', type=str, required=True,
                       help='Path to extracted_data.json')
    parser.add_argument('--frame', type=int, default=None,
                       help='Visualize specific frame index')
    parser.add_argument('--overview', action='store_true',
                       help='Create dataset overview')
    parser.add_argument('--stats', action='store_true',
                       help='Show dataset statistics')
    parser.add_argument('--animation', action='store_true',
                       help='Export frames for animation')
    parser.add_argument('--output_dir', type=str, default='visualization_output',
                       help='Output directory for saved visualizations')
    parser.add_argument('--max_frames', type=int, default=100,
                       help='Maximum frames for animation export')
    
    args = parser.parse_args()
    
    # Create visualizer
    visualizer = ExtractedDatasetVisualizer(args.data_json)
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Execute requested visualizations
    if args.frame is not None:
        print(f"\n{'='*60}")
        print(f"Visualizing Frame {args.frame}")
        print(f"{'='*60}\n")
        save_path = output_dir / f'frame_{args.frame:04d}_detailed.png'
        visualizer.visualize_frame(args.frame, save_path=str(save_path))
    
    if args.overview:
        print(f"\n{'='*60}")
        print("Creating Dataset Overview")
        print(f"{'='*60}\n")
        save_path = output_dir / 'dataset_overview.png'
        visualizer.create_overview(save_path=str(save_path))
    
    if args.stats:
        print(f"\n{'='*60}")
        print("Generating Statistics Report")
        print(f"{'='*60}\n")
        save_path = output_dir / 'dataset_statistics.png'
        visualizer.create_statistics_report(save_path=str(save_path))
    
    if args.animation:
        print(f"\n{'='*60}")
        print("Exporting Animation Frames")
        print(f"{'='*60}\n")
        anim_dir = output_dir / 'animation_frames'
        visualizer.create_animation_frames(str(anim_dir), max_frames=args.max_frames)
    
    # If no specific option, show first frame
    if not any([args.frame is not None, args.overview, args.stats, args.animation]):
        print(f"\n{'='*60}")
        print("No specific option selected. Showing first frame...")
        print(f"{'='*60}\n")
        visualizer.visualize_frame(0)
        print("\nTip: Use --help to see all visualization options!")


if __name__ == '__main__':
    main()

