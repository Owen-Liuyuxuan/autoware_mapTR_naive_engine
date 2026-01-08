"""Visualization utilities for BEV map rendering"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon
import numpy as np
import torch
from typing import Dict, Optional, List


def visualize_bev_prediction(
    predictions: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor],
    batch_idx: int = 0,
    save_path: Optional[str] = None,
    bev_range: float = 50.0,
    show_semantic: bool = True,
):
    """
    Visualize BEV map predictions vs ground truth
    
    Args:
        predictions: Dict with predicted boundaries, subtypes, etc.
        targets: Dict with target boundaries, subtypes, etc.
        batch_idx: Which sample in batch to visualize
        save_path: Path to save figure (if None, displays instead)
        bev_range: BEV range in meters
        show_semantic: Whether to color-code by subtype
    """
    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    
    # Extract data for this batch
    pred_boundaries = predictions['boundary_points'][batch_idx].cpu().numpy()  # [N, 40, 2]
    pred_subtypes = predictions['subtypes_logits'][batch_idx].argmax(dim=-1).cpu().numpy()  # [N]
    
    tgt_boundaries = targets['boundary_points'][batch_idx].cpu().numpy()  # [M, 40, 2]
    tgt_mask = targets['element_mask'][batch_idx].cpu().numpy()  # [M]
    tgt_subtypes = targets['subtypes'][batch_idx].cpu().numpy()  # [M]
    
    # Filter valid targets
    tgt_boundaries = tgt_boundaries[tgt_mask]
    tgt_subtypes = tgt_subtypes[tgt_mask]
    
    # Define colors for subtypes
    subtype_colors = {
        0: 'gray',  # road
        1: 'lightgray',  # private
        2: 'blue',  # highway
        3: 'green',  # play_street
        4: 'orange',  # emergency_lane
        5: 'yellow',  # bus_lane
        6: 'cyan',  # bicycle_lane
    }
    
    # Plot ground truth
    ax = axes[0]
    ax.set_title('Ground Truth', fontsize=16)
    ax.set_xlim(-bev_range, bev_range)
    ax.set_ylim(-bev_range, bev_range)
    ax.set_xlabel('X (m)', fontsize=12)
    ax.set_ylabel('Y (m)', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    for i, boundary in enumerate(tgt_boundaries):
        left = boundary[:20]  # First 20 points are left boundary
        right = boundary[20:]  # Last 20 points are right boundary
        
        color = subtype_colors.get(tgt_subtypes[i], 'gray') if show_semantic else 'green'
        
        ax.plot(left[:, 0], left[:, 1], 'g-', linewidth=2, alpha=0.7)
        ax.plot(right[:, 0], right[:, 1], 'g-', linewidth=2, alpha=0.7)
        
        # Fill between boundaries
        polygon_points = np.concatenate([left, right[::-1]])
        polygon = Polygon(polygon_points, facecolor=color, alpha=0.3, edgecolor='green', linewidth=2)
        ax.add_patch(polygon)
    
    # Plot ego vehicle
    ax.plot(0, 0, 'r*', markersize=20, label='Ego Vehicle')
    ax.legend()
    
    # Plot predictions
    ax = axes[1]
    ax.set_title('Predictions', fontsize=16)
    ax.set_xlim(-bev_range, bev_range)
    ax.set_ylim(-bev_range, bev_range)
    ax.set_xlabel('X (m)', fontsize=12)
    ax.set_ylabel('Y (m)', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    for i, boundary in enumerate(pred_boundaries):
        left = boundary[:20]
        right = boundary[20:]
        
        color = subtype_colors.get(pred_subtypes[i], 'gray') if show_semantic else 'red'
        
        ax.plot(left[:, 0], left[:, 1], 'r-', linewidth=2, alpha=0.7)
        ax.plot(right[:, 0], right[:, 1], 'r-', linewidth=2, alpha=0.7)
        
        # Fill between boundaries
        polygon_points = np.concatenate([left, right[::-1]])
        polygon = Polygon(polygon_points, facecolor=color, alpha=0.3, edgecolor='red', linewidth=2)
        ax.add_patch(polygon)
    
    # Plot ego vehicle
    ax.plot(0, 0, 'r*', markersize=20, label='Ego Vehicle')
    ax.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def visualize_camera_views(
    images: torch.Tensor,
    camera_names: List[str],
    save_path: Optional[str] = None,
):
    """
    Visualize multi-camera surround view
    
    Args:
        images: [N_cam, 3, H, W] camera images (normalized)
        camera_names: List of camera names
        save_path: Path to save figure
    """
    N_cam = images.shape[0]
    
    # Denormalize images
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    images_denorm = images * std + mean
    images_denorm = images_denorm.clamp(0, 1)
    
    # Convert to numpy
    images_np = images_denorm.permute(0, 2, 3, 1).cpu().numpy()
    
    # Create grid
    cols = 3
    rows = (N_cam + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    axes = axes.flatten() if N_cam > 1 else [axes]
    
    for i in range(N_cam):
        ax = axes[i]
        ax.imshow(images_np[i])
        ax.set_title(camera_names[i] if i < len(camera_names) else f'Camera {i}')
        ax.axis('off')
    
    # Hide unused subplots
    for i in range(N_cam, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def create_bev_overlay(
    predictions: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor],
    batch_idx: int = 0,
    save_path: Optional[str] = None,
    bev_range: float = 50.0,
):
    """
    Create overlay of predictions and ground truth in same plot
    
    Args:
        predictions: Dict with predictions
        targets: Dict with targets
        batch_idx: Batch index
        save_path: Path to save
        bev_range: BEV range
    """
    fig, ax = plt.subplots(figsize=(12, 12))
    
    # Extract data
    pred_boundaries = predictions['boundary_points'][batch_idx].cpu().numpy()
    tgt_boundaries = targets['boundary_points'][batch_idx].cpu().numpy()
    tgt_mask = targets['element_mask'][batch_idx].cpu().numpy()
    
    # Filter valid targets
    tgt_boundaries = tgt_boundaries[tgt_mask]
    
    # Set up plot
    ax.set_xlim(-bev_range, bev_range)
    ax.set_ylim(-bev_range, bev_range)
    ax.set_xlabel('X (m)', fontsize=14)
    ax.set_ylabel('Y (m)', fontsize=14)
    ax.set_title('Map Predictions (Red) vs Ground Truth (Green)', fontsize=16)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    # Plot ground truth (green)
    for boundary in tgt_boundaries:
        left = boundary[:20]
        right = boundary[20:]
        ax.plot(left[:, 0], left[:, 1], 'g-', linewidth=3, alpha=0.6)
        ax.plot(right[:, 0], right[:, 1], 'g-', linewidth=3, alpha=0.6)
    
    # Plot predictions (red)
    for boundary in pred_boundaries:
        left = boundary[:20]
        right = boundary[20:]
        ax.plot(left[:, 0], left[:, 1], 'r-', linewidth=2, alpha=0.8)
        ax.plot(right[:, 0], right[:, 1], 'r-', linewidth=2, alpha=0.8)
    
    # Plot ego vehicle
    ax.plot(0, 0, 'b*', markersize=25, label='Ego Vehicle')
    
    # Add legend
    green_patch = mpatches.Patch(color='green', label='Ground Truth')
    red_patch = mpatches.Patch(color='red', label='Predictions')
    ax.legend(handles=[green_patch, red_patch], fontsize=12)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()

