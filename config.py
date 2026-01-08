"""Configuration dataclass for BEVFormer Map Predictor"""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class ModelConfig:
    """Model architecture configuration"""
    # Image backbone
    backbone: str = 'resnet50'
    pretrained_backbone: bool = True
    
    # BEV grid
    bev_h: int = 200
    bev_w: int = 200
    bev_range: Tuple[float, float] = (-50.0, 50.0)
    
    # Feature dimension
    embed_dim: int = 256
    
    # Map decoder
    num_map_queries: int = 100
    decoder_num_layers: int = 6
    decoder_num_heads: int = 8
    decoder_dim_feedforward: int = 1024
    num_cameras: int = 11  # Number of cameras in multi-camera setup
    
    # Output
    num_boundary_points: int = 40
    num_subtype_classes: int = 16
    num_turn_classes: int = 3


@dataclass
class TrainingConfig:
    """Training configuration"""
    # Data
    train_data: str = ""
    val_data: str = ""
    
    # Training
    epochs: int = 100
    batch_size: int = 4
    lr: float = 2e-4
    lr_min: float = 1e-6
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    
    # Loss weights
    weight_geom: float = 5.0
    weight_subtype: float = 2.0
    weight_turn: float = 1.0
    weight_speed: float = 1.0
    
    # Data augmentation
    image_h: int = 360
    image_w: int = 640
    
    # System
    num_workers: int = 4
    output_dir: str = 'outputs'
    log_interval: int = 10
    save_interval: int = 10
    resume: str = None


@dataclass
class DataExtractionConfig:
    """Data extraction configuration"""
    bag_path: str = ""
    map_path: str = ""
    sensor_config_dir: str = ""
    camera_info_dir: str = ""
    output_dir: str = ""
    
    bev_range: float = 80.0
    lane_points: int = 20
    downsample: int = 2
    sync_tolerance: float = 0.05
