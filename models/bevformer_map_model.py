"""Complete BEVFormer Map Predictor model"""

import torch
import torch.nn as nn
from typing import Dict, Tuple, Optional

from .image_backbone import MultiCameraBackbone
from .direct_cross_attention_decoder import DirectCrossAttentionDecoder


class BEVFormerMapPredictor(nn.Module):
    """
    BEVFormer-based map element prediction model using Direct Cross-Attention
    
    Pipeline:
    1. Extract image features from multi-camera views (ResNet backbone)
    2. Decode map elements using query-based direct cross-attention decoder
    3. Predict boundary points and semantic attributes
    """
    
    def __init__(
        self,
        # Image backbone params
        backbone: str = 'resnet50',
        pretrained_backbone: bool = True,
        
        # BEV grid params
        bev_h: int = 200,
        bev_w: int = 200,
        bev_range: Tuple[float, float] = (-50.0, 50.0),
        
        # Feature dimension
        embed_dim: int = 256,
        
        # Map decoder params
        num_map_queries: int = 100,
        decoder_num_layers: int = 6,
        decoder_num_heads: int = 8,
        decoder_dim_feedforward: int = 1024,
        num_cameras: int = 11,
        
        # Output params
        num_boundary_points: int = 40,
        num_subtype_classes: int = 16,
        num_turn_classes: int = 3,

    ):
        """
        Args:
            backbone: Image backbone architecture
            pretrained_backbone: Whether to use pretrained weights
            bev_h: BEV grid height
            bev_w: BEV grid width
            bev_range: BEV range in meters
            embed_dim: Feature embedding dimension
            num_map_queries: Number of map element queries
            decoder_num_layers: Number of decoder layers
            decoder_num_heads: Number of heads in decoder
            decoder_dim_feedforward: FFN hidden dimension in decoder
            num_cameras: Number of cameras
            num_boundary_points: Number of boundary points per element
            num_subtype_classes: Number of lanelet subtype classes
            num_turn_classes: Number of turn direction classes
        """
        super().__init__()
        
        self.embed_dim = embed_dim
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.bev_range = bev_range
        self.num_map_queries = num_map_queries
        self.num_cameras = num_cameras
        
        # 1. Image backbone
        self.image_backbone = MultiCameraBackbone(
            backbone=backbone,
            pretrained=pretrained_backbone,
            out_channels=embed_dim,
        )
        
        # 2. Direct cross-attention decoder
        self.map_decoder = DirectCrossAttentionDecoder(
            num_queries=num_map_queries,
            embed_dim=embed_dim,
            num_layers=decoder_num_layers,
            num_heads=decoder_num_heads,
            dim_feedforward=decoder_dim_feedforward,
            num_boundary_points=num_boundary_points,
            num_subtype_classes=num_subtype_classes,
            num_turn_classes=num_turn_classes,
            bev_h=bev_h,
            bev_w=bev_w,
            bev_range=bev_range,
            num_cameras=num_cameras,
            feature_map_h=12,  # Approximate downsampling from backbone
            feature_map_w=20,
        )
    
    def forward(
        self,
        images: torch.Tensor,
        camera_intrinsics: Optional[torch.Tensor] = None,
        camera_extrinsics: Optional[torch.Tensor] = None,
        debug: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass
        
        Args:
            images: [B, N_cam, 3, H, W] multi-camera images
            camera_intrinsics: [B, N_cam, 3, 3] camera intrinsics
            camera_extrinsics: [B, N_cam, 4, 4] camera extrinsics (camera to ego)
            debug: If True, save intermediate outputs to self.debug_outputs
        
        Returns:
            Dict containing:
                - boundary_points: [B, num_queries, 40, 3] predicted boundaries (XYZ)
                - subtypes_logits: [B, num_queries, num_classes] subtype logits
                - turn_directions_logits: [B, num_queries, 3] turn direction logits
                - speed_limits: [B, num_queries] predicted speed limits [0, 1]
                - confidence: [B, num_queries] element confidence scores
        """
        # Initialize debug outputs if requested
        if debug:
            self.debug_outputs = {}
        
        # 1. Extract image features
        image_features = self.image_backbone(images)  # [B, N_cam, C, H', W']
        if debug:
            self.debug_outputs['image_features'] = image_features.detach().cpu()
        
        # 2. Decode map elements using direct cross-attention
        predictions = self.map_decoder(
            image_features=image_features,
            camera_intrinsics=camera_intrinsics,
            camera_extrinsics=camera_extrinsics,
        )
        if debug:
            self.debug_outputs['predictions'] = {k: v.detach().cpu() for k, v in predictions.items()}
        
        return predictions
    
    def get_num_params(self) -> Dict[str, int]:
        """Get number of parameters in each component"""
        def count_params(module):
            return sum(p.numel() for p in module.parameters())
        
        return {
            'image_backbone': count_params(self.image_backbone),
            'map_decoder': count_params(self.map_decoder),
            'total': count_params(self),
        }
    
    def print_model_summary(self):
        """Print model architecture summary"""
        params = self.get_num_params()
        print("=" * 60)
        print("BEVFormer Map Predictor Model Summary")
        print("=" * 60)
        print(f"Image Backbone:          {params['image_backbone']:>12,} params")
        print(f"Map Decoder:             {params['map_decoder']:>12,} params")
        print("-" * 60)
        print(f"Total:                   {params['total']:>12,} params")
        print("=" * 60)
        print(f"BEV Grid Size:           {self.bev_h} x {self.bev_w}")
        print(f"Num Map Queries:         {self.num_map_queries}")
        print(f"Num Cameras:             {self.num_cameras}")
        print(f"Embedding Dimension:     {self.embed_dim}")
        print("=" * 60)


def build_bevformer_map_predictor(config: Dict = None) -> BEVFormerMapPredictor:
    """
    Build model from configuration dictionary
    
    Args:
        config: Configuration dict with model parameters
    
    Returns:
        BEVFormerMapPredictor model
    """
    if config is None:
        config = {}
    
    # Default configuration
    default_config = {
        'backbone': 'resnet50',
        'pretrained_backbone': True,
        'bev_h': 200,
        'bev_w': 200,
        'bev_range': (-50.0, 50.0),
        'embed_dim': 256,
        'num_map_queries': 100,
        'decoder_num_layers': 6,
        'decoder_num_heads': 8,
        'decoder_dim_feedforward': 1024,
        'num_cameras': 11,
        'num_boundary_points': 40,
        'num_subtype_classes': 16,
        'num_turn_classes': 3,
    }
    
    # Update with provided config
    default_config.update(config)
    
    model = BEVFormerMapPredictor(**default_config)
    
    return model


if __name__ == '__main__':
    # Test model
    print("=" * 70)
    print("Testing BEVFormer Map Predictor")
    print("=" * 70)
    
    model = build_bevformer_map_predictor()
    model.print_model_summary()
    
    # Test forward pass
    batch_size = 2
    num_cameras = 11
    images = torch.randn(batch_size, num_cameras, 3, 360, 640)
    camera_intrinsics = torch.randn(batch_size, num_cameras, 3, 3)
    camera_extrinsics = torch.randn(batch_size, num_cameras, 4, 4)
    
    print("\nTesting forward pass...")
    with torch.no_grad():
        predictions = model(images, camera_intrinsics, camera_extrinsics)
    
    print("Output shapes:")
    for key, value in predictions.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: {value.shape}")
    
    print("\nModel test passed!")
