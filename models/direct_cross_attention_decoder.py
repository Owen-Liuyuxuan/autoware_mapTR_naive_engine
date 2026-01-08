"""Direct Cross-Attention Decoder with Multi-Head Attention for Map Element Prediction"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
import math
import numpy as np


class CameraEmbedding(nn.Module):
    """
    Learnable camera embeddings to distinguish between different camera views.
    Applied by broadcasting to all spatial positions per camera.
    """
    
    def __init__(self, num_cameras: int, embed_dim: int):
        """
        Args:
            num_cameras: Number of cameras in the multi-camera system
            embed_dim: Embedding dimension
        """
        super().__init__()
        self.num_cameras = num_cameras
        self.embed_dim = embed_dim
        
        # Learnable camera embeddings
        self.camera_embed = nn.Embedding(num_cameras, embed_dim)
        
        # Initialize with small values
        nn.init.normal_(self.camera_embed.weight, std=0.01)
    
    def forward(self, camera_idx: int) -> torch.Tensor:
        """
        Get camera embedding for a specific camera
        
        Args:
            camera_idx: Camera index
        
        Returns:
            camera_embedding: [embed_dim]
        """
        # Create tensor with correct dtype (long) for embedding lookup

        idx_tensor = torch.tensor(camera_idx, dtype=torch.long, device=self.camera_embed.weight.device)
        return self.camera_embed(idx_tensor)


class Learned2DPositionalEmbedding(nn.Module):
    """
    Learned 2D positional embeddings for image features.
    Each spatial position in the feature map gets a unique learnable embedding.
    """
    
    def __init__(self, height: int, width: int, embed_dim: int):
        """
        Args:
            height: Feature map height
            width: Feature map width
            embed_dim: Embedding dimension
        """
        super().__init__()
        self.height = height
        self.width = width
        self.embed_dim = embed_dim
        
        # Learnable positional embedding table [H, W, C]
        self.pos_embed = nn.Parameter(torch.zeros(height, width, embed_dim))
        
        # Initialize with small random values
        nn.init.normal_(self.pos_embed, std=0.01)
    
    def forward(self) -> torch.Tensor:
        """
        Returns:
            pos_embed: [H, W, C] positional embeddings
        """
        return self.pos_embed


class PositionEmbeddingSine2D(nn.Module):
    """
    2D Sinusoidal positional encoding for query reference points.
    Similar to Transformer but for 2D coordinates.
    """
    def __init__(self, embed_dim: int, temperature: int = 10000):
        super().__init__()
        self.embed_dim = embed_dim
        self.temperature = temperature
        assert embed_dim % 4 == 0, "embed_dim must be divisible by 4 for 2D encoding"
    
    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """
        Args:
            positions: [B, N, 2] in range [0, 1]
        Returns:
            pos_embed: [B, N, embed_dim]
        """
        B, N, _ = positions.shape
        
        # Scale positions to reasonable range for encoding
        x = positions[..., 0] * 100  # [B, N]
        y = positions[..., 1] * 100
        
        # Create frequency bands
        half_dim = self.embed_dim // 4
        div_term = torch.exp(torch.arange(0, half_dim, dtype=torch.float32, device=positions.device) 
                            * -(math.log(self.temperature) / half_dim))
        
        # Compute sin/cos for x coordinate
        x = x.unsqueeze(-1)  # [B, N, 1]
        pos_x = torch.cat([
            torch.sin(x * div_term),  # [B, N, half_dim]
            torch.cos(x * div_term),
        ], dim=-1)  # [B, N, embed_dim//2]
        
        # Compute sin/cos for y coordinate
        y = y.unsqueeze(-1)
        pos_y = torch.cat([
            torch.sin(y * div_term),
            torch.cos(y * div_term),
        ], dim=-1)  # [B, N, embed_dim//2]
        
        # Concatenate
        pos_embed = torch.cat([pos_x, pos_y], dim=-1)  # [B, N, embed_dim]
        
        return pos_embed


class DirectCrossAttentionLayer(nn.Module):
    """
    Decoder layer with standard multi-head cross-attention.
    
    Structure:
    1. Self-attention among queries (with positional encoding)
    2. Cross-attention: queries attend to image features
    3. Feed-forward network
    """
    
    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        dim_feedforward: int = 1024,
        dropout: float = 0.0,
    ):
        """
        Args:
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            dim_feedforward: FFN hidden dimension
            dropout: Dropout rate
        """
        super().__init__()
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        
        # Self-attention for queries
        self.self_attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        
        # Positional encoding for self-attention
        self.pos_encoder = PositionEmbeddingSine2D(embed_dim)
        
        # Cross-attention: queries attend to image features
        self.cross_attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        # Reference point update head
        self.ref_point_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, 2),
            nn.Tanh()
        )
        
        # Initialize to predict zero offset initially
        nn.init.zeros_(self.ref_point_head[2].weight)
        nn.init.zeros_(self.ref_point_head[2].bias)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, embed_dim),
            nn.Dropout(dropout),
        )
        self.norm3 = nn.LayerNorm(embed_dim)
    
    def forward(
        self,
        queries: torch.Tensor,
        image_features: torch.Tensor,
        reference_points: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            queries: [B, num_queries, C]
            image_features: [B, N_cam*H*W, C] flattened image features with embeddings
            reference_points: [B, num_queries, 2] normalized [0, 1]
        
        Returns:
            queries: [B, num_queries, C] updated queries
            reference_points: [B, num_queries, 2] updated reference points
        """
        # Self-attention among queries (with positional encoding)
        pos_embed = self.pos_encoder(reference_points)  # [B, num_queries, C]
        queries_with_pos = queries + pos_embed
        queries2, _ = self.self_attn(queries_with_pos, queries_with_pos, queries)
        queries = queries + self.dropout1(queries2)
        queries = self.norm1(queries)
        
        # Cross-attention: queries attend to image features
        queries2, _ = self.cross_attn(
            query=queries,
            key=image_features,
            value=image_features
        )
        queries = queries + self.dropout2(queries2)
        queries = self.norm2(queries)
        
        # Feed-forward
        queries2 = self.ffn(queries)
        queries = queries + queries2
        queries = self.norm3(queries)
        
        # Update reference points from query features
        ref_offsets = self.ref_point_head(queries)  # [B, num_queries, 2]
        reference_points = reference_points + ref_offsets * 0.1  # Small update
        reference_points = reference_points.clamp(0, 1)  # Keep in valid range
        
        return queries, reference_points


class DirectCrossAttentionDecoder(nn.Module):
    """
    Direct Cross-Attention Decoder for map element prediction.
    
    Uses standard multi-head attention instead of deformable attention.
    Queries directly attend to flattened multi-camera image features
    enhanced with learned camera embeddings and 2D positional embeddings.
    """
    
    def __init__(
        self,
        num_queries: int = 100,
        embed_dim: int = 256,
        num_layers: int = 6,
        num_heads: int = 8,
        dim_feedforward: int = 1024,
        dropout: float = 0.0,
        num_boundary_points: int = 40,
        num_subtype_classes: int = 16,
        num_turn_classes: int = 3,
        bev_h: int = 200,
        bev_w: int = 200,
        bev_range: Tuple[float, float] = (-50.0, 50.0),
        num_cameras: int = 11,
        feature_map_h: int = 12,  # Feature map height after backbone
        feature_map_w: int = 20,  # Feature map width after backbone
    ):
        """
        Args:
            num_queries: Number of map element queries
            embed_dim: Embedding dimension
            num_layers: Number of decoder layers
            num_heads: Number of attention heads
            dim_feedforward: FFN hidden dimension
            dropout: Dropout rate
            num_boundary_points: Number of boundary points per element
            num_subtype_classes: Number of lanelet subtype classes
            num_turn_classes: Number of turn direction classes
            bev_h: BEV feature map height
            bev_w: BEV feature map width
            bev_range: BEV range in meters (min, max)
            num_cameras: Number of cameras
            feature_map_h: Feature map height after backbone
            feature_map_w: Feature map width after backbone
        """
        super().__init__()
        
        self.num_queries = num_queries
        self.embed_dim = embed_dim
        self.num_boundary_points = num_boundary_points
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.bev_range = bev_range
        self.num_cameras = num_cameras
        self.feature_map_h = feature_map_h
        self.feature_map_w = feature_map_w
        
        # Learnable map element queries
        self.query_embed = nn.Embedding(num_queries, embed_dim)
        
        # Initialize reference points as uniform grid (fixed buffer, not trainable)
        self._init_reference_points()
        
        # Initialize query embeddings based on spatial positions
        self._init_query_embeddings()
        
        # Camera embeddings
        self.camera_embedding = CameraEmbedding(num_cameras, embed_dim)
        
        # 2D positional embeddings for image features
        self.pos_embedding = Learned2DPositionalEmbedding(
            height=feature_map_h,
            width=feature_map_w,
            embed_dim=embed_dim
        )
        
        # Decoder layers with direct cross-attention
        self.decoder_layers = nn.ModuleList([
            DirectCrossAttentionLayer(
                embed_dim=embed_dim,
                num_heads=num_heads,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])
        
        # Prediction heads (same as MapElementDecoder)
        # Geometry head: predict boundary points (as offsets from reference)
        self.geometry_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, num_boundary_points * 3)  # x, y, z for each point
        )
        
        # Semantic heads
        self.subtype_head = nn.Linear(embed_dim, num_subtype_classes)
        self.turn_direction_head = nn.Linear(embed_dim, num_turn_classes)
        self.speed_limit_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, 1),
            nn.Sigmoid()
        )
        # Confidence head
        self.confidence_head = nn.Linear(embed_dim, 1)
        
        # Initialize
        nn.init.normal_(self.query_embed.weight, std=0.01)
    
    def _init_reference_points(self):
        """Initialize reference points as uniform grid on BEV"""
        grid_size = int(np.sqrt(self.num_queries))
        if grid_size * grid_size != self.num_queries:
            grid_size = int(np.ceil(np.sqrt(self.num_queries)))
        
        # Create uniform grid in [0, 1] x [0, 1]
        x = torch.linspace(0, 1, grid_size)
        y = torch.linspace(0, 1, grid_size)
        xx, yy = torch.meshgrid(x, y, indexing='ij')
        
        # Flatten and take first num_queries points
        reference_points = torch.stack([xx.flatten(), yy.flatten()], dim=-1)[:self.num_queries]
        
        # Register as buffer (not trainable parameter)
        self.register_buffer('init_reference_points', reference_points)
    
    def _init_query_embeddings(self):
        """Initialize query embeddings based on spatial positions"""
        positions = self.init_reference_points  # [num_queries, 2]
        
        # Create 2D positional encoding
        pos_enc = []
        num_freqs = 8
        for freq_idx in range(num_freqs):
            freq = 2 ** freq_idx
            for coord_idx in range(2):
                pos_enc.append(torch.sin(freq * math.pi * positions[:, coord_idx]))
                pos_enc.append(torch.cos(freq * math.pi * positions[:, coord_idx]))
        
        pos_enc = torch.stack(pos_enc, dim=-1)  # [num_queries, num_freqs*2*2]
        
        # Project to embed_dim
        with torch.no_grad():
            proj_weight = torch.randn(self.embed_dim, pos_enc.shape[-1]) * 0.02
            init_embeddings = pos_enc @ proj_weight.T  # [num_queries, embed_dim]
            self.query_embed.weight.copy_(init_embeddings)
    
    def _prepare_image_features(
        self,
        image_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Add camera and positional embeddings to image features and flatten
        
        Args:
            image_features: [B, N_cam, C, H, W]
        
        Returns:
            features_flat: [B, N_cam*H*W, C]
        """
        B, N_cam, C, H, W = image_features.shape
        
        # Get 2D positional embeddings [H, W, C]
        # If feature map size doesn't match, we need to interpolate or reinitialize
        if H != self.feature_map_h or W != self.feature_map_w:
            # Reinitialize positional embedding with actual feature map size
            self.pos_embedding = Learned2DPositionalEmbedding(
                height=H,
                width=W,
                embed_dim=self.embed_dim
            ).to(image_features.device)
            self.feature_map_h = H
            self.feature_map_w = W
        
        pos_embed = self.pos_embedding()  # [H, W, C]

        
        # Process each camera
        features_list = []
        for cam_idx in range(N_cam):
            # Get camera features [B, C, H, W]
            cam_features = image_features[:, cam_idx]
            
            # Get camera embedding [C]
            cam_embed = self.camera_embedding(cam_idx)  # [C]
            
            # Reshape camera features to [B, H, W, C]
            cam_features = cam_features.permute(0, 2, 3, 1)  # [B, H, W, C]
            
            # Add camera embedding (broadcast to all spatial positions)
            cam_features = cam_features + cam_embed.view(1, 1, 1, C)
            
            # Add 2D positional embedding
            cam_features = cam_features + pos_embed.view(1, H, W, C)
            
            # Flatten spatial dimensions [B, H*W, C]
            cam_features = cam_features.reshape(B, H * W, C)
            
            features_list.append(cam_features)
        
        # Concatenate all cameras [B, N_cam*H*W, C]
        features_flat = torch.cat(features_list, dim=1)
        
        return features_flat
    
    def forward(
        self,
        image_features: torch.Tensor,
        camera_intrinsics: torch.Tensor,
        camera_extrinsics: torch.Tensor,
        sca_module=None,  # Not used, kept for API compatibility
        bev_mask: Optional[torch.Tensor] = None,
        return_debug: bool = False,
    ):
        """
        Decode map elements using direct cross-attention
        
        Args:
            image_features: [B, N_cam, C, H_img, W_img] image features
            camera_intrinsics: [B, N_cam, 3, 3] (not used in this decoder)
            camera_extrinsics: [B, N_cam, 4, 4] (not used in this decoder)
            sca_module: Not used, kept for API compatibility
            bev_mask: Optional mask (unused)
            return_debug: If True, return debug dict
        
        Returns:
            Dict containing:
                - boundary_points: [B, num_queries, 40, 3]
                - subtypes_logits: [B, num_queries, num_classes]
                - turn_directions_logits: [B, num_queries, 3]
                - speed_limits: [B, num_queries]
                - confidence: [B, num_queries]
        """
        B = image_features.shape[0]
        
        # Get query embeddings
        queries = self.query_embed.weight.unsqueeze(0).expand(B, -1, -1)  # [B, num_queries, C]
        
        # Get initial reference points
        reference_points = self.init_reference_points.unsqueeze(0).expand(B, -1, -1)  # [B, num_queries, 2]
        
        bev_min, bev_max = self.bev_range
        bev_size = bev_max - bev_min
        
        # Prepare image features with camera and positional embeddings
        image_features_flat = self._prepare_image_features(image_features)  # [B, N_cam*H*W, C]
        
        # Debug info storage
        debug_info = {} if return_debug else None
        if return_debug:
            debug_info['reference_points_per_layer'] = []
        
        # Apply decoder layers
        for layer_idx, layer in enumerate(self.decoder_layers):
            queries, reference_points = layer(
                queries=queries,
                image_features=image_features_flat,
                reference_points=reference_points,
            )
            
            if return_debug:
                debug_info['reference_points_per_layer'].append(reference_points.detach())
        
        # Apply prediction heads
        # Geometry: predict boundary points as offsets from reference points
        boundary_offsets_flat = self.geometry_head(queries)  # [B, num_queries, 40*3]
        boundary_offsets = boundary_offsets_flat.view(B, self.num_queries, self.num_boundary_points, 3)
        
        # Convert reference points from normalized [0,1] to BEV coordinates
        reference_points_bev = reference_points * bev_size + bev_min  # [B, num_queries, 2]
        
        # Add XY offsets to reference points, Z is absolute
        boundary_points = torch.zeros(B, self.num_queries, self.num_boundary_points, 3, device=queries.device)
        boundary_points[..., :2] = reference_points_bev.unsqueeze(2) + boundary_offsets[..., :2]
        boundary_points[..., 2] = boundary_offsets[..., 2]
        
        # Semantics
        subtypes_logits = self.subtype_head(queries)
        turn_directions_logits = self.turn_direction_head(queries)
        speed_limits = self.speed_limit_head(queries)
        confidence_logits = self.confidence_head(queries)
        confidence = torch.sigmoid(confidence_logits)
        
        predictions = {
            'boundary_points': boundary_points,
            'confidence_logits': confidence_logits.squeeze(-1),
            'subtypes_logits': subtypes_logits,
            'turn_directions_logits': turn_directions_logits,
            'speed_limits': speed_limits.squeeze(-1),
            'confidence': confidence.squeeze(-1),
        }
        
        if return_debug:
            debug_info['final_reference_points'] = reference_points.detach()
            debug_info['final_reference_points_bev'] = reference_points_bev.detach()
            return predictions, debug_info
        
        return predictions


if __name__ == '__main__':
    # Test the decoder
    print("Testing DirectCrossAttentionDecoder...")
    
    decoder = DirectCrossAttentionDecoder(
        num_queries=100,
        embed_dim=256,
        num_layers=6,
        num_heads=8,
        num_cameras=6,
        feature_map_h=40,
        feature_map_w=40,
    )
    
    # Test forward pass
    batch_size = 2
    num_cameras = 6
    image_features = torch.randn(batch_size, num_cameras, 256, 40, 40)
    camera_intrinsics = torch.randn(batch_size, num_cameras, 3, 3)
    camera_extrinsics = torch.randn(batch_size, num_cameras, 4, 4)
    
    print("\nTesting forward pass...")
    with torch.no_grad():
        predictions = decoder(image_features, camera_intrinsics, camera_extrinsics)
    
    print("\nOutput shapes:")
    for key, value in predictions.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: {value.shape}")
    
    # Count parameters
    num_params = sum(p.numel() for p in decoder.parameters())
    print(f"\nTotal parameters: {num_params:,}")
    
    print("\nDecoder test passed!")

