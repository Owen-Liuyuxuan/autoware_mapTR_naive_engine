"""Multi-camera image backbone for feature extraction"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import List, Tuple


class MultiCameraBackbone(nn.Module):
    """
    Extract features from multiple camera images using a shared backbone
    
    Uses ResNet50 or EfficientNet as backbone and extracts multi-scale features.
    The same backbone is applied to all cameras.
    """
    
    def __init__(
        self,
        backbone: str = 'resnet50',
        pretrained: bool = True,
        out_channels: int = 256,
        use_multi_scale: bool = False,
        freeze_bn: bool = True,  # Freeze BatchNorm to use pretrained statistics
    ):
        """
        Args:
            backbone: Backbone architecture ('resnet50', 'resnet101')
            pretrained: Whether to use ImageNet pretrained weights
            out_channels: Output feature dimension
            use_multi_scale: Whether to extract multi-scale features (not used in initial version)
            freeze_bn: If True, keep BatchNorm in eval mode during training
                       This prevents train/eval mode discrepancy and uses pretrained stats
        """
        super().__init__()
        
        self.backbone_name = backbone
        self.out_channels = out_channels
        self.use_multi_scale = use_multi_scale
        self.freeze_bn = freeze_bn
        
        # Load backbone
        # Note: We only use layer1 for faster inference
        # ResNet50/101 layer1 outputs 256 channels which matches embed_dim
        if backbone == 'resnet18':
            resnet = models.resnet18(weights="DEFAULT")
            self.feature_dim = 512  # ResNet18 layer1 output
        elif backbone == 'resnet34':
            resnet = models.resnet34(weights="DEFAULT")
            self.feature_dim = 512  # ResNet34 layer1 output
        elif backbone == 'resnet50':
            resnet = models.resnet50(weights="DEFAULT")
            self.feature_dim = 2048  # ResNet50 layer1 output (matches embed_dim)
        elif backbone == 'resnet101':
            resnet = models.resnet101(weights="DEFAULT")
            self.feature_dim = 2048  # ResNet101 layer1 output (matches embed_dim)
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # Extract layers (remove avgpool and fc)
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        
        self.layer1 = resnet.layer1  # 1/4 resolution, 256 channels
        self.layer2 = resnet.layer2  # 1/8 resolution, 512 channels
        self.layer3 = resnet.layer3  # 1/16 resolution, 1024 channels
        self.layer4 = resnet.layer4  # 1/32 resolution, 2048 channels
        
        # Feature projection to unified dimension
        self.feature_proj = nn.Conv2d(self.feature_dim, out_channels, kernel_size=1)
        
        # Initialize projection layer
        nn.init.xavier_uniform_(self.feature_proj.weight)
        nn.init.constant_(self.feature_proj.bias, 0)
    
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Extract features from multi-camera images
        
        Args:
            images: [B, N_cam, 3, H, W] multi-camera images
        
        Returns:
            features: [B, N_cam, C, H', W'] where H'=H/8, W'=W/8
        """
        B, N_cam, C, H, W = images.shape
        
        # Reshape to process all cameras in batch
        images_flat = images.view(B * N_cam, C, H, W)
        
        # Extract features through ResNet
        x = self.conv1(images_flat)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        # Note: Only using layer1 for faster inference (1/4 resolution)
        # Can enable deeper layers for better features at cost of speed:
        x = self.layer2(x)  # 1/8 resolution
        x = self.layer3(x)  # 1/16 resolution
        x = self.layer4(x)  # 1/32 resolution
        
        # Project to output dimension if needed (ResNet50/101 layer1 = 256 already)
        if self.feature_dim != self.out_channels:
            features = self.feature_proj(x)
        else:
            features = x
        # Reshape back to separate cameras
        _, C_out, H_out, W_out = features.shape
        features = features.view(B, N_cam, C_out, H_out, W_out)
        
        return features
    
    def get_output_shape(self, input_size: Tuple[int, int]) -> Tuple[int, int]:
        """
        Calculate output spatial dimensions given input size
        
        Args:
            input_size: (H, W) input image size
        
        Returns:
            (H', W') output feature map size
        """
        H, W = input_size
        # ResNet downsamples by 32x total (initial 4x + 4 stages each 2x)
        # But we stop at layer4 which is 32x downsampling
        # Actually for BEVFormer we typically use 1/8 resolution features
        # So we'll return layer3 output which is 1/16 of input
        # Let's use 1/8 for better resolution
        return (H // 4, W // 4)
    
    def train(self, mode: bool = True):
        """
        Override train() to freeze BatchNorm layers if freeze_bn is True
        
        When freeze_bn is enabled, BatchNorm layers stay in eval mode even during
        training. This uses pretrained ImageNet statistics and prevents the
        large train/eval mode discrepancy caused by drifting running statistics.
        """
        super().train(mode)
        
        if mode and self.freeze_bn:
            # Keep all BatchNorm layers in eval mode
            for module in self.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        
        return self


class MultiScaleBackbone(nn.Module):
    """
    Multi-scale feature extraction backbone (for future use)
    
    Extracts features at multiple resolutions: C3 (1/8), C4 (1/16), C5 (1/32)
    """
    
    def __init__(
        self,
        backbone: str = 'resnet50',
        pretrained: bool = True,
        out_channels: int = 256,
    ):
        super().__init__()
        
        # Load backbone
        if backbone == 'resnet50':
            resnet = models.resnet50(pretrained=pretrained)
        elif backbone == 'resnet101':
            resnet = models.resnet101(pretrained=pretrained)
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # Extract layers
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        
        self.layer1 = resnet.layer1  # 256 channels
        self.layer2 = resnet.layer2  # 512 channels (C3, 1/8)
        self.layer3 = resnet.layer3  # 1024 channels (C4, 1/16)
        self.layer4 = resnet.layer4  # 2048 channels (C5, 1/32)
        
        # Project each level to unified dimension
        self.proj_c3 = nn.Conv2d(512, out_channels, kernel_size=1)
        self.proj_c4 = nn.Conv2d(1024, out_channels, kernel_size=1)
        self.proj_c5 = nn.Conv2d(2048, out_channels, kernel_size=1)
        
        # Initialize
        for proj in [self.proj_c3, self.proj_c4, self.proj_c5]:
            nn.init.xavier_uniform_(proj.weight)
            nn.init.constant_(proj.bias, 0)
    
    def forward(self, images: torch.Tensor) -> List[torch.Tensor]:
        """
        Extract multi-scale features
        
        Args:
            images: [B, N_cam, 3, H, W]
        
        Returns:
            List of features at different scales [C3, C4, C5]
            Each: [B, N_cam, C, H_i, W_i]
        """
        B, N_cam, C, H, W = images.shape
        images_flat = images.view(B * N_cam, C, H, W)
        
        # Forward through backbone
        x = self.conv1(images_flat)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        c3 = self.layer2(x)  # 1/8
        c4 = self.layer3(c3)  # 1/16
        c5 = self.layer4(c4)  # 1/32
        
        # Project and reshape
        c3_proj = self.proj_c3(c3)
        c4_proj = self.proj_c4(c4)
        c5_proj = self.proj_c5(c5)
        
        def reshape_features(feat):
            _, C_out, H_out, W_out = feat.shape
            return feat.view(B, N_cam, C_out, H_out, W_out)
        
        return [reshape_features(c3_proj), reshape_features(c4_proj), reshape_features(c5_proj)]

