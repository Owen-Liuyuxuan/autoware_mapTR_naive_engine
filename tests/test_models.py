"""Unit tests for BEVFormer model components"""

import unittest
import torch
from pathlib import Path

from models.image_backbone import MultiCameraBackbone
from models.direct_cross_attention_decoder import DirectCrossAttentionDecoder
from models.bevformer_map_model import build_bevformer_map_predictor
from tests.test_utils import create_mock_batch, print_tensor_shapes


class TestMultiCameraBackbone(unittest.TestCase):
    """Test cases for MultiCameraBackbone"""
    
    def test_backbone_forward(self):
        """Test forward pass through backbone"""
        backbone = MultiCameraBackbone(
            backbone='resnet50',
            pretrained=False,  # Faster for testing
            out_channels=256,
        )
        
        # Create mock input
        B, N_cam, C, H, W = 2, 6, 3, 360, 640
        images = torch.randn(B, N_cam, C, H, W)
        
        # Forward pass
        features = backbone(images)
        
        # Check output shape
        # ResNet downsamples by 32x, so expect H/32, W/32
        # But we use layer4 output which is further processed
        expected_h = H // 32
        expected_w = W // 32
        
        self.assertEqual(features.shape[0], B)
        self.assertEqual(features.shape[1], N_cam)
        self.assertEqual(features.shape[2], 256)
        
        print(f"\n✓ Backbone forward pass:")
        print(f"  Input: {images.shape}")
        print(f"  Output: {features.shape}")
        print(f"  Compression: {H}/{features.shape[3]} x {W}/{features.shape[4]}")
    
    def test_backbone_gradients(self):
        """Test that gradients flow through backbone"""
        backbone = MultiCameraBackbone(
            backbone='resnet50',
            pretrained=False,
            out_channels=256,
        )
        
        images = torch.randn(1, 3, 3, 360, 640, requires_grad=True)
        features = backbone(images)
        loss = features.sum()
        loss.backward()
        
        # Check that input has gradients
        self.assertIsNotNone(images.grad)
        self.assertTrue(torch.any(images.grad != 0))
        
        print("\n✓ Backbone gradients flow correctly")


class TestDirectCrossAttentionDecoder(unittest.TestCase):
    """Test cases for DirectCrossAttentionDecoder"""
    
    def test_decoder_forward(self):
        """Test decoder forward pass"""
        decoder = DirectCrossAttentionDecoder(
            num_queries=50,
            embed_dim=256,
            num_layers=3,
            num_heads=8,
            num_cameras=6,
            bev_h=100,
            bev_w=100,
        )
        
        # Create mock image features
        B = 2
        N_cam = 6
        image_features = torch.randn(B, N_cam, 256, 12, 20)
        camera_intrinsics = torch.randn(B, N_cam, 3, 3)
        camera_extrinsics = torch.randn(B, N_cam, 4, 4)
        
        # Forward pass
        predictions = decoder(image_features, camera_intrinsics, camera_extrinsics)
        
        # Check output shapes
        self.assertEqual(predictions['boundary_points'].shape, (B, 50, 40, 3))
        self.assertEqual(predictions['subtypes_logits'].shape, (B, 50, 16))
        self.assertEqual(predictions['turn_directions_logits'].shape, (B, 50, 3))
        self.assertEqual(predictions['speed_limits'].shape, (B, 50))
        self.assertEqual(predictions['confidence'].shape, (B, 50))
        
        print(f"\n✓ Direct Cross-Attention Decoder forward:")
        print(f"  Image features: {image_features.shape}")
        print(f"  Boundary points: {predictions['boundary_points'].shape}")
        print(f"  Subtypes logits: {predictions['subtypes_logits'].shape}")
        print(f"  Turn directions: {predictions['turn_directions_logits'].shape}")
        print(f"  Speed limits: {predictions['speed_limits'].shape}")
        print(f"  Confidence: {predictions['confidence'].shape}")
    
    def test_decoder_gradients(self):
        """Test gradient flow through decoder"""
        decoder = DirectCrossAttentionDecoder(
            num_queries=20,
            embed_dim=256,
            num_layers=2,
            num_cameras=4,
        )
        
        image_features = torch.randn(1, 4, 256, 12, 20, requires_grad=True)
        camera_intrinsics = torch.randn(1, 4, 3, 3)
        camera_extrinsics = torch.randn(1, 4, 4, 4)
        
        predictions = decoder(image_features, camera_intrinsics, camera_extrinsics)
        
        # Compute loss
        loss = predictions['boundary_points'].sum()
        loss.backward()
        
        self.assertIsNotNone(image_features.grad)
        self.assertTrue(torch.any(image_features.grad != 0))
        
        print("\n✓ Decoder gradients flow correctly")


class TestBEVFormerMapPredictor(unittest.TestCase):
    """Test cases for complete BEVFormer model"""
    
    def test_full_model_forward(self):
        """Test full model forward pass"""
        model = build_bevformer_map_predictor({
            'backbone': 'resnet50',
            'pretrained_backbone': False,
            'bev_h': 50,
            'bev_w': 50,
            'num_map_queries': 30,
            'decoder_num_layers': 2,
            'num_cameras': 6,
        })
        
        # Create mock input
        batch = create_mock_batch(
            batch_size=2,
            num_cameras=6,
            image_size=(360, 640),
        )
        
        # Forward pass
        with torch.no_grad():
            predictions = model(
                batch['images'],
                batch['camera_intrinsics'],
                batch['camera_extrinsics'],
            )
        
        # Check outputs
        self.assertEqual(predictions['boundary_points'].shape, (2, 30, 40, 3))
        self.assertEqual(predictions['subtypes_logits'].shape, (2, 30, 16))
        self.assertEqual(predictions['turn_directions_logits'].shape, (2, 30, 3))
        self.assertEqual(predictions['speed_limits'].shape, (2, 30))
        
        print(f"\n✓ Full model forward:")
        print(f"  Input images: {batch['images'].shape}")
        for key, value in predictions.items():
            if isinstance(value, torch.Tensor):
                print(f"  {key}: {value.shape}")
    
    def test_model_parameters(self):
        """Test model parameter counting"""
        model = build_bevformer_map_predictor({
            'pretrained_backbone': False,
            'bev_h': 50,
            'bev_w': 50,
            'num_cameras': 6,
        })
        
        params = model.get_num_params()
        
        self.assertGreater(params['total'], 0)
        self.assertGreater(params['image_backbone'], 0)
        self.assertGreater(params['map_decoder'], 0)
        
        print(f"\n✓ Model parameters:")
        for key, value in params.items():
            print(f"  {key}: {value:,}")


class TestIntegration(unittest.TestCase):
    """Integration tests for combined components"""
    
    def test_end_to_end_prediction(self):
        """Test full pipeline: Images -> BEV -> Predictions"""
        # Build complete model
        model = build_bevformer_map_predictor({
            'backbone': 'resnet50',
            'pretrained_backbone': False,
            'bev_h': 50,
            'bev_w': 50,
            'num_map_queries': 20,
            'decoder_num_layers': 2,
            'num_cameras': 6,
        })
        
        # Create mock batch
        batch = create_mock_batch(
            batch_size=2,
            num_cameras=6,
            image_size=(360, 640),
        )
        
        print("\n✓ End-to-end pipeline:")
        print(f"  Input images: {batch['images'].shape}")
        
        # Forward pass
        with torch.no_grad():
            predictions = model(
                batch['images'],
                batch['camera_intrinsics'],
                batch['camera_extrinsics'],
            )
        
        print(f"  Predictions:")
        for key, value in predictions.items():
            if isinstance(value, torch.Tensor):
                print(f"    {key}: {value.shape}")
        
        # Verify shapes
        B = 2
        N_queries = 20
        self.assertEqual(predictions['boundary_points'].shape, (B, N_queries, 40, 3))
        self.assertEqual(predictions['subtypes_logits'].shape, (B, N_queries, 16))
        self.assertEqual(predictions['turn_directions_logits'].shape, (B, N_queries, 3))
        self.assertEqual(predictions['speed_limits'].shape, (B, N_queries))
        
        print("\n✓ Full end-to-end prediction pipeline successful!")


def run_model_tests():
    """Run all model tests"""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    suite.addTests(loader.loadTestsFromTestCase(TestMultiCameraBackbone))
    suite.addTests(loader.loadTestsFromTestCase(TestDirectCrossAttentionDecoder))
    suite.addTests(loader.loadTestsFromTestCase(TestBEVFormerMapPredictor))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_model_tests()
    sys.exit(0 if success else 1)
