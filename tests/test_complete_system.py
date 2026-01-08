#!/usr/bin/env python3
"""
Comprehensive tests for complete BEVFormer system including decoder, losses, and full model
"""

import torch
import unittest
from pathlib import Path

from models.direct_cross_attention_decoder import DirectCrossAttentionDecoder
from models.bevformer_map_model import BEVFormerMapPredictor, build_bevformer_map_predictor
from losses.hungarian_matcher import HungarianMatcher
from losses.map_loss import MapReconstructionLoss
from tests.test_utils import create_mock_batch, print_tensor_shapes


class TestDirectCrossAttentionDecoder(unittest.TestCase):
    """Test DirectCrossAttentionDecoder and its components"""
    
    def test_decoder_forward(self):
        """Test direct cross-attention decoder forward pass"""
        print("\n" + "=" * 70)
        print("Testing Direct Cross-Attention Decoder")
        print("=" * 70)
        
        decoder = DirectCrossAttentionDecoder(
            num_queries=50,
            embed_dim=256,
            num_layers=3,
            num_heads=8,
            num_cameras=6,
            feature_map_h=12,
            feature_map_w=20,
            bev_h=100,
            bev_w=100,
        )
        
        B = 2
        N_cam = 6
        C = 256
        H, W = 12, 20
        
        # Create mock image features
        image_features = torch.randn(B, N_cam, C, H, W)
        camera_intrinsics = torch.randn(B, N_cam, 3, 3)
        camera_extrinsics = torch.randn(B, N_cam, 4, 4)
        
        predictions = decoder(image_features, camera_intrinsics, camera_extrinsics)
        
        print(f"✓ Image features input: {image_features.shape}")
        print(f"✓ Predictions:")
        print(f"  - Boundary points: {predictions['boundary_points'].shape}")
        print(f"  - Subtypes logits: {predictions['subtypes_logits'].shape}")
        print(f"  - Turn directions: {predictions['turn_directions_logits'].shape}")
        print(f"  - Speed limits: {predictions['speed_limits'].shape}")
        print(f"  - Confidence: {predictions['confidence'].shape}")
        
        # Verify shapes
        self.assertEqual(predictions['boundary_points'].shape, (B, 50, 40, 3))
        self.assertEqual(predictions['subtypes_logits'].shape, (B, 50, 16))
        self.assertEqual(predictions['turn_directions_logits'].shape, (B, 50, 3))
        self.assertEqual(predictions['speed_limits'].shape, (B, 50))
        self.assertEqual(predictions['confidence'].shape, (B, 50))
    
    def test_decoder_gradients(self):
        """Test gradient flow through decoder"""
        print("\n" + "=" * 70)
        print("Testing Decoder Gradient Flow")
        print("=" * 70)
        
        decoder = DirectCrossAttentionDecoder(
            num_queries=20,
            embed_dim=256,
            num_layers=2,
            num_cameras=4,
        )
        
        B, N_cam = 1, 4
        image_features = torch.randn(B, N_cam, 256, 12, 20, requires_grad=True)
        camera_intrinsics = torch.randn(B, N_cam, 3, 3)
        camera_extrinsics = torch.randn(B, N_cam, 4, 4)
        
        predictions = decoder(image_features, camera_intrinsics, camera_extrinsics)
        
        # Compute loss
        loss = predictions['boundary_points'].sum()
        loss.backward()
        
        self.assertIsNotNone(image_features.grad)
        self.assertTrue(torch.any(image_features.grad != 0))
        
        print("✓ Decoder gradients flow correctly")


class TestHungarianMatcher(unittest.TestCase):
    """Test Hungarian matching"""
    
    def test_matcher_forward(self):
        """Test Hungarian matcher with predictions and targets"""
        print("\n" + "=" * 70)
        print("Testing Hungarian Matcher")
        print("=" * 70)
        
        matcher = HungarianMatcher(
            cost_class=1.0,
            cost_geom=5.0,
            cost_turn=1.0,
        )
        
        B = 2
        num_queries = 20
        num_targets = 10
        
        # Create predictions
        predictions = {
            'boundary_points': torch.randn(B, num_queries, 40, 3),
            'subtypes_logits': torch.randn(B, num_queries, 16),
            'turn_directions_logits': torch.randn(B, num_queries, 3),
        }
        
        # Create targets
        targets = {
            'boundary_points': torch.randn(B, num_targets, 40, 3),
            'element_mask': torch.ones(B, num_targets, dtype=torch.bool),
            'subtypes': torch.randint(0, 16, (B, num_targets)),
            'turn_directions': torch.randint(0, 3, (B, num_targets)),
        }
        
        # Match
        indices = matcher(predictions, targets)
        
        self.assertEqual(len(indices), B)
        for pred_idx, tgt_idx in indices:
            self.assertLessEqual(len(pred_idx), num_targets)
            self.assertLessEqual(len(tgt_idx), num_targets)
        
        print(f"✓ Predictions: {num_queries} queries")
        print(f"✓ Targets: {num_targets} elements")
        print(f"✓ Matched pairs for batch:")
        for i, (pred_idx, tgt_idx) in enumerate(indices):
            print(f"  Batch {i}: {len(pred_idx)} matches")


class TestMapReconstructionLoss(unittest.TestCase):
    """Test map reconstruction loss"""
    
    def test_loss_computation(self):
        """Test loss computation with matched pairs"""
        print("\n" + "=" * 70)
        print("Testing Map Reconstruction Loss")
        print("=" * 70)
        
        criterion = MapReconstructionLoss(
            weight_geom=5.0,
            weight_subtype=2.0,
            weight_turn=1.0,
            weight_speed=1.0,
        )
        
        B = 2
        num_queries = 20
        num_targets = 10
        
        # Create predictions with requires_grad for backward pass
        predictions = {
            'boundary_points': torch.randn(B, num_queries, 40, 3, requires_grad=True),
            'subtypes_logits': torch.randn(B, num_queries, 16, requires_grad=True),
            'turn_directions_logits': torch.randn(B, num_queries, 3, requires_grad=True),
            'speed_limits': torch.rand(B, num_queries, requires_grad=True),
            'confidence': torch.rand(B, num_queries, requires_grad=True),
            'confidence_logits': torch.randn(B, num_queries, requires_grad=True),
        }
        
        # Create targets
        targets = {
            'boundary_points': torch.randn(B, num_targets, 40, 3),
            'boundary_mask': torch.ones(B, num_targets, 40, dtype=torch.bool),
            'element_mask': torch.ones(B, num_targets, dtype=torch.bool),
            'subtypes': torch.randint(0, 16, (B, num_targets)),
            'turn_directions': torch.randint(0, 3, (B, num_targets)),
            'speed_limits': torch.rand(B, num_targets),
        }
        
        # Compute loss
        loss_dict = criterion(predictions, targets)
        
        # Check all losses are present
        self.assertIn('loss', loss_dict)
        self.assertIn('loss_geom', loss_dict)
        self.assertIn('loss_subtype', loss_dict)
        self.assertIn('loss_turn', loss_dict)
        self.assertIn('loss_speed', loss_dict)
        
        print(f"✓ Loss components:")
        for key, value in loss_dict.items():
            print(f"  {key}: {value.item():.4f}")
        
        # Verify loss is differentiable
        loss_dict['loss'].backward()
        print(f"✓ Loss is differentiable")


class TestBEVFormerFullModel(unittest.TestCase):
    """Test complete BEVFormer model"""
    
    def test_model_construction(self):
        """Test model can be built from config"""
        print("\n" + "=" * 70)
        print("Testing BEVFormer Model Construction")
        print("=" * 70)
        
        model = build_bevformer_map_predictor({
            'backbone': 'resnet50',
            'pretrained_backbone': False,
            'bev_h': 50,
            'bev_w': 50,
            'num_map_queries': 30,
            'decoder_num_layers': 2,
            'num_cameras': 6,
        })
        
        params = model.get_num_params()
        
        print(f"✓ Model built successfully")
        print(f"✓ Parameters:")
        for key, value in params.items():
            print(f"  {key}: {value:,}")
    
    def test_full_forward_pass(self):
        """Test complete forward pass through model"""
        print("\n" + "=" * 70)
        print("Testing Full Model Forward Pass")
        print("=" * 70)
        
        model = build_bevformer_map_predictor({
            'backbone': 'resnet50',
            'pretrained_backbone': False,
            'bev_h': 50,
            'bev_w': 50,
            'num_map_queries': 20,
            'decoder_num_layers': 2,
            'num_cameras': 6,
        })
        
        # Create mock input
        batch = create_mock_batch(
            batch_size=2,
            num_cameras=6,
            image_size=(360, 640),
        )
        
        print(f"✓ Input:")
        print(f"  Images: {batch['images'].shape}")
        print(f"  Camera intrinsics: {batch['camera_intrinsics'].shape}")
        print(f"  Camera extrinsics: {batch['camera_extrinsics'].shape}")
        
        # Forward pass
        with torch.no_grad():
            predictions = model(
                batch['images'],
                batch['camera_intrinsics'],
                batch['camera_extrinsics'],
            )
        
        print(f"\n✓ Predictions:")
        for key, value in predictions.items():
            if isinstance(value, torch.Tensor):
                print(f"  {key}: {value.shape}")
        
        # Verify outputs
        self.assertEqual(predictions['boundary_points'].shape, (2, 20, 40, 3))
        self.assertEqual(predictions['subtypes_logits'].shape, (2, 20, 16))
        self.assertEqual(predictions['turn_directions_logits'].shape, (2, 20, 3))
        self.assertEqual(predictions['speed_limits'].shape, (2, 20))
    
    def test_end_to_end_with_loss(self):
        """Test end-to-end: model forward + loss computation"""
        print("\n" + "=" * 70)
        print("Testing End-to-End: Model + Loss")
        print("=" * 70)
        
        # Build model
        model = build_bevformer_map_predictor({
            'pretrained_backbone': False,
            'bev_h': 50,
            'bev_w': 50,
            'num_map_queries': 20,
            'decoder_num_layers': 2,
            'num_cameras': 6,
        })
        
        # Build loss
        criterion = MapReconstructionLoss()
        
        # Create data
        batch = create_mock_batch(batch_size=2, num_cameras=6)
        
        # Forward
        predictions = model(
            batch['images'],
            batch['camera_intrinsics'],
            batch['camera_extrinsics'],
        )
        
        print(f"✓ Forward pass complete")
        
        # Compute loss
        loss_dict = criterion(predictions, batch['map_elements'])
        
        print(f"✓ Loss computation:")
        for key, value in loss_dict.items():
            print(f"  {key}: {value.item():.4f}")
        
        # Backward pass
        loss_dict['loss'].backward()
        
        print(f"✓ Backward pass successful")
        print(f"✓ End-to-end training loop validated!")


class TestModelFeatures(unittest.TestCase):
    """Test additional model features"""
    
    def test_model_print_summary(self):
        """Test model summary printing"""
        print("\n" + "=" * 70)
        print("Testing Model Summary Print")
        print("=" * 70)
        
        model = build_bevformer_map_predictor({
            'pretrained_backbone': False,
            'bev_h': 50,
            'bev_w': 50,
            'num_cameras': 6,
        })
        
        print()
        model.print_model_summary()
        print("✓ Model summary printed successfully")


def run_complete_tests():
    """Run all comprehensive tests"""
    suite = unittest.TestSuite()
    
    # Add all test cases
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestDirectCrossAttentionDecoder))
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestHungarianMatcher))
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestMapReconstructionLoss))
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestBEVFormerFullModel))
    suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestModelFeatures))
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return result.wasSuccessful()


if __name__ == '__main__':
    print("\n" + "=" * 70)
    print("BEVFORMER COMPLETE SYSTEM TESTS")
    print("=" * 70)
    print("\nTesting decoder, losses, and full model integration")
    print()
    
    success = run_complete_tests()
    
    print("\n" + "=" * 70)
    if success:
        print("✅ ALL TESTS PASSED!")
    else:
        print("❌ SOME TESTS FAILED")
    print("=" * 70)
    
    sys.exit(0 if success else 1)
